"""Experts that do not all fit on the card: the ones in use sit on the card, the rest waits in system memory.

Results do not change: the same bits reach the same kernels, only from another address. What changes is speed, when an
expert has to be fetched first. All layers share one block of card memory. When it is full, experts that were not used
lately make room (the CLOCK rule).

This needs as much system memory as the experts take: about 8 GB for the 2-bit build, 6 GB for 1.5 bits.
"""
import time

import torch

from . import format as fmt
from . import kernels

UNIT = 16384        # bytes of a quarter matrix, per half bit
MINIMUM = 1 << 30   # below 1 GiB nearly everything would have to be fetched


class Space:
    """The block of card memory. Entries lie in address order and have different sizes."""

    def __init__(self, size, device="cuda"):
        self.size = size
        self.data = torch.empty(size, dtype=torch.uint8, device=device)
        self.layers = {}
        self.clear()

    def clear(self):
        self.entries, self.hand = [[0, self.size, None, False]], 0      # start, size, (layer, expert) or None, used lately
        for layer in self.layers.values():
            layer.on_card.clear()

    def place(self, size, key, keep):
        """Make room for `size` bytes and return the new entry. Entries whose key is in `keep` stay."""
        entries, looked = self.entries, 0
        first = last = self.hand % len(entries)
        room = 0
        while room < size:
            if last == len(entries):        # no gap may run over the end of the block
                first, last, room = 0, 0, 0
            looked += 1
            if looked > 4 * len(entries) + 8:
                raise RuntimeError("too little card memory for the experts of one step: give --experts-on-card more")
            entry = entries[last]
            last += 1
            if entry[2] is not None and (entry[2] in keep or entry[3]):
                if entry[2] not in keep:
                    entry[3] = False        # second chance
                first, room = last, 0
            else:
                room += entry[1]
        start = entries[first][0]
        for _, _, old, _ in entries[first:last]:
            if old is not None:
                del self.layers[old[0]].on_card[old[1]]
        new = [[start, size, key, True]]
        if room > size:
            new.append([start + size, room - size, None, False])
        entries[first:last] = new
        self.hand = first + 1
        return new[0]


class Store:
    """All layers of one model with split experts."""

    def __init__(self, size, largest_layer):
        self.space = Space(size)
        self.waiting_room = torch.empty(largest_layer, dtype=torch.uint8, device="cuda")     # for reading prompts
        self.reset_counts()

    def reset_counts(self):
        self.counts = dict.fromkeys(("steps", "needed", "fetched", "bytes", "prompt_bytes"), 0)
        self.fetch_seconds = 0.0

    def fill(self):
        """Start with the experts that have the most bits: the builder gave those to the experts used most."""
        space = self.space
        space.clear()
        order = sorted(((size, n, e) for n, layer in space.layers.items() for e, size in enumerate(layer.sizes) if size), reverse=True)
        at, entries, todo = 0, [], {}
        for size, n, e in order:
            if at + size > space.size:
                continue
            entry = [at, size, (n, e), False]
            entries.append(entry)
            space.layers[n].on_card[e] = entry
            todo.setdefault(n, []).append((e, at))
            at += size
        space.entries = entries + ([[at, space.size - at, None, False]] if at < space.size else [])
        for n, items in todo.items():
            space.layers[n].copy(items, space.data)
        torch.cuda.synchronize()
        total = sum(1 for layer in space.layers.values() for size in layer.sizes if size)
        print(f" -- band_moe: {len(entries)} of {total} experts start on the card ({at / 2**30:.1f} GiB), the rest waits in system memory")

    def report(self):
        """Since the last reset_counts(): share of experts found on the card while writing, megabytes fetched per step."""
        c, steps = self.counts, max(self.counts["steps"] / max(len(self.space.layers), 1), 1)
        return {"found_on_card": 1 - c["fetched"] / max(c["needed"], 1), "mb_per_step": c["bytes"] / steps / 1e6,
                "fetch_ms_per_step": self.fetch_seconds / steps * 1e3, "prompt_gb": c["prompt_bytes"] / 1e9}


class Layer(kernels.Layer):
    """Like kernels.Layer, but the packed weights stay in system memory and only some are on the card."""

    def __init__(self, tensors, store, number):
        tensors = dict(tensors)
        codes = tensors.pop("trellis")
        k2 = tensors["k2"]
        try:
            self.codes = codes.pin_memory()
        except RuntimeError:        # some systems allow little pinned memory; fetching is slower then
            self.codes = codes
        offsets = fmt.offsets(k2).cpu()
        self.sizes = (k2.long().sum(1) * UNIT).tolist()
        self.starts = offsets[:, 0].tolist()
        self.inside = offsets - offsets[:, :1]
        self.number, self.store, self.on_card = number, store, {}
        store.space.layers[number] = self
        super().__init__({**tensors, "trellis": torch.empty(0, dtype=torch.uint8)})
        self.off = torch.zeros(len(self.sizes), 12, dtype=torch.long, device="cuda")
        self.c.off, self.c.tr = self.off.data_ptr(), store.space.data.data_ptr()

    def copy(self, items, block):
        """items: (expert, place in block). Everything goes through the current stream, so the order with running kernels holds."""
        for e, at in items:
            a, n = self.starts[e], self.sizes[e]
            block[at:at + n].copy_(self.codes[a:a + n], non_blocking=True)
        base = block.data_ptr() - self.store.space.data.data_ptr()
        experts = [e for e, _ in items]
        new = self.inside[experts] + torch.tensor([base + at for _, at in items])[:, None]
        self.off[torch.tensor(experts, device="cuda")] = new.cuda()

    def generate(self, x, sel, weight, out, add=None, gate=None):
        experts = {e for e in sel.reshape(-1).tolist() if self.sizes[e]}
        start, counts = time.perf_counter(), self.store.counts
        keep, missing = {(self.number, e) for e in experts}, []
        for e in experts:
            entry = self.on_card.get(e)
            if entry is not None:
                entry[3] = True
            else:
                missing.append(e)
        if missing:
            items = []
            for e in missing:
                entry = self.on_card[e] = self.store.space.place(self.sizes[e], (self.number, e), keep)
                items.append((e, entry[0]))
            self.copy(items, self.store.space.data)
        counts["steps"] += 1
        counts["needed"] += len(experts)
        counts["fetched"] += len(missing)
        counts["bytes"] += sum(self.sizes[e] for e in missing)
        self.store.fetch_seconds += time.perf_counter() - start
        return super().generate(x, sel, weight, out, add, gate)

    def prompt(self, x, sel, weight, add=None, gate=None):
        """A prompt uses nearly every expert once, so the missing ones pass through the waiting room and replace nothing."""
        items, at = [], 0
        for e in sel.unique().tolist():
            if not self.sizes[e]:
                continue
            entry = self.on_card.get(e)
            if entry is not None:
                entry[3] = True
            else:
                items.append((e, at))
                at += self.sizes[e]
        if items:
            self.copy(items, self.store.waiting_room)
        self.store.counts["prompt_bytes"] += at
        return super().prompt(x, sel, weight, add, gate)

    def dense(self, experts):
        raise NotImplementedError("use kernels.Layer to unpack experts")


def room_for_experts(free, context, guess_ahead):
    """Bytes that can go to experts when `free` bytes are free before loading. Measured on an RTX 3060 with ExLlamaV3 1.7.6:
    the rest of the model and the engine, the chat's memory, guess-ahead, and the reserve ExLlamaV3 keeps while loading."""
    return free - int((3950 + 0.0225 * context + (300 + 0.0045 * context if guess_ahead else 0) + 440) * 2**20)


def plan(packs, wanted, free, context, guess_ahead):
    """-> (bytes on the card, bytes of the largest layer), or None if all experts go on the card.
    packs: bytes of packed weights per layer. wanted: "auto", "all" or GiB."""
    total, largest = sum(packs), max(packs)
    if wanted == "all":
        return None
    if wanted == "auto":
        room = room_for_experts(free, context, guess_ahead)
        if room >= total:
            return None
        room -= largest + (200 << 20)       # a little more air, since a split build can spare it
        hint = "a shorter context, no guess-ahead, or the 1.5-bit build"
    else:
        room = int(float(wanted) * 2**30)
        if room >= total:
            return None
        hint = "a larger number"
    if room < MINIMUM:
        raise RuntimeError(f"only {max(room, 0) / 2**30:.1f} GiB of card memory for the experts, at least 1 is needed: try {hint}")
    return room // 4096 * 4096, largest
