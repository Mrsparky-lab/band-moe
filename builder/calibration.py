"""Original weights and recorded activations of one layer."""
import json
import os

import numpy as np
import torch
from safetensors import safe_open

DEV = "cuda"


def original_layer(model_dir, layer):
    """Routed experts and router of the BF16 model (Qwen/Qwen4-35B-A3B), on the CPU."""
    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        where = json.load(f)["weight_map"]
    prefix = f"model.language_model.layers.{layer}.mlp."

    def get(name):
        with safe_open(os.path.join(model_dir, where[prefix + name]), "pt") as f:
            return f.get_tensor(prefix + name)
    gate_up = get("experts.gate_up_proj")
    return {"gate": gate_up[:, :512], "up": gate_up[:, 512:], "down": get("experts.down_proj"), "router": get("gate.weight")}


class Source:
    """Recorded inputs of one layer for one text: L{n}.x (fp16 [tokens,2048]) and L{n}.ids (int32 [tokens,8])."""

    def __init__(self, directory, layer, router):
        ids = np.fromfile(f"{directory}/L{layer}.ids", dtype=np.int32)
        n = ids.size // 8
        x = np.fromfile(f"{directory}/L{layer}.x", dtype=np.float16, count=n * 2048).reshape(n, 2048)
        self.x = torch.from_numpy(x).to(DEV).float()
        ids = torch.from_numpy(ids[:n * 8].reshape(n, 8).astype(np.int64)).to(DEV)
        w = torch.softmax(self.x @ router.T, -1).gather(1, ids)
        self.w = w / w.sum(-1, keepdim=True)
        flat = ids.reshape(-1)
        order = torch.argsort(flat, stable=True)
        count = torch.bincount(flat, minlength=256)
        start = torch.cumsum(count, 0) - count
        parts = [order[start[e]:start[e] + count[e]] for e in range(256)]
        self.tokens = [(o // 8, o % 8) for o in parts]      # per expert: token index, position among its 8 experts


class Calibration:
    """Several sources, each with a mask of usable tokens. A source listed twice counts twice."""

    def __init__(self, parts):
        self.parts = parts

    def expert(self, e):
        """Inputs routed to expert e and their router weights."""
        xs, ws = [], []
        for src, mask in self.parts:
            t, p = src.tokens[e]
            keep = mask[t]
            t, p = t[keep], p[keep]
            xs.append(src.x[t])
            ws.append(src.w[t, p])
        return torch.cat(xs), torch.cat(ws)

    def usage(self, e):
        """Squared router weight of expert e per token, averaged over the sources."""
        v = []
        for src, mask in self.parts:
            t, p = src.tokens[e]
            keep = mask[t]
            v.append(float((src.w[t[keep], p[keep]] ** 2).sum()) / max(int(mask.sum()), 1))
        return sum(v) / len(v)

    def sample(self, n):
        src, mask = self.parts[-1]
        i = torch.nonzero(mask).squeeze(1)
        g = torch.Generator(device=DEV).manual_seed(0)
        return src.x[i[torch.randint(0, len(i), (n,), device=DEV, generator=g)]]

    def covariance(self):
        total, n = 0, 0
        for src, mask in self.parts:
            x = src.x[mask]
            total = total + x.T @ x
            n += len(x)
        return total / n


class LayerData:
    def __init__(self, model_dir, layer, sources, mix, rotation):
        """sources: list of {"dir":..., "holdout": bool}; mix: indices into it. holdout keeps every 4th block of
        512 tokens out of the tuning, for the error figure printed by build.py."""
        w = original_layer(model_dir, layer)
        self.weights = {n: w[n] for n in ("gate", "up", "down")}
        router = w["router"].float().to(DEV)
        loaded, self.held_out = [], []
        for s in sources:
            src = Source(os.path.expanduser(s["dir"]), layer, router)
            held = (torch.arange(len(src.x), device=DEV) // 512) % 4 == 3 if s.get("holdout") else \
                torch.zeros(len(src.x), dtype=torch.bool, device=DEV)
            loaded.append((src, ~held))
            if s.get("holdout"):
                self.held_out.append((src, held))
        for src, _ in loaded:       # all costs are rotation invariant, so everything works on rotated inputs
            src.x = torch.cat([c @ rotation for c in src.x.split(65536)])
        self.cal = Calibration([loaded[i] for i in mix])
        self.pooled = self.cal.covariance()
