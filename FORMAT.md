# The band format, version 1

A pack holds the routed experts of Qwen4-35B-A3B: one safetensors file per layer, `layer-00.safetensors` to
`layer-39.safetensors`. Everything else in the model is stored as usual. The reference decoder is
[`band_moe/format.py`](band_moe/format.py), and `tests/selftest.py` holds a second, slow one written straight from this page.

Each layer has 256 experts. An expert is `down( silu(gate(x)) * up(x) )` with 2,048 inputs and outputs and 512 neurons, so
`gate` and `up` are 512 x 2048 (row = neuron) and `down` is 2048 x 512 (row = output). No biases.

All numbers are little-endian. "Bit 0 first" and "most significant first" are stated where they matter.

## How the bits are divided

Every matrix of every expert is cut into 4 **bands** of 128 neurons. An expert therefore has 12 **units**:

| unit | matrix | covers |
|---|---|---|
| 0 to 3 | gate | neurons 0-127, 128-255, 256-383, 384-511 in stored order |
| 4 to 7 | up | the same |
| 8 to 11 | down | *columns* 0-127, ... in stored order, which is the **reverse** neuron order (see below) |

A unit is 128 x 2048 weights with one rate. Allowed rates are **0, 1, 1.5, 2, 2.5, 3, 4 and 5 bits** per weight. Files store
`K2 = 2 x rate`: 0, 2, 3, 4, 5, 6, 8 or 10. A unit at 0 bits takes no space and all its weights are 0.

The builder gives more bits to experts that are used more, to neurons that matter more and to layers where damage hurts
more. In our builds a band of neurons is either coded in all three matrices or dropped from all three. A reader needs none of
this: it only follows `k2`.

**Neuron order.** Before coding, the neurons of each expert are sorted by importance, most important first. Gate and up are
stored in that order. Down is stored in the opposite order, so stored column `c` of down belongs to stored neuron `511 - c`.
The order has no effect on the output and a reader can ignore it. `perm` is there to restore the original order.

## Tensors in a layer file

| name | type, shape | meaning |
|---|---|---|
| `k2` | uint8 [256, 12] | rate of every unit, in half bits |
| `trellis` | uint8 [N] | all units back to back, in order expert 0 unit 0, expert 0 unit 1, ... |
| `cs_g`, `cs_u` | uint8 [256, 128] | column scales of gate and up, one per 16 columns |
| `cs_d` | uint8 [256, 32] | column scales of down, one per 16 stored columns |
| `rs_g`, `rs_u` | uint8 [256, 512] | row scales of gate and up, one per stored neuron |
| `rs_d` | uint8 [256, 2048] | row scales of down, one per output |
| `rng` | float32 [256, 6, 2] | `lo` and `step` for the six scale tensors, in the order `cs_g, rs_g, cs_u, rs_u, cs_d, rs_d` |
| `go` | float32 [11] | gain per rate, index `K2` |
| `perm` | int16 [256, 512] | original neuron of every stored neuron; optional |

A unit takes `16384 * K2` bytes, so its offset in `trellis` is `16384 *` (the sum of all `k2` before it).

A scale code `q` means `2^(lo + step * q)`.

Packs made by our builder carry the metadata `format = band`, `version = 1`. The released packs have no metadata.

## Inside a unit

A unit is 1,024 **tiles** of 16 x 16 weights, `16 * K2` bytes each. Tile `t` covers

- gate and up: rows `16 * (t / 128)` onwards within the band, columns `16 * (t % 128)` onwards;
- down: rows `16 * (t / 8)` onwards, columns `16 * (t % 8)` onwards within the band

(whole-number division). Within a tile, weight `i` (0 to 255) is at row `i / 16`, column `i % 16`.

**The bits of a tile** are a ring of `R = 128 * K2` bits. Read the tile as `4 * K2` uint32 values, each most significant
bit first, one after the other. After the last bit comes the first again.

Weight `i` is given by a **window** of 16 bits in that ring, ending just before bit

    end(i) = (i / 2) * K2 + (K2 if i is odd, otherwise K2 / 2)       (whole-number division)

so the window is bits `end - 16` to `end - 1`, modulo R, and its first bit is the most significant one. Neighbouring windows
overlap: every weight adds only 1 to 5 new bits. Half rates alternate, for example 1 and 2 bits for a rate of 1.5.

**Window to value** (this is ExLlamaV3's `mul1` codebook):

    m = (window * 0x83DCD12D) mod 2^32
    s = sum of the four bytes of m                       (0 to 1020)
    v = (1024 + s) * 0.00676727294921875 - 10.3828125

The reference decoder rounds `v` to fp16, as ExLlamaV3 does. The kernels here do not; the difference is far below the coding
error.

**Value to weight:**

    weight[row, col] = v * go[K2] * column_scale[col / 16] * row_scale[row]

with `row` and `col` counted in the whole stored matrix.

## Using the weights

Gate and up act on a **rotated input**, the same rotation for all experts and layers, so it is done once per token:

    x' = (x * sign) H / sqrt(2048)

`H` is the 2048 x 2048 Hadamard matrix in natural (Sylvester) order, so this is one fast Walsh-Hadamard transform. `sign` is a
fixed vector of +1 and -1. It is not in the files: take it from `SIGN_BITS` in `band_moe/format.py` (256 bytes, bit 0 of byte 0
first, 1 = +1).

One expert then is

    h = silu(gate' x') * (up' x')        512 values in stored neuron order
    y = down' reverse(h)                 reverse because down is stored in reverse neuron order

and the layer's output is the sum of `y` over the routed experts, each times its router weight. Nothing needs rotating back.

To get ordinary weights instead, multiply gate and up by the transposed rotation and undo `perm`: see `restore()` in
`format.py`.

## Size

A pack of 1.5 bits per expert weight is 6.04 GB, one of 2 bits 8.05 GB. Scales, rate map and ranges are 0.009 of those bits. `perm` is not counted
in that figure and adds 10 MB for the whole model.

## Writing a reader

Start with `windows()` and `codebook()` in `format.py` and check yourself against `tests/sample.safetensors`: two real experts
plus every 4,099th decoded weight of each matrix. Easy to get
wrong: the window ends *before* bit `end`, the columns of down are reversed, and each uint32 is little-endian in the file.

What made ours fast: a tile never leaves on-chip memory. Eight neighbouring weights come from at most three 32-bit
reads, and the sum of
the inputs is kept separately, so the offset in the codebook costs nothing per weight.
