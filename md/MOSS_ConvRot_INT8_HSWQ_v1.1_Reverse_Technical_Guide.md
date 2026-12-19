# HSWQ ConvRot INT8 (MOSS-Image, v1.1 Reverse) — Technical Guide

**Document version:** 1.2
**Date:** 2026-12-19 (first published 2026-12-18)
**Scope:** the MOSS-Image HSWQ ConvRot INT8 v1.1 trajectory-impact reverse pipeline, as implemented by:

| Stage | Script / Module | Output |
|---|---|---|
| Per-layer trajectory impact ranking | `moss/diag_impact.py` | `impact/impact_<stem>.json` |
| Complete ConvRot INT8 pack | `moss/hswq_convrot_int8_moss_v1.1.py` (`--keep_sensitive 0`, the default) | `<model>_convrot_int8_all.safetensors` |
| Reverse hybrid builder | `moss/gen_reverse_int8.py` | `<model>_hswq_convrot_int8_s<K>.safetensors` |
| One-pass protection | `moss/hswq_convrot_int8_moss_v1.1.py --impact <impact.json> --keep_sensitive K` | the same HSWQ ConvRot INT8 layout |
| Acceptance gate | `benchmark/moss_int8_traj_compare.py` | per-seed cosines, verdicts, `GATE: … PASS/FAIL` |
| Runtime | ComfyUI core mixed-precision ops | `int8_tensorwise` + `convrot` |

This document is **MOSS-Image-specific**. The operating procedure is
[How to quantize MOSS-Image](How%20to%20quantize%20MOSS-Image.md).
Measured results are in [MOSS-Image ConvRot INT8 Benchmark Test Results](../benchmark%20result/benchmark_moss_int8.md).
The v1.0 DualMonitor x HistMSE pipeline has its own guide:
[HSWQ ConvRot INT8 (MOSS-Image, v1.0) — Technical Guide](MOSS_ConvRot_INT8_HSWQ_Technical_Guide.md).

§2 derives every object the v1.1 pipeline computes from the code itself — the effective weight
the probe injects, the per-step relative-MSE impact, the aggregate and seed-rank statistics, the
descending rank selection, the exact-tensor reversion and the byte arithmetic — and states, for
each, the value measured on the reference artifact. Every later section is a consequence of §2.

---

## 1. What this pipeline is (one paragraph)

This pipeline builds an **HSWQ ConvRot INT8** MOSS-Image pack by the **reverse** method: it starts
from the complete all-INT8 ConvRot pack, ranks every ConvRot-eligible layer by the trajectory
divergence that this layer's own INT8 error causes, and returns the **K highest-impact (most
sensitive) layers** from ConvRot INT8 to their original `bf16`/`fp16` dtype — the exact source
tensors of the base checkpoint, with their quantized scale, stamp and metadata entry removed. The
ranking is measured, not assumed: `moss/diag_impact.py` replaces one layer at a time with its true
ConvRot INT8 reconstruction in the original basis (`dequant(INT8(W H^T)) H`), runs the production
sampler (`comfy.sample.sample`) on the unmodified base at the gate's steps, resolution, cfg, sampler
and scheduler, and scores the mean relative MSE of every recorded per-step latent. A layer
whose quantization error propagates through the network and the sampling trajectory receives a high
impact; ascending impact is the safest order to quantize, descending impact is the order the
reverse protection reverts in. The same protection is available as a one-pass converter form
(`moss/hswq_convrot_int8_moss_v1.1.py --impact <impact.json> --keep_sensitive K`), and
`--keep_sensitive 0` writes the complete all-INT8 pack the reverse builder reads. The output has
the same ConvRot INT8 layout as v1.0 — protected layers in their original dtype, the rest
`int8_tensorwise` with the ConvRot stamp.

---

## 2. Mathematical foundations

### 2.1 Notation

| Term | Definition / Meaning |
|---|---|
| **candidate layer** | A tensor that satisfies the converter's four tests: the key lies under the detected prefix, ends with `.weight`, has `ndim ∈ {2,4}`, and its dtype is `float16` or `bfloat16`. A `float32` `.weight` is never a candidate (the converter keeps it in `float32`). Measured on the reference artifact: **185** (185 two-dimensional, 0 four-dimensional). |
| **diag target** | A module the impact tool probes: its `weight` is a tensor with `ndim == 2` and `convrot_group_size_for_features(int(weight.shape[1]), groupsize)` returns a group size. `--artifact`, `--protect_list` and `--limit` can narrow the list. On the reference checkpoint every candidate is a 2-D Linear with a valid group, so the two definitions describe the same 185 modules. |
| **ConvRot** | The pair $W_{\text{rot}} = W H^\top$ applied offline and $x' = xH$ applied online, per group of `in_features`; stamped per layer as `convrot: true` with `convrot_groupsize`. |
| **group size $g$** | The power-of-4 divisor of `in_features` chosen by `convrot_group_size_for_features`; the rotation never mixes channels across a group boundary. Measured distribution on the reference pack: **152** layers at 256 and **1** at 64. |
| **probe reconstruction** $W_q$ | The layer's effective ConvRot INT8 weight in the original basis: $W_q = \operatorname{dequant}(\operatorname{INT8}(W H_g^\top))\,H_g$ (§2.3). It is the tensor the impact tool injects into one layer of the base. |
| **impact** $I(l)$ | Per-layer score: the mean, over the records of the trajectory (§2.6), of the relative MSE between the base trajectory and the trajectory with layer $l$ alone replaced by $W_q$. Ascending = safest, descending = most sensitive. |
| **K** | The number of highest-impact layers reverted to their source dtype: `--keep_sensitive K` on the v1.1 converter, or the positional `k` of `gen_reverse_int8.py`. A per-checkpoint search value, not a method constant. |
| **reverted / protected layer** | A candidate whose `.weight` is the source tensor after the reverse step; its `.weight_scale`, `.comfy_quant` and `_quantization_metadata.layers` entry are absent. |
| **reverse** | Building the hybrid from the complete all-INT8 pack by moving the K highest-impact layers back to their original dtype (§6), as opposed to re-quantizing from the base. |
| **seeds** | `diag_impact.py --seed` accepts a comma-separated list; the stored impact is the mean of the per-seed impacts. Default: one seed, `42`. |
| **gate** | The deterministic 25-seed latent-trajectory comparison (`benchmark/moss_int8_traj_compare.py`), which prints per-seed rows and its own `GATE: mean >= 0.95 AND 0/n bifurcated -> PASS` line. |

### 2.2 The Hadamard matrix

Both `moss/diag_impact.py` and `moss/hswq_convrot_int8_moss_v1.1.py` build the rotation matrix
locally and import no other converter for it. The construction is a Kronecker power of the order-4
seed

$$h_4 = \begin{bmatrix} 1 & 1 & 1 & -1 \\ 1 & 1 & -1 & 1 \\ 1 & -1 & 1 & 1 \\ -1 & 1 & 1 & 1 \end{bmatrix}, \qquad H_{4^k} = \underbrace{h_4 \otimes \cdots \otimes h_4}_{k}, \qquad H \leftarrow \frac{H}{\sqrt{n}}$$

with four properties enforced in code:

- **Order must be a power of 4.** Both copies reject `size < 4`, non-powers-of-two, and any size
  whose base-4 logarithm is not integral (`math.log(size, 4) % 1 != 0`) with
  `Regular Hadamard size must be a power of 4, got <size>`. Measured on the `diag_impact.py` copy:
  sizes 0, 2, 8, 32, 100 and 512 all raise it; 4, 16, 64 and 256 are accepted.
- **Every entry is exactly $\pm 2^{-k}$.** The matrix is built as a Kronecker power of $\pm 1$
  entries and divided once by $\sqrt{n} = 2^k$. Measured on the `diag_impact.py` copy at
  $n \in \{4,16,64,256\}$, built in `float16`, `bfloat16`, `float32` and `float64`: the set of
  absolute values of $H$ is the single number $2^{-k}$ (0.5, 0.25, 0.125, 0.0625) in every dtype,
  so the matrix is exact in whichever dtype a builder or the runtime uses. In `float64` the three
  identities hold exactly at every order: $\|H-H^\top\|_\infty = 0$, $\|HH^\top - I\|_\infty = 0$ and
  $\|H^2 - I\|_\infty = 0$.
- **The three builders produce the same matrix.** `diag_impact.build_hadamard`, the converter's
  `build_hadamard` and `comfy_kitchen`'s `_build_hadamard` use the same seed, the same recursion
  and the same normalization. Measured in `float32` at $n \in \{4,16,64,256\}$: the converter's
  matrix is bit-identical to the `diag_impact.py` matrix and to the `comfy_kitchen` matrix
  (`torch.equal` true at every order). The identity of §2.3 is exact only under that agreement, so
  the matrix is a contract, not an implementation detail.
- **Cache.** The converter's `build_hadamard` caches per `(size, str(device), dtype)` in
  `_HADAMARD_CACHE` (process-local, never written to disk; measured: a second call at the same
  size returns the same tensor object). `diag_impact.build_hadamard` computes per call and keeps no
  cache (measured: two calls return two tensor objects, and the module has no cache attribute).
  The pack stores no rotation matrix, only the stamp.

### 2.3 The rotation identity and the effective weight injected by the probe

The offline rotation is $W_{\text{rot}} = W H_g^\top$, group-wise: with $g$ the group size and $K$ the
input width, $H_g = \operatorname{diag}(H,\dots,H)$ is the block-diagonal matrix of $K/g$ copies of
$H$. The probe quantizes $W_{\text{rot}}$ with the per-out-channel INT8 quantizer (§2.5) and
dequantizes it: $dq_{\text{rot}} = q \cdot s \approx W H_g^\top$. Because each block is orthonormal
and symmetric ($H^\top = H$, $H^2 = I$), the same holds blockwise for $H_g$, and the **effective
weight in the original basis** is

$$W_q = dq_{\text{rot}}\, H_g \;=\; \big(W H_g^\top + E\big) H_g \;=\; W + E H_g, \qquad E = dq_{\text{rot}} - W_{\text{rot}}, \qquad \varepsilon = W_q - W = E H_g .$$

**Why $W_q$ is the weight the shipped pack applies.** The rotated pack stores the codes $q$ and
scales $s$ of $dq_{\text{rot}}$, and the runtime rotates the activation online, computing $x' = x H_g$
and multiplying by $dq_{\text{rot}}^\top$:

$$y = (xH_g)\,dq_{\text{rot}}^\top = x\,\underbrace{H_g\,dq_{\text{rot}}^\top}_{=\,(dq_{\text{rot}} H_g^\top)^\top} = x\,\big(dq_{\text{rot}} H_g\big)^\top = x\,W_q^\top$$

using $H_g^\top = H_g$. Injecting $W_q$ into the plain (unrotated) float module therefore reproduces
the **weight side** of the linear map the rotated layer computes, and $\varepsilon = W_q - W$ is
that layer's ConvRot INT8 weight error. The probe keeps the **un-rotation**: without it the injected
tensor would be $dq_{\text{rot}}$, a weight expressed in the rotated basis. Measured on a random
$64 \times 512$ `float32` weight with group size 256 (seed 1234, cosines evaluated in `float64`):
$\cos(W_q, W) = \mathbf{0.999972}$ with the un-rotation and
$\cos(dq_{\text{rot}}, W) = \mathbf{0.064229}$ without it — the unrotated comparison measures basis
mismatch, not quantization.

**What the identity does not cover.** The runtime also quantizes the activation (§8.2): its output
for the layer is $\operatorname{diag}(s_x)\,Q(xH_g)\,dq_{\text{rot}}^\top + b$, where $Q$ is a
row-wise INT8 quantization of the rotated activation and $s_x$ the matching row scales. That equals
$x\,W_q^\top + b$ only when $Q$ leaves $xH_g$ unchanged. The probe therefore measures how the
**weight** error $\varepsilon$ propagates; the activation-quantization error, which the runtime adds
at every INT8 layer of the pack, is outside the measurement (§2.9).

The size of the two terms was compared on synthetic data (random $64\times K$ weight, random
$7\times K$ activation, `float32`, the eager row-wise quantizer of `comfy_kitchen`):

| $K$ | $\lVert xW_q^\top - xW^\top\rVert / \lVert xW^\top\rVert$ (weight error) | $\lVert \text{runtime} - xW_q^\top\rVert / \lVert xW_q^\top\rVert$ (activation quantization) | $\lVert \text{runtime} - xW^\top\rVert / \lVert xW^\top\rVert$ (both) |
|---|---|---|---|
| 256 | 6.8e-03 | 6.7e-03 | 9.3e-03 |
| 768 | 7.8e-03 | 7.2e-03 | 1.03e-02 |
| 3072 | 8.8e-03 | 8.9e-03 | 1.25e-02 |

On this input the activation quantization contributes as much as the weight quantization. The
ratio on the real layers was not measured here; the table states the scope of the probe, not a
property of the checkpoint.

`convrot_int8_quant_error(w, group_size)` implements the whole path: `build_hadamard(gs)` →
`rotate_weight(w.float(), h, gs)` → `quantize_int8_channelwise(w_rot)` →
`dq_rot = q.float() * s.float()` → `_unrotate(dq_rot, gs)`, where `_unrotate` reshapes to
`(O, K/g, g)` and multiplies by $H$ per group (`torch.matmul(grouped, h_matrix)`). It returns `None`
when `w.ndim != 2` or when no group size divides `in_features`.

**What the injection casts.** In the probe loop the module's `weight.data` is overwritten by
`qerr.to(w0.dtype)`: the reconstructed weight is rounded to the module's storage dtype
(`bfloat16` or `float16`) before the forward, and the original `w0` is restored in a `finally`
block. The base holds its weights in that dtype too, so the error actually injected is
$\operatorname{round}(W_q) - W$, where the rounding changes an entry by at most
$2^{-8}\lvert W_q \rvert$ for `bfloat16` (round-to-nearest-even with 8 significant bits; measured
maximum 3.891e-03) and $2^{-11}\lvert W_q \rvert$ for `float16` (measured maximum 4.880e-04).
Measured on the same $64\times512$ weight:
$\max\lvert\operatorname{round}(W_q)-W_q\rvert = 1.48\text{e-}02$ against
$\max\lvert W_q-W\rvert = 4.04\text{e-}02$.

Measured with the real functions (`diag_impact.rotate_weight`, `quantize_int8_channelwise` and the
un-rotation of `_unrotate`) on random $64\times K$ weights and $7\times K$ activations (seed 1234).
Without quantization, the relative difference between the rotated-basis product
$(xH_g)(W H_g^\top)^\top$ and $xW^\top$ is **1.0e-15** ($K=256$), **1.5e-15** ($K=768$) and
**2.3e-15** ($K=3072$) in `float64`, and 3.9e-07 / 4.7e-07 / 6.3e-07 in `float32`. With
quantization, the relative difference between $(xH_g)\,dq_{\text{rot}}^\top$ and $x\,W_q^\top$ —
the identity of this section — is **7.8e-16**, **1.2e-15** and **2.7e-15** in `float64`, and
4.1e-07 / 4.4e-07 / 6.3e-07 in `float32`. $\lVert W_{\text{rot}}\rVert_F/\lVert W\rVert_F = 1.000000000000$
at all three widths in `float64`.

### 2.4 Group size: the power-of-4 divisor rule

```python
def convrot_group_size_for_features(n, preferred=256):
    if n < 4:
        return None
    gs = preferred
    while gs >= 4:
        if n % gs == 0 and math.log(gs, 4) % 1 == 0:
            return gs
        gs //= 4
    return None
```

The loop tests `preferred`, then `preferred // 4`, `preferred // 16`, … while the value is ≥ 4, and
returns the first one that is a power of 4 and divides `in_features`; otherwise `None`. With the
default `--groupsize 256` it walks $256 \to 64 \to 16 \to 4$ and therefore returns the **largest
power of 4 not greater than 256 that divides `in_features`**. Measured on both copies (identical
results):

| `in_features` | `preferred` | Result |
|---|---|---|
| 128 | 256 | 64 |
| 256, 768, 3072, 4096, 8192 | 256 | 256 |
| 4, 100, 1000 | 256 | 4 |
| 3, 6 | 256 | `None` |
| 3072 | 1024 | 1024 |
| 3072 | 64 | 64 |
| 3072 | 512 or 100 | `None` |

The rule coincides with "the largest power of 4 ≤ `preferred` that divides `in_features`" only when
`preferred` is itself a power of 4: with `preferred = 512` every tested value (512, 128, 32, 8)
fails the power-of-4 test and the function returns `None` even for a width that 256 divides.

On the reference pack the prediction and the stamp agree on **all 153** INT8 layers (0 mismatches).
Counting the 185 candidates of §4.5 by input width:

| `in_features` $K$ | Candidates | In the reference pack | Predicted and stamped $g$ | Tensors |
|---|---|---|---|---|
| 128 | 1 | 1 INT8 | 64 | `video_embedder` (128 is not divisible by 256, but is by 64) |
| 256 | 1 | 1 INT8 | 256 | `time_embedding.0` |
| 3072 | 138 | 123 INT8 + 15 kept | 256 | `layers.N.proj.{qkv,o,ffn_up_gate}`, `shared_block_modulation`, `video_head_modulation`, `text_embedder.blocks.{0,1}.{qkv,proj,ffn_up,ffn_gate}`, `time_embedding.2`, `final_linear_video` |
| 4096 | 1 | 1 INT8 | 256 | `text_embedder.proj` |
| 8192 | 44 | 27 INT8 + 17 kept | 256 | `layers.N.proj.ffn_down` (42), `text_embedder.blocks.{0,1}.ffn_down` (2) |

A width with no power-of-4 divisor at all (measured: 3, 6) is not rotated: in the converter it falls
through to the plain branch (`plain_int8_count`), and in `diag_impact.py` it never enters the target
map (`mods`), so it receives no impact. Measured on the reference pack: `convrot` **153**, `plain`
**0** — every candidate on this checkpoint has a valid group. The plain branch exists so that such a
width is packed as INT8 without rotation instead of failing the conversion.

### 2.5 The probe quantizer: per-out-channel INT8

`quantize_int8_channelwise` in `moss/diag_impact.py` is the ConvRot Linear quantizer:

$$\text{amax}_o = \max\!\left(\max_k |W_{\text{rot},o,k}|,\,10^{-6}\right), \quad s_o = \frac{\text{amax}_o}{127}, \quad q_o = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{W_{\text{rot},o}}{s_o}\right), -127, 127\right), \quad dq_{\text{rot}} = q\cdot s$$

with the reduction over every non-output axis (`tuple(range(1, w.dim()))`), giving scale shape
`[O, 1]` for a 2-D weight. The clamp sits **after** rounding. In exact arithmetic
$|W_{\text{rot},o,k}| \le \text{amax}_o$ gives $|W_{\text{rot},o,k}|/s_o \le 127$; in `float32` the
division evaluates to **127.000007629** at the maximum (measured on six random heavy-tailed shapes
from 32×1024 to 64×8192), which rounds to the code 127, so the clamp changes no code. The converter's
`pack_channelwise` instead puts an explicit `torch.clamp(w, -amax_view, amax_view)` before the
divide; the two agree: measured over four random shapes (64×512, 128×256, 256×256, 32×1024),
`quantize_int8_channelwise` and `pack_channelwise` produce **identical int8 codes and identical
scales** (maximum code difference **0**, `torch.equal(scale)` true on all four). The probe therefore
quantizes with the quantizer the pack ships.

**Size of the error.** Rounding to the nearest code puts every entry of the rotated-basis error
$E = dq_{\text{rot}} - W_{\text{rot}}$ within half a step of its row:

$$|E_{o,k}| \le \tfrac{s_o}{2} = \frac{\text{amax}_o}{254}, \qquad \|E\|_F \;\le\; \tfrac12\sqrt{K \sum_o s_o^2}$$

Measured on the same six shapes, $\max_{o,k}\big(|E_{o,k}| - s_o/2\big)$ is negative on every shape
(−1.23e-06, −1.65e-06, −5.25e-07, −2.28e-06, −3.54e-07, −1.08e-07). Because $H_g$ is orthogonal,
$\|\varepsilon\|_F = \|E H_g\|_F = \|E\|_F$: the un-rotation carries the error back to the original
basis without changing its size (measured in `float64` at $64\times K$: both norms are 0.878937720
at $K=256$, 1.689212431 at $K=768$ and 3.774083957 at $K=3072$).

The rotation acts through the step sizes, which follow the row maxima of $W_{\text{rot}}$. Rotation
preserves each row's norm, $\|W_{\text{rot},o}\|_2 = \|W_o\|_2$, and a row's maximum is never below
its RMS value, so the step of row $o$ cannot fall below $\|W_o\|_2 / (127\sqrt{K})$ however evenly
the rotation spreads the row; that bound is reached only when every group of the rotated row is
flat and carries the same energy. What the rotation does to a concentrated row follows from the
entries of $H$, all $\pm 1/\sqrt{g}$: an entry $a$ standing alone in one group of an otherwise zero
row is spread over the whole of that group and becomes $a/\sqrt{g}$ everywhere in it, so the row's
maximum drops from $|a|$ to $|a|/\sqrt{g}$ and its step with it (measured with `rotate_weight` at
$g = 256$: maximum 1.0 → 0.0625, norm 1.0 → 1.0). The rotation does not lower every row's maximum,
however: a row that already equals a row of $H$ is rotated into a single entry and its maximum rises
from $1/\sqrt{g}$ to 1 (measured: 0.0625 → 1.0).

The probe is Linear-only: `convrot_int8_quant_error` returns `None` for `w.ndim != 2` (after the
group check), so a 4-D weight — none exists on this family (§4.4) — could not be probed. The
tensorwise form (`pack_tensorwise`, scalar scale) exists in the converter for plain non-ConvRot
layers but is never used by the probe: a layer with no group has no `W_q` definition and is not in
the target set.

### 2.6 The impact metric

**What a record is.** `comfy.k_diffusion.sampling.sample_euler` calls the callback once per step
$i$, after the model evaluation of that step and before its Euler update, passing the latent that
was the *input* of that evaluation. With `--steps T` the callback therefore fires $T$ times and the
recorded list is

$$r_0 = x_{\text{init}}, \qquad r_i = \Phi_{i-1}(r_{i-1}) \quad (1 \le i \le T-1),$$

where $x_{\text{init}}$ is the starting latent after the model's noise scaling and $\Phi_{i-1}$ is
the Euler update of step $i-1$. Record $i$ is thus the input of step $i$ and the output of step
$i-1$. The output of the last step — the tensor the sampler returns — is not among the records.

For seed $s$, let $r_t^{\text{ref}}$ be record $t$ on the unmodified base and $r_t^{(l)}$ the same
record with layer $l$ alone replaced by $W_q$:

$$\mathrm{relMSE}(a, b) = \frac{\sum (a - b)^2}{\sum b^2}, \qquad \mathrm{imp}(l; s) = \frac{1}{T}\sum_{t=0}^{T-1} \mathrm{relMSE}\!\left(r_t^{(l)},\, r_t^{\text{ref}}\right), \qquad I(l) = \frac{1}{|S|}\sum_{s\in S} \mathrm{imp}(l; s)$$

The code's `rel_mse(a, b)` reshapes each tensor to `(batch, -1)`, sums $(a-b)^2$ and divides by
$\sum b^2$ — the same normalized-latent form the gate's final MSE uses (§9) — and the impact applies
it to **every** record and averages, instead of to the last record alone. Both runs start from the
same noise (`prepare_noise` depends only on the seed and the latent shape), so
$r_0^{(l)} = r_0^{\text{ref}}$ and the $t=0$ term is exactly 0: the mean is the sum of $T-1$ nonzero
terms divided by $T$. The mean over a seed list is the stored `impacts[l]`; with the default
`--seed 42`, $|S| = 1$.

### 2.7 Aggregate statistics and the seed-rank correlation

For each layer key, over the per-seed values $\{v_1,\dots,v_{n}\}$ (`n = n_seeds = len(vals)`): the
mean $\mu$; the **population** standard deviation $\sqrt{\frac1n\sum(v_i-\mu)^2}$; `max`; and `p95`
= the element at sorted index $\operatorname{round}(0.95\,(n-1))$. `per_seed` stores the raw list.

A layer is *complete* when it has a value for every seed in the list. For complete layers,
`rank_per_seed[str(seed)]` is the layer's position (1 = lowest impact) among the complete layers in
the ascending sort of that seed's values.

With two or more seeds, `seed_rank_correlation` stores for each seed pair $(a,b)$ a Spearman $\rho$
over the complete layers: average ranks (ties share the average of their positions; `_rank_average`
returns 1-based ranks), the Pearson correlation of the two rank vectors, and `rho_min` / `rho_mean`
across the pairs. $\rho$ near 1 means the ordering is stable across trajectories; it is a reported
statistic, not a gate.

### 2.8 The reverse selection and the exact-tensor restore

Selection is by **descending impact**: sort `impacts` by value, highest first, and take the first
`K` entries. The code is `sorted(..., key=lambda kv: kv[1], reverse=True)`; the v1.1 converter sorts
its own converted-layer list the same way. A layer missing from the source pack as INT8 (`weight`
not `int8`), absent from the base checkpoint (`--fp16`), or already non-INT8 does not consume the
selection: `gen_reverse_int8.py` skips it and counts it; the converter restricts the pool to the
layers it just converted (`converted_module_keys`) and warns when fewer than `K` had an impact
entry.

The restore is **identity by reference**: `sd[wk] = base_tensor`, where the tensor is read from the
`--fp16` base through `safe_open.get_tensor` in its original dtype (`bfloat16` or `float16`) — exact
bytes, not a dequantized reconstruction. Then `.weight_scale` and `.comfy_quant` are deleted if
present, the layer's `_quantization_metadata.layers` entry is removed (the code pops all three key
spellings: prefixed base key, stripped name, raw name), and if the base carries `.bias` for the layer
the original bias replaces the one in the source pack (which undoes a Card 1 delta that an all-INT8
source pack may have applied to that layer). `bias_corr_pending.pop(mk, None)` in the converter is
the same idea for the one-pass form: a reverted layer receives no Card 1 delta.

After a run two identities must hold on the saved file: the number of `int8` `.weight` tensors
equals the number of stamps, of scales and of `_quantization_metadata.layers` entries, and that
number plus the number of reverted layers equals the candidate count. For `K ≤ 185` the pack carries
**185 − K** INT8 layers and `K` layers in their original dtype; the one-pass converter prints the
same two numbers as `Converted layers: 185 − K` and `keep_sensitive reverted to original dtype: K`.

### 2.9 What the impact score does not capture

- **Marginal, single-layer.** One layer is perturbed at a time on the pristine base; the score is
  the trajectory's response to that layer's quantization error when every other layer is exact.
  It is not a linearized quantity but the full response to the finite error $\varepsilon$, and the
  sum of per-layer impacts is not the error of quantizing all layers together: the interaction
  between two layers' errors is measured by no single probe. The pipeline uses the ordering, not an
  additivity claim; the gate re-measures the assembled pack.
- **A ranking, not a bound.** `imp` is a measured relative MSE on a trajectory (by default one seed,
  `42`); it carries no confidence interval and is not comparable across different step counts or
  resolutions. `--seed` can average several seeds and `seed_rank_correlation` reports how stable
  the ordering is.
- **The runtime's integer arithmetic.** The probe evaluates the perturbed layer as a float linear
  layer whose weight is $W_q$ rounded to the storage dtype (§2.3). The runtime evaluates the same
  layer by rotating the activation, quantizing it row-wise to INT8 and running an int8 GEMM (§8.2).
  The activation-quantization error of that path is not part of the impact (its size relative to
  the weight error on synthetic data is measured in §2.3). The impact therefore
  ranks the layers by the propagation of their **weight** error alone; the gate, which runs the real
  runtime on the assembled pack, is the acceptance (§9).
- **No image quality claim.** The metric compares latents; identical noise pictures correlate at
  0.99. Picture judgement is by decoding and looking.

---

## 3. Why the trajectory impact, and why reverse

### 3.1 Static weight error vs propagation through the sampling map

A per-layer weight error $\varepsilon = W_q - W$ is a tensor of $O\times K$ numbers; what a layer
costs the model depends on the activations the layer actually receives and how the error propagates
through the remaining layers and the sampler's nonlinear steps. Two layers with identical
$\lVert\varepsilon\rVert_F$ can produce arbitrarily different trajectory divergences if one feeds a
residual stream that later steps amplify and the other feeds a saturated branch. The trajectory
impact measures the actual propagation: replace one layer, run the production sampler, compare every
recorded latent with the pristine trajectory. The score is a scalar per layer, from which the
ranking is read.

### 3.2 One layer at a time against the pristine base

The probe keeps every other layer at the base precision and perturbs exactly one layer, replacing
its weight with the layer's ConvRot INT8 reconstruction in the original basis (§2.3). That isolates the layer's own contribution in the exact context the
model will run in (the real trajectory, the real conditioning, the real softmax/normalization
nonlinearities and the real sampler schedule): if the base were already quantized on all layers, the
measured drift would mix the other layers' errors with this one. The same reasoning is why the
measurement is made on the FP16/bf16 base checkpoint itself, not on another artifact.

### 3.3 Ascending is safety, descending is protection

The impact orders layers by how much the trajectory moves when that layer alone is rounded to
ConvRot INT8. A layer with small impact survives INT8 without breaking the trajectory; a layer with
large impact is one whose INT8 error propagates. Thus quantization in ascending order is the safest
order to sacrifice layers to INT8, and reversion in **descending** order is the order that protects
the layers that matter. The reverse builder and the converter's one-pass form both sort
**descending** (`reverse=True`) and take the first K: those are the K layers that go back to their
source dtype.

### 3.4 Why build from the all-INT8 pack ("reverse")

The reverse direction has four concrete properties:

1. **The all-INT8 pack is quantized once and then edited.** Moving K layers back to source dtype
   touches only those K layers' tensors; every other tensor of the pack is the converter's output,
   unchanged. There is no second quantization pass for the remaining layers.
2. **Restoration is exact and cheap.** A reverted layer is the original source tensor
   (`sd[wk] = base_tensor`), not a re-quantized approximation; the cost is reading K tensors from
   the base and deleting their scale/stamp entries.
3. **K is a post-hoc choice.** The ranking is independent of K; any K can be tried from the same
   `impact.json` and the same all-INT8 pack without re-quantizing the model again. That is also why
   `gen_reverse_int8.py` accepts K as a positional argument and writes a new file per K.
4. **The full range is reachable.** At K=0 the pack is the all-INT8 baseline; at `K ≥ 185` every
   candidate is in its original dtype; intermediate K interpolates in the number of INT8 layers
   (185 − min(K, 185)). A larger K does not move every seed the same way — from K=0 to K=100 in
   §10.2, four seeds move to a better verdict and two move from same-image to drifted — which is
   why the gate, not K itself, decides.

### 3.5 What the v1.1 ranking replaces

The v1.0 converter ranks by a static pair measured during a DualMonitor calibration: an
activation-weighted relative weight error ($\mathbb{E}[x^2]$ per input channel) and a
weighted-histogram weight distortion (HistMSE), fused through pool-midranks and a derived weighted
geometric mean (§2.10–2.11 of the v1.0 guide). In v1.1 the ranking source is the `diag_impact.py`
trajectory-impact json; the converter still contains DualMonitor but uses it only for the Card 1
bias correction. There is no v1.0-composite path in the v1.1 converter: asking `--keep_sensitive K`
without `--impact` raises.

---

## 4. Architecture surface

### 4.1 The candidate set

The converter's eligibility rule (same as v1.0): a key under the detected prefix, ending in
`.weight`, with `ndim ∈ {2,4}` and a float16/bfloat16 dtype. A `float32` `.weight` with
`ndim ∈ {2,4}` under the prefix is kept in `float32` and is never a candidate. There is **no
structure blacklist** on this family — no `first.`/`last.`/`mod.`/`norm`/`projector` exclusion
list, no BF16-keep list on particular block names.

The impact tool enumerates its targets from the loaded Comfy model's `named_modules()`: a module is
a target when its `weight` is a tensor, `ndim == 2`, and
`convrot_group_size_for_features(int(weight.shape[1]), groupsize)` returns a group size.
`--artifact <pack>` narrows the target list to the layers recorded in that pack's
`_quantization_metadata.layers`; `--protect_list`, `--artifact` and `--limit N` can narrow the list
(§5.3). On the reference checkpoint every candidate
is a 2-D Linear with a valid group, so the two definitions describe the same 185 modules.

### 4.2 The measured inventory

Measured on `Moody-Moss-Mix-V7.1_hswq_r128_1off_s32_convrot_int8.safetensors` (5,657,523,266 B,
684 tensors), the reference artifact of the v1.0 guide, in the all-INT8 + 32-protected configuration.
The count identities quoted below hold for any v1.1 pack with `185 − K` INT8 layers; the 153/32
numbers in the table are that reference's:

| Quantity | Measured |
|---|---|
| `.weight` keys | **362** (185 two-dimensional + 177 one-dimensional) |
| 4-D `.weight` tensors | **0** |
| Candidates (`ndim ∈ {2,4}` and float16/bfloat16 at conversion time) | **185** |
| INT8-converted layers in the reference v1.0 pack | **153** |
| Protected (reverted to `bfloat16`) layers in that pack | **32** |
| Layers stamped `convrot: true` | **153** |
| Layers stamped plain `int8_tensorwise` | **0** |
| Stamp group sizes | **152 × 256**, **1 × 64** |
| 1-D norms (`bfloat16`) | 177 |
| Biases (`bfloat16`) | 16 |
| `uint8` stamps | 153 |
| `float32` scales | 153 |

`153 + 32 = 185` is the split the artifact name (`s32`) records: the converter packs all 185 and then reverts 32.
In v1.1 the identity is `185 − K` INT8 + `K` original dtype (for `K ≤ 185`), and the printed
`Converted layers:` equals `185 − K` after the reversion.

### 4.3 Geometry read from the artifact

The converter detects the family by two keys and derives the whole configuration from their shapes;
the same derivation applied to the pack gives

| Field | Derivation in code | Measured |
|---|---|---|
| `dim` | `shared_block_modulation.weight.shape[0] // 6` | **3072** |
| `ffn_dim` | `layers.0.proj.ffn_up_gate.weight.shape[0] // 2` | **8192** |
| `num_heads` | `dim // 128` | **24** |
| `head_dim` | not returned separately; fixed by `num_heads = dim // 128` (`dim = num_heads × 128`) | **128** |
| `num_layers` | max index over `layers.\d+.` + 1 | **42** |
| `text_dim` | `text_embedder.proj.weight.shape[1]` | **4096** |
| `latent_channels` | `video_embedder.weight.shape[1]` | **128** |
| `fused_qkv` | `layers.0.proj.qkv.weight` present | **True** |

The `// 6` and `// 2` follow from the model definition: `shared_block_modulation` is
`Linear(dim, 6 * dim)` whose output is unflattened to six modulation vectors, `ffn_up_gate` is
`Linear(dim, 2 * ffn_dim)` fusing the gate and up projections, and the model sets
`head_dim = dim // num_heads`. Detection is **fatal on failure** — a file without
`shared_block_modulation.weight` aborts rather than producing a pack with the wrong geometry, and a
file with the first key but not `layers.0.proj.ffn_up_gate.weight` aborts with an explicit
"signature incomplete" error instead of guessing the feed-forward width. `diag_impact.py` runs the
same signature test before loading anything (`verify_moss_signature`), over the three prefix forms
(`model.diffusion_model.`, `diffusion_model.`, root).

### 4.4 No Conv2d on this family

The reference checkpoint holds **0** four-dimensional weights, measured on the artifact itself. The
rotation branch for `Conv2d` exists (`rotate_weight_conv2d` in the converter) but never fires here,
and no run recorded in this repository exercises it; `diag_impact.convrot_int8_quant_error` returns
`None` for `ndim != 2` and the diag loop enumerates only 2-D weights. A MOSS-Image checkpoint with
a convolutional patch embedder would take the 4-D path in the converter (permute to
`(O, kH, kW, I)`, flatten the kernel axes, apply the same group-wise rotation along $I$, permute
back) — the same matrix, the same divisor rule, a different index order — but the impact probe has
no 4-D branch, so such a layer would be absent from the ranking.

### 4.5 The candidate size table

The 185 candidates are the four block modules over 42 blocks plus 17 weights outside the blocks.
The shapes were read from the header of the reference pack (§4.2):

| Module | Shape $[O, K]$ | Count |
|---|---|---|
| `layers.N.proj.qkv` | `[9216, 3072]` | 42 |
| `layers.N.proj.o` | `[3072, 3072]` | 42 |
| `layers.N.proj.ffn_up_gate` | `[16384, 3072]` | 42 |
| `layers.N.proj.ffn_down` | `[3072, 8192]` | 42 |
| `shared_block_modulation` | `[18432, 3072]` | 1 |
| `video_head_modulation` | `[6144, 3072]` | 1 |
| `text_embedder.proj` | `[3072, 4096]` | 1 |
| `text_embedder.blocks.{0,1}.qkv` | `[9216, 3072]` | 2 |
| `text_embedder.blocks.{0,1}.proj` | `[3072, 3072]` | 2 |
| `text_embedder.blocks.{0,1}.ffn_up` | `[8192, 3072]` | 2 |
| `text_embedder.blocks.{0,1}.ffn_gate` | `[8192, 3072]` | 2 |
| `text_embedder.blocks.{0,1}.ffn_down` | `[3072, 8192]` | 2 |
| `time_embedding.0` | `[3072, 256]` | 1 |
| `time_embedding.2` | `[3072, 3072]` | 1 |
| `video_embedder` | `[3072, 128]` | 1 |
| `final_linear_video` | `[128, 3072]` | 1 |

`42 × 4 + 17 = 185` accounts for every candidate; `17 = 1 + 1 + 1 + 10 + 2 + 1 + 1`. Summed over the
185 shapes, $\sum O = 1{,}433{,}728$ and $\sum O K = 5{,}081{,}923{,}584$ — both equal to the sums
read from the pack's tensor headers (§11.2).

---

## 5. The impact tool (`moss/diag_impact.py`, 774 lines)

### 5.1 CLI surface

| Argument | Default | Meaning |
|---|---|---|
| `base` (positional) | — | The baseline DiT safetensors: the FP16/bf16 MOSS-Image checkpoint the pack is built from. |
| `out` (optional positional) | `<repo>/impact/impact_<stem>.json` | Output json. A bare name resolves into `<repo>/impact/`; a path with a directory part is used as given. |
| `--clip_path` | required | MOSS-Image text encoder (Qwen3.5-9B, `CLIPType.MOSS_IMAGE`). |
| `--comfy_path` | `<repo>/ComfyUI-master` | ComfyUI root (must contain `comfy/ldm/moss_image/model.py`). |
| `--steps` | 25 | Trajectory denoising steps. |
| `--seed` | `42` | Comma-separated trajectory seeds. The stored impact is the mean across seeds. |
| `--width`, `--height` | 1024, 1024 | Latent size; the latent is `[1, 128, H/16, W/16]`. |
| `--prompt` | `masterpiece, best quality, 1girl, solo, standing, simple background` | Positive prompt. |
| `--negative` | `""` | Negative prompt. |
| `--cfg` | 1.0 | CFG (MOSS-Image default 1.0). |
| `--sampler`, `--scheduler` | `euler`, `simple` | Sampler and scheduler names passed to `comfy.sample.sample`. |
| `--groupsize` | 256 | Preferred group size; the divisor rule (§2.4) adapts it per layer. |
| `--artifact` | None | Optional ConvRot INT8 pack: narrow the candidate list to the layers that pack holds as INT8 (§5.3). |
| `--protect_list` | None | json/txt of layer names to exclude from measurement (§5.3). |
| `--limit` | None | Measure only the first N targets (debug). |
| `--progress-every` | 25 | Progress print cadence. |

The tool prints its measurement settings before running: the pristine line
`[*] pristine run (steps=…, seed=…, cfg=…, sampler/scheduler, WxH)`, the seed list
`[*] multi-seed impact: N seeds -> [...]`, and the target counts
`[target] modules eligible for ConvRot INT8: M` and `[target] measuring: N`. The defaults for steps,
resolution, cfg, sampler and scheduler are the gate's defaults (§9.3); the seeds are the tool's own
(`42` by default), not the gate's 25-seed list.

### 5.2 Setup and load path

1. **Determinism switches before anything is loaded**:
   `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`, so cuDNN
   selects deterministic algorithms and does not autotune between runs. Together with the re-seeded
   noise of step 5, this is what lets the pristine-vs-probe difference be attributed to the layer.
2. **Signature gate first**: `verify_moss_signature(args.base)` opens the checkpoint with
   `safe_open` (cpu) and accepts the file only if one of the three prefix forms carries
   `shared_block_modulation.weight` together with `layers.0.proj.ffn_up_gate.weight`. A file that
   has one but not the other raises
   `MOSS-Image signature incomplete: shared_block_modulation present but <prefix>layers.0.proj.ffn_up_gate.weight missing`;
   a file with neither raises
   `Not a MOSS-Image checkpoint: missing shared_block_modulation.weight (under model.diffusion_model. / diffusion_model. / root)`.
   Both are raised **before** `setup_comfy` — a wrong file never reaches the sampler.
3. **Comfy import and DiT load**: `setup_comfy(comfy_path)`, `import_comfy()`, then under
   `_clear_argv_for_comfy()` so Comfy's own argument parser does not see this script's flags,
   `patcher = comfy.sd.load_diffusion_model(os.path.abspath(args.base), {})`, `net = patcher.model`,
   `net.eval()`.
4. **Text encode with the CLIP on CPU**: `load_moss_clip_and_encode(clip_path, prompt, negative)`
   loads `comfy.sd.load_clip(ckpt_paths=[clip_path], embedding_directory=None, clip_type=CLIPType.MOSS_IMAGE, model_options={"load_device": cpu, "offload_device": cpu, "initial_device": cpu})`,
   runs `clip.encode_from_tokens_scheduled(clip.tokenize(prompt))` and the same for the negative,
   moves every tensor of both returned conditionings to CPU, calls
   `clip.cond_stage_model.cpu()`, `mm.unload_model_and_clones(patcher)` for the CLIP patcher, deletes
   the clip and calls `torch.cuda.empty_cache()`. The print `  [Offload] CLIP (Qwen3.5-9B) unloaded.`
   marks that the 9B encoder is out of VRAM before the first trajectory — the encode is done once and
   its conditionings are reused for the pristine run and for every layer probe. (The DiT itself is
   never offloaded: every probe runs on the device the base was loaded to.)
5. **Fixed starting latent**: `make_latent(model, width, height)` builds
   `torch.zeros([1, 128, height // 16, width // 16], device=mm.intermediate_device(), dtype=torch.float32)`
   and passes it through `comfy_sample.fix_empty_latent_channels(model, latent)`. Every run in the
   measurement — pristine and every probe, every seed — starts from this same latent object (moved to
   the model device once if needed). `comfy_sample.prepare_noise(latent0, seed, None)` seeds a
   generator with `torch.manual_seed(seed)` and draws standard-normal noise of the latent's shape on
   the CPU, so the starting noise depends only on the seed and the shape. `torch.manual_seed` also
   resets the global generators, so every trajectory call — pristine or probe — begins from the
   same random state.

### 5.3 Target enumeration

The base model's `named_modules()` is scanned once:

- skip modules without a tensor `weight`;
- skip `weight.ndim != 2`;
- compute `gs = convrot_group_size_for_features(int(weight.shape[1]), args.groupsize)`; skip if
  `None`;
- store `mods[name] = (module, gs)`.

This makes the **diag target set** exactly "2-D modules whose `in_features` has a power-of-4 divisor
reached from `--groupsize` by dividing by 4" (with the default 256: a divisor of 256). There is no
structure exclusion: norms, embeddings and modulation linears are
included whenever they have a 2-D weight and a valid divisor — that is the same rule the converter
uses to decide which layers can be rotated. The print `[target] modules eligible for ConvRot INT8: M`
reports the count; on the 185-candidate reference geometry it is 185.

**`--artifact <pack>` narrowing.** The tool reads the pack's `_quantization_metadata`, takes the
`layers` keys (the layers the pack holds as INT8), strips `model.diffusion_model.` /
`diffusion_model.` from each, and tries to resolve it against the module names as
`diffusion_model.{b}` first, then `b` (Comfy's `BaseModel` prefixes `named_modules()` names with
`diffusion_model.`). Unresolved entries are counted as "not eligible" and dropped; duplicates are
removed; the print is
`[target] artifact mode: {len(wanted)} pack layers -> {len(targets)} measured; excluded {len(skipped)} not eligible`.
`_quantization_metadata.layers` lists only the layers a pack holds as INT8, so `--artifact` shrinks
the measured set to those layers and the protected layers of a hybrid pack drop out of the ranking.
The impact ranking for a new reverse selection must cover **all** candidates, so the plain
(no `--artifact`) enumeration is the correct input for a fresh reverse run; the option is for
re-measuring the INT8 subset of an existing pack.

**`--protect_list <json|txt>`.** The file is a json (optionally under keys `protected` / `layers` /
`names` / `protect`, else a list or a dict whose keys are the names) or a text file with one name
per line. Each name has a trailing `.weight` removed and the model prefixes
(`model.diffusion_model.`, `diffusion_model.`) stripped; the target list is then filtered by exact
string membership, `t not in protect`; the print is
`[target] protect_list: N names -> excluded X of Y`. The enumerated target names carry the prefix
that Comfy's `BaseModel` gives to `named_modules()` (`diffusion_model.…`, the form the artifact
branch tries first), while the normalized list names carry none. A list written with plain layer
names therefore matches no target and the filter excludes 0. Read the printed `excluded X of Y`
after using this option; `X = 0` means the list did not act. (This follows from the code —
`comfy/model_base.py` stores the DiT as the attribute `diffusion_model`, and the tool's own artifact
branch tries `diffusion_model.{b}` first; the option was not run for this guide.)

**`--limit N`** keeps `targets[:N]` after the filters. It is a debug switch: the stored impacts for
the remaining layers are absent from the json, and the converter treats missing entries as
"no impact" (`no_impact` count) rather than guessing.

### 5.4 One trajectory: `run_trajectory`

```
noise = comfy_sample.prepare_noise(latent0, seed, None)
xs = []
def cb(step, x0, x, total_steps):
    xs.append(x.detach().float().cpu())
with torch.no_grad():
    comfy_sample.sample(
        patcher, noise, steps, cfg, sampler, scheduler,
        positive, negative, latent0, denoise=1.0,
        disable_noise=False, start_step=None, last_step=None,
        force_full_denoise=False, noise_mask=None,
        callback=cb, disable_pbar=False, seed=seed,
    )
return xs
```

- **The production sampler**: `comfy.sample.sample` — the same entry the benchmark
  (`benchmark/moss_int8_traj_compare.py`) uses, with the same `denoise=1.0`, a `noise` tensor drawn
  from the same latent shape and seed, and `cfg`/`sampler`/`scheduler` passed through from the CLI.
  `prepare_noise(latent0, seed, None)` draws standard-normal noise on the CPU from a generator
  seeded with `torch.manual_seed(seed)`; it is called at the start of every trajectory, so the
  pristine run and the probe run of one seed begin from the same noise.
- **What is recorded**: the callback receives the step index and the latent `x` that was the
  *input* of that step's model evaluation (`sample_euler` calls it after the evaluation and before
  the Euler update), and it stores that tensor as `float32` on CPU. `xs` therefore has one entry per
  step, in step order — `len(xs) = T = steps` — and record $i$ is the input of step $i$ (§2.6).
  Detaching and copying to CPU keeps the list independent of the sampler's later in-place updates
  and out of the GPU memory high-water mark.
- **Restoration of the trained weights is not this function's job**: `run_trajectory` never mutates
  the model. The probe loop (§5.5) owns the weight swap and the `finally` restore.

### 5.5 The per-layer probe loop

```
seeds = [int(x.strip()) for x in str(args.seed).split(",") if x.strip()]
if not seeds:
    raise SystemExit("no seeds given")
per_seed = {}
for seed in seeds:
    x_ref = run_trajectory(patcher, positive, negative, latent0, seed=seed, steps=..., ...)
    for n in targets:
        m, gs = mods[n]
        w0 = m.weight.data.clone()
        qerr = convrot_int8_quant_error(w0, gs)
        if qerr is None:
            print(f"  SKIP (no group): {n}"); continue
        m.weight.data.copy_(qerr.to(w0.dtype))
        try:
            x_t = run_trajectory(patcher, positive, negative, latent0, seed=seed, ...)
            imp = sum(rel_mse(x_t[i], x_ref[i]) for i in range(len(x_ref))) / len(x_ref)
        except Exception as e:
            print(f"  ERR {n}: {e}"); imp = float("nan")
        finally:
            m.weight.data.copy_(w0)
        del w0, qerr
        if math.isfinite(imp):
            per_seed.setdefault(_pack_key(n), []).append(float(imp))
```

Properties that the numbers depend on:

1. **One pristine trajectory per seed.** `x_ref` is computed once before the target loop and reused
   for every layer probe of that seed. The 185 probes of a seed therefore all compare against the
   same reference tensor list.
2. **The injected weight is the ConvRot INT8 reconstruction in the original basis.**
   `convrot_int8_quant_error(w0, gs)` (§2.3) takes the module's own weight `w0` (cloned so the
   in-place `copy_` cannot disturb the original), rotates it, quantizes per out-channel, dequantizes
   and un-rotates; the result is copied into `m.weight.data` **rounded to the module's storage
   dtype** `w0.dtype` (`bfloat16` or `float16`, §2.3). The injected error is therefore
   $\operatorname{round}(W_q) - W$, with $W$ the base weight in the same storage dtype.
3. **`qerr is None` means "not probeable" and is skipped, not scored 0.** For a 2-D weight this can
   only happen if no group size divides `in_features` — such a module would not be in `mods` in the
   first place (§5.3), so the print is a defensive branch. A skipped layer receives no impact entry.
4. **The probe result is the mean over all records** of `rel_mse(x_t[i], x_ref[i])`. Both
   lists come from the same sampler configuration, so `len(x_t) == len(x_ref)` ($T$). `rel_mse`
   normalizes by the energy of the **pristine** latent $\sum (x^{\text{ref}})^2$ — the denominator is
   the reference, the numerator is the squared perturbation — making the value the fractional energy
   of the drift the layer has produced at that record. The first record is the common starting
   noise in both runs, so its term is 0 (§2.6).
5. **An exception is recorded as `nan` and excluded.** The `except` prints `  ERR {name}: {e}` and
   sets `imp = nan`; the `finally` still restores `w0`. Only finite values are appended to
   `per_seed`. A layer that errored on every seed is absent from `impacts` entirely; a layer that
   errored on some seeds has `n_seeds < len(seeds)` and is excluded from `rank_per_seed` and from
   the Spearman pairs (only `complete` rows — `len(vals) == len(seeds)` — enter those).
6. **Restoration is the clone written back verbatim.** `m.weight.data.copy_(w0)` in `finally`
   returns the exact original storage (a clone of the pre-probe tensor, same dtype, same bits);
   `del w0, qerr` drops the references. The next probe starts from the pristine weight.
7. **Key namespace.** `_pack_key(n)` strips `model.diffusion_model.` / `diffusion_model.` if present
   and prefixes `model.diffusion_model.` — the keys in `impacts` are thus the pack's **tensor-key**
   spelling (`model.diffusion_model.layers.0.proj.qkv`), whereas `_quantization_metadata.layers`
   uses the prefix-free short name (`layers.0.proj.qkv`, §8.1). Both consumers normalize before
   matching — `gen_reverse_int8.py` with `_strip_model_prefix` and `_strip_weight_suffix`, the v1.1
   converter with `_short_name` — so either spelling resolves.

Per-seed loop structure: for each seed, one pristine run followed by one probe run per target. A
run of the tool with `--seed 42` on 185 targets performs `1 + 185 = 186` trajectories for the single
seed; with a comma list of $n$ seeds it performs $n \times (1 + |\text{targets}|)$ trajectories.

### 5.6 Aggregation and the json payload

After the seed loop:

```
mu = sum(vals) / len(vals)
var = sum((v - mu) ** 2 for v in vals) / len(vals)       # population variance
impacts[key] = mu
impact_stats[key] = {"mean": mu, "std": var ** 0.5, "max": max(vals),
                     "p95": _p95(vals), "n_seeds": len(vals), "per_seed": vals}
complete = [k for k, v in per_seed.items() if len(v) == len(seeds)]
for i_seed, seed_value in enumerate(seeds):
    ordered = sorted(complete, key=lambda k: per_seed[k][i_seed])
    for pos, k in enumerate(ordered):
        impact_stats[k].setdefault("rank_per_seed", {})[str(seed_value)] = pos + 1
```

- `std` divides by $n$ (population), not $n-1$.
- `p95` is `sorted(vals)[int(round(0.95 * (len(vals) - 1)))]` — the nearest-index order statistic,
  `None` when the list is empty. With one seed, mean = max = p95 = that seed's value, std = 0.
- `rank_per_seed` gives 1-based positions in the **ascending** impact order (1 = lowest = safest);
  it is attached only to complete layers, for every seed in the list.
- `seed_rank_correlation` carries a `pairs` list only when `len(complete) >= 2 and len(seeds) >= 2`:
  for each
  seed pair `{a, b}`, `rho` is the Spearman rank correlation of the two per-seed value vectors over
  the complete layers (`_rank_average` gives 1-based average ranks with ties sharing the mean
  position, `_spearman` is the Pearson correlation of those rank vectors), plus `n_layers`; the
  block carries `pairs`, `rho_min` and `rho_mean` (None if no pair produced a number or fewer than
  two seeds). It is a stability report for the ordering, not an input to any selection.

The payload written with `json.dump(payload, f, indent=1)`:

| Field | Content |
|---|---|
| `x_ref_norm` | `float((xr * xr).sum())` of the last record of the pristine run of the last seed (`x_ref[-1]`, float32 reshaped to `(1, -1)`): the energy of the latent that enters the last step. |
| `steps` | `args.steps`. |
| `seeds` | The parsed seed list. |
| `impact_stats` | Per-layer `{mean, std, max, p95, n_seeds, per_seed}` plus `rank_per_seed` for complete layers. |
| `impacts_per_seed` | The raw per-seed list per layer (`per_seed`). |
| `seed_rank_correlation` | `{pairs: [{a, b, rho, n_layers}], rho_min, rho_mean}`. |
| `cfg`, `sampler`, `scheduler`, `width`, `height` | The sampling settings of the measurement. |
| `base` | `os.path.abspath(args.base)` — the checkpoint the impact was measured on. |
| `impacts` | The map the reverse builder and the converter read: layer key → mean impact. |

The measurement settings are stored **inside** the json: `steps`, `seeds`, `cfg`, `sampler`,
`scheduler`, `width`, `height` and `base` travel with the numbers. A consumer can therefore verify
that the json was measured on the checkpoint it is about to convert and at the settings the gate
uses. The `impacts` map is the only field the v1.1 converter and `gen_reverse_int8.py` read
(`payload.get("impacts")`), but the recorded settings are the evidence for §13's contract that an
impact json measured on another checkpoint, another step count or another resolution is not a valid
ranking for this pack.

### 5.7 Operational contract of the measurement

- **One checkpoint per json.** The `base` field records the absolute path of the measured
  checkpoint; the ranking is a property of that checkpoint's weights and of the sampling settings.
  A json measured on a different checkpoint is a different ranking and must not be passed to a
  converter or reverse builder for this one.
- **Settings are part of the measurement.** `--steps` (default 25), `--width/--height` (1024),
  `--cfg` (1.0), `--sampler euler` and `--scheduler simple` default to the values the acceptance
  gate also uses; `--seed` defaults to `42`, while the gate compares packs on its own 25-seed list.
  Changing any of them changes the trajectory and therefore the
  impact values; the stored fields make a mismatch visible.
- **The full candidate surface is measured without narrowing.** `--artifact`, `--protect_list` and
  `--limit` exist to narrow a debug run; a reverse ranking intended for production is measured on
  the full `[target] measuring:` count (185 for the reference geometry) on the unmodified base.
- **The score is a relative MSE, not a cosine and not an image metric.** It is the quantity defined
  in §2.6; a small impact is not a statement about the picture, and the gate (§9) is the only
  acceptance of the assembled pack.
- **GPU time and memory.** Each trajectory holds one latent list of $T$ CPU float32 tensors per
  run; the 9B text encoder is loaded once on CPU and unloaded before the pristine run. The tool is
  single-process and assumes it has the GPU: only one is run at a time.
- **Output resolution.** `_resolve_impact_out`: no `out` → `<repo>/impact/impact_<stem>.json`
  (`<stem>` = base file name without extension); `out` without a directory part →
  `<repo>/impact/<out>`; otherwise the given path. Parent directories are created.
- **Exit conditions.** A wrong signature exits with the ValueError of §5.2; an empty seed list exits
  with `no seeds given`; an unreadable base or missing `--clip_path` fails in the loader before any
  trajectory. A run that produced no finite impact writes a json with an empty `impacts` map, which
  both consumers reject explicitly (`impact json has no impacts map`).

---

## 6. The reverse builder (`moss/gen_reverse_int8.py`, 175 lines)

### 6.1 CLI surface

| Argument | Meaning |
|---|---|
| `k` (positional, int) | Number of highest-impact layers to reverse to `bf16`/`fp16`. |
| `out_name` (positional) | Output filename, e.g. `<model>_hswq_convrot_int8_s{K}.safetensors`. |
| `src` (positional) | The all-INT8 ConvRot MOSS-Image pack (rotated) — the output of the v1.1 converter with `--keep_sensitive 0`. |
| `impact` (positional) | The impact json from `moss/diag_impact.py`. |
| `--out-dir` | Output directory, default `.`. |
| `--fp16` (required) | The original bf16/fp16 MOSS-Image base checkpoint — **the same model the pack was built from**. The reversed layers take their original weights from this file. |

`--fp16` is `required=True` by code: there is no path that reconstructs a reverted layer from the
INT8 pack (that would be a dequantized approximation, not the source tensor).

### 6.2 The algorithm, line by line

1. **Read the ranking** (L80-84): `impacts = payload.get("impacts")`; a missing or empty map exits
   with `Error: impact json has no impacts map: <path>`.
2. **Rank descending** (L85-89):
   `ranked = sorted(((_strip_weight_suffix(str(k)), float(v)) for k, v in impacts.items()), key=lambda kv: kv[1], reverse=True)`.
   `_strip_weight_suffix` removes a trailing `.weight` if the key happens to carry one. The sort
   is stable; ties keep the json's insertion order, but no tie-breaking rule is defined or claimed
   — equal impacts are equal by the measured value. The print
   `ranked layers available: N (descending trajectory impact, highest/sensitive first)` is the
   count of entries in the json, not of the pack.
3. **Load the source pack** (L95-101): `safe_open(a.src, cpu)` → `keys = list(f.keys())` →
   `raw_meta = f.metadata() or {}` → `meta = json.loads(raw_meta.get("_quantization_metadata", '{"layers":{}}'))`
   (a non-dict `layers` is replaced by `{}`) → `sd = {k: f.get_tensor(k) for k in keys}` — every
   tensor of the source pack is materialized into a Python dict. The source is never modified on
   disk; the output is a new file.
4. **Prefix convention** (L104-106): `prefix = "model.diffusion_model."` if any key of the source
   starts with it, else `""`. The pack's own keys decide the spelling; the json keys are matched
   with the same strip.
5. **For each of `ranked[:k]`** (L111-151), `L` being the impact-json layer name (suffix stripped):
   - `L_stripped = _strip_model_prefix(L)`.
   - `wk = prefix + L_stripped + ".weight"`; if not a key of the source, `wk = L + ".weight"`.
   - If `wk not in key_set` **or** `sd[wk].dtype != torch.int8`: count
     `n_skip_not_found += 1` and `continue`. Only a layer the source pack actually holds as INT8 is
     reverted; a JSON entry that names a non-candidate (a norm, an embedding, a layer the pack
     already had in float) is skipped, not forced.
   - `base_k = wk[:-len(".weight")]` (the module's key with the pack's prefix).
   - **The original weight** is looked up in the base in this candidate order:
     `(wk, L + ".weight", prefix + L_stripped + ".weight", L_stripped + ".weight")`; the first that
     is a key of the base wins; if none is, `n_skip_base_missing += 1` and `continue` — the layer is
     not reverted and the pack is not written with a fabricated weight.
   - `w0 = bf.get_tensor(wk_base)` — read from `a.fp16` in its **stored dtype** (`bfloat16` or
     `float16`), not converted.
   - `sd[wk] = w0` — the INT8 weight tensor is replaced by the original tensor object.
   - Delete `{base_k}.weight_scale` and `{base_k}.comfy_quant` if present in `sd`. A reverted layer
     has no scale and no serialized stamp: no orphan quantization metadata survives for it.
   - **Bias**: if `{base_k}.bias` is in `sd` and `{wk_base without .weight}.bias` is in the base,
     `sd[bk] = bf.get_tensor(bk_base)`. When the base carries a bias for this layer, the reverted
     layer gets the original bias; this also undoes any Card 1 delta an all-INT8 source pack may
     have written into that bias (§7.4). When the base has no bias key, the source pack's bias (if
     any) is untouched.
   - **Metadata**: pop the layer entry under all three spellings
     `(base_k, L_stripped, L)` from `meta["layers"]`.
   - `n_reverted += 1` and print
     `  reverse: {base_k}  impact={imp_val:.6e}  -> {w0.dtype}  shape={tuple(w0.shape)}`.
   - After the loop: `reverted {n_reverted} layers to original dtype (skipped: not-int8-in-source={n_skip_not_found}, base-missing={n_skip_base_missing})`
     and `remaining INT8 layers in metadata: {len(meta['layers'])}`.
   - **Refusal**: `if n_reverted == 0: raise SystemExit("Error: 0 layers reverted; refusing to save an unchanged pack")`.
6. **Save** (L161-170): the metadata dict is rebuilt from the source's `raw_meta`: every existing
   entry is kept (`bytes` decoded as UTF-8), `_quantization_metadata` is replaced by
   `json.dumps(meta)`, and if the source had none the new one is inserted. `save_file(sd, OUT, metadata=out_meta)`.
   The print `saved: <path> <bytes / 1e9> GB (decimal)` reports the decimal GB. Parent directories
   of `OUT` are created.

### 6.3 What the output guarantees

For an all-INT8 source pack, a matching base and `0 < k ≤ len(ranked)`:

| Property | Why |
|---|---|
| Reverted layer weights are byte-identical to the base checkpoint's tensors | They are read from the base through `get_tensor` in the stored dtype and written unchanged. |
| Non-reverted tensors are byte-identical to the source pack | They are carried in `sd` from the source `get_tensor` results and re-saved; only the keys of §6.2.5 are replaced or deleted. |
| Reverted layers carry no `.weight_scale`, no `.comfy_quant`, no metadata entry | The two keys are deleted and all three metadata key spellings are popped. |
| The metadata still describes every remaining INT8 layer | `meta["layers"]` starts as the source's and only the reverted layers' entries are popped; `remaining INT8 layers in metadata` equals the number of INT8 `.weight` tensors left in `sd`. |
| `Converted` and metadata counts agree | The source pack's identities (INT8 weights = stamps = scales = metadata entries, §8.3) hold on the saved file; the reverse removes one scale, one stamp and one metadata entry per reverted layer. |
| An empty selection is not written | `n_reverted == 0` exits before `save_file`. |
| Output name is what was asked | `OUT = os.path.join(a.out_dir, a.out_name)`; the size print uses `os.path.getsize(OUT)`. |

### 6.4 Known boundaries of this script

- **Whole-pack materialization.** All tensors of `src` are read into `sd` before any is modified;
  this needs host RAM for the full pack plus the K reverted tensors, and the final `save_file`
  needs the output buffer. The tool is for a workstation with the pack's size in RAM, not a
  streaming rewrite.
- **Selection is positional over `impacts` only.** If the json contains keys for layers the source
  pack does not hold as INT8, they are skipped (`not-int8-in-source`) and do not consume K; the
  effective revert count (`reverted N`) is the number of layers honoured. `ranked layers available`
  is the number of json keys; compare it with `reverted N` and the skip counters after a run.
- **No K assertion against the candidate count.** `k` larger than the number of ranked layers
  simply reverts all of them; `k` equal to 0 reverts none and hits the refusal exit. The meaning of
  `k` is "the first k of the descending ranking", not "exactly k layers of a particular subset".
- **The base must be the same model.** Nothing in the script compares a reverted tensor's shape
  against the INT8 weight's shape beyond the base lookup: a base from a different checkpoint with
  the same key names would silently produce a mixed pack. The contract is item 4 of §13.

### 6.5 Synthetic exercise of the builder

On a synthetic MOSS-geometry checkpoint (three named `ffn_down` modules `[8, 8]`, one
`shared_block_modulation`, one `ffn_up_gate`) with a 3-layer INT8 pack and an impact map
`{A: 0.5, B: 0.1, C: 0.9}`, running `gen_reverse_int8.py 2 ...` produced: `ranked layers available: 3`;
layers `C` (0.9) and `A` (0.5) reverted to the base dtype with their scales and stamps removed and
their metadata entries popped (metadata `3 -> 1`); the 0.1 layer left INT8; the bias of a reverted
layer equal to the base bias; `reverted 2 layers to original dtype (... skipped 0, 0)`;
`remaining INT8 layers in metadata: 1`; the saved file loaded with the two reverted weights and
scales exactly equal to the base's tensors. This is a synthetic-checkpoint test of the mechanics
(selection order, key matching, metadata pop, scale/stamp removal, bias restore, refusal), not a
measurement of any real model's quality.

---

## 7. The v1.1 converter (`moss/hswq_convrot_int8_moss_v1.1.py`, 1,343 lines)

### 7.1 What is shared with v1.0 and what changed

The v1.1 converter is the v1.0 file with the **v1.0 composite ranking removed** and the **v1.1
reverse protection added**. The quantization path is unchanged: the same signature detection, the
same candidate rule, the same `build_hadamard` / `convrot_group_size_for_features` /
`rotate_weight` / `rotate_weight_conv2d`, the same `pack_channelwise` and `pack_tensorwise`, the same
stamp encoding (`_encode_comfy_quant`), the same Card 1 bias correction, and the same output
metadata shape (`{"format_version": "1.0", "layers": {...}}` — the `format_version` string is the
pack layout version and is "1.0" in v1.1 as well).

What changed, as code facts:

| v1.0 part | Status in v1.1 (`moss/hswq_convrot_int8_moss_v1.1.py`) |
|---|---|
| DualMonitor x HistMSE composite ranking | **Removed.** The six functions that implement it in the v1.0 file (`_pool_midranks`, `_true_median`, `_iqr`, `_derive_dm_hist_weights`, `_composite_dm_hist`, `_histogram_mse_score`) are absent from the v1.1 file (checked by name on both modules); no histogram computation remains, and the word survives only in a header comment stating that the composite ranking is v1.0. |
| `--keep_sensitive M` ranked by the v1.0 composite | **Replaced** by the `diag_impact.py` ranking: `--keep_sensitive K` requires `--impact <json>`, sorts descending impact and reverts the top K. |
| DualMonitor calibration | Kept, but only as the **Card 1 consumer**: `run_dual_monitor = use_bias or have_calib_paths` — it runs only when `--bias_correction` is set or both calibration paths are given. It has no role in selecting protected layers. |
| `--keep_sensitive 0` | Default: complete all-INT8 ConvRot pack (no layer reverted), the input `gen_reverse_int8.py` consumes. |
| `--per_channel_int8` | Kept: plain (non-ConvRot) branch only, `format: "int8_tensorwise"` with a channelwise scale; the ConvRot branch ignores it. In v1.1 ConvRot is ON by default and the plain path is for modules with no eligible group size. |

The model type constant is `_MODEL_TYPE = "Moss-v1.1"`, `_DEFAULT_GROUPSIZE = 256`.

### 7.2 CLI surface

`--model` / `--input` (dest `model`, required) — the input checkpoint; `--output` (required) — the
output `.safetensors`; `--per_channel_int8` (flag); `--bias_correction` (flag); `--calib_file`;
`--clip_path`; `--comfy_path`; `--num_calib_samples` (32); `--num_inference_steps` (25);
`--no-convrot` (store_false into `enable_convrot`; default True); `--group_size` (256);
`--keep_sensitive` (int, default 0; help: v1.1 reverse protection needs `--impact`; top M highest
trajectory-impact layers → original dtype; 0 = disabled, complete all-INT8 pack); `--impact`
(default None; the impact json from `moss/diag_impact.py`; required when `--keep_sensitive > 0`);
`parser.set_defaults(enable_convrot=True)`.

### 7.3 The guard matrix (L886-915)

| Condition | Result |
|---|---|
| `keep_sensitive > 0` and no `--impact` | `ValueError: v1.1 keep_sensitive requires --impact <impact json from moss/diag_impact.py> (trajectory-impact reverse ranking; DualMonitor composite ranking is v1.0 only)` |
| `--impact` given but file does not exist | `FileNotFoundError: impact json not found: <path>` |
| `--impact` given with `--keep_sensitive 0` | Print `  [impact] --impact given with --keep_sensitive 0: nothing is protected` and continue — a complete all-INT8 pack is written |
| `--bias_correction` without both `--calib_file` and `--clip_path` | `ValueError: DualMonitor requires --calib_file and --clip_path (bias and path-only runs require both paths; there is no DualMonitor-less path)` |
| DualMonitor requested (`bias` or both calib paths) and either file missing | `FileNotFoundError: calib_file not found: …` / `clip_path not found: …` |
| DualMonitor requested on a non-CUDA device | `RuntimeError: MOSS-Image DualMonitor calib requires CUDA.` |
| Both calib paths given without `--bias_correction` | DualMonitor runs (calibration computed, no delta applied): the print says `calibration still runs (no bias delta applied)` |

The guard matrix is the v1.1 contract: there is no code path that ranks layers by the v1.0
composite, and there is no path that runs `--keep_sensitive K` without an impact json.

### 7.4 The conversion loop and the Card 1 pending list

For each candidate weight the converter chooses its branch and records the INT8 tensors (same code
as v1.0, L974-1075):

- **ConvRot Linear / Conv2d (`enable_convrot` and a valid group size)** — rotate with the
  group-wise Hadamard, `q, scale = pack_channelwise(w_rot)`, `quant_config = {"format":
  "int8_tensorwise", "convrot": True, "convrot_groupsize": int(used_gs)}`; increment
  `convrot_linear` / `convrot_conv2d`, store `layer_convrot_gs[module_key] = used_gs`.
- **Plain branch** — a module with no eligible group size (or `--no-convrot`): `pack_channelwise`
  if `--per_channel_int8` else `pack_tensorwise(w_fp)`; `quant_config = {"format":
  "int8_tensorwise"}`; increment `plain_int8_count`.
- **Write-out**: `weight_dq = q.float() * scale`; `new_state_dict[key] = q`;
  `{module_key}.weight_scale = scale`; `{module_key}.comfy_quant = _encode_comfy_quant(quant_config)`;
  `quant_meta_layers[_meta_base_key(module_key)] = dict(quant_config)`;
  `converted_module_keys.append(module_key)`; `converted_count += 1`.

When `--bias_correction` is on, the per-layer delta is computed from the calibrated activation mean:
`rot_gs = layer_convrot_gs.get(module_key)`; if the layer was rotated, the mean is rotated to the
same basis (`rotate_weight(act_mean.unsqueeze(0).float(), h_bc, rot_gs).squeeze(0)` with
`h_bc = build_hadamard(rot_gs, cpu, float32)`); `delta = compute_int8_bias_delta(w_fp, weight_dq, act_mean)`
is stored **pending** as `bias_corr_pending[module_key] = (-delta).detach().float().cpu()`. A
None delta (shape mismatch) increments `bias_corr_skipped_bad_shape`; a missing activation mean
increments `bias_corr_skipped_no_act`. The deltas are applied **after** the reverse protection
step, so a layer that is reverted receives none (§7.5), and only layers that still have a `.bias`
key take a delta (`bias_corr_skipped_no_bias` otherwise).

**The correction, and why the rotation cancels.** For a layer $y = Wx + b$ whose quantized form
computes $y_q = W_q x + b'$, matching the mean output under the layer's input mean $\mu_x$ gives
$\Delta b = -(W_q - W)\,\mu_x$ (derivation in §2.9 of the v1.0 guide). Under ConvRot the converter
forms the delta in the rotated basis, from the rotated weight error $E = dq_{\text{rot}} - W_{\text{rot}}$
and the rotated input mean $H_g\mu_x$ (that is what the `rotate_weight` call on `act_mean` produces):

$$-\big(dq_{\text{rot}} - W_{\text{rot}}\big)\,H_g\mu_x \;=\; -\,E H_g\,\mu_x \;=\; -(W_q - W)\,\mu_x$$

because $E H_g = \varepsilon = W_q - W$ (§2.3) and $H_g^\top = H_g$. The rotated-basis contraction
therefore equals the unrotated one exactly. The converter prints a WARN calling the ConvRot form
approximate; what is approximate is the input mean, which DualMonitor measures on the float DiT,
not the algebra. Measured with the real functions on a random $64\times768$ weight and a random
$\mu_x$: in `float64` the two contractions differ by **3.5e-14** (largest entry of the delta
0.503), and the converter's `float32` path (`pack_channelwise`, `rotate_weight`,
`compute_int8_bias_delta`) reproduces $(W_q - W)\mu_x$ to **2.1e-05** (relative 4.2e-05).

The v1.1 file prints at startup `Mode Moss-v1.1 | device=… | FULL ConvRot INT8 (MOSS-Image)`; with
ConvRot on: `  [ConvRot] FULL ON | Linear + Conv2d (preferred groupsize=…; adaptive power-of-4 divisor) | Hadamard self-contained in this file`;
with bias correction: a WARN that the Card 1 DualMonitor means come from the unrotated float DiT
and BC uses rotated W vs W_q (approximate for ConvRot); the bias line
`  [Bias Correction Card 1] ON | DualMonitor mu_x | bias += -(W_q - W) @ mu_x`; with DualMonitor on
but bias off, the same line with `OFF | calibration still runs (no bias delta applied)`.

### 7.5 The reverse protection step (L1077-1140)

After the conversion loop, with `use_keep_sensitive` true:

1. **Load the ranking**: `imp_payload = json.load(open(impact_path))`;
   `impacts = imp_payload.get("impacts") or {}`; a non-dict or empty map raises
   `RuntimeError: impact json has no impacts map: <path>`.
2. **Name normalization**: `_short_name(name)` strips a trailing `.weight` and then
   `model.diffusion_model.` / `diffusion_model.` — the impact keys are stored in the pack namespace
   (`_pack_key` adds `model.diffusion_model.`), and the converter's module keys are the file keys
   without `.weight` (the same prefix); both
   reduce to the same prefix-free short name. `impact_by_short = {_short_name(k): float(v) for k, v in impacts.items()}`.
3. **Pool and rank**: the pool is `converted_module_keys` (the layers the converter just turned to
   INT8 — a layer that was never a candidate is not in it and cannot be
   "reverted"); for each pool member with an impact entry it appends `(module_key, value)` to
   `ranked` and counts `no_impact` otherwise; `ranked.sort(key=lambda kv: kv[1], reverse=True)` —
   **descending**, highest impact first. `n_ks = min(keep_sensitive, len(ranked))`;
   `ks_pairs = ranked[:n_ks]`. The print:
   `[keep_sensitive] v1.1 trajectory-impact ranking: pool=… ranked=… (no impact=…) | top-{n_ks} highest-impact layers -> original dtype`
   and `  [keep_sensitive] Reverting top {len(ks_pairs)} highest-impact layers:`. If
   `n_ks < keep_sensitive`, a `WARN: only {n_ks} of {…} requested layers had an impact entry`.
4. **`_revert_to_original(rk, impact, label)`** — the exact mirror of the reverse builder for a
   one-pass run: `mk = rk[:-len(".weight")]`; `new_state_dict[rk] = state_dict[rk]` (the **original
   source tensor** that the converter read from the input checkpoint — the in-memory original, not a
   dequantized INT8 weight); delete `{mk}.weight_scale` and `{mk}.comfy_quant` from
   `new_state_dict`; delete `_meta_base_key(mk)` from `quant_meta_layers`; `bias_corr_pending.pop(mk, None)`;
   `converted_count -= 1`; print
   `    [keep_sensitive] {rk}  impact={impact:.6e}  dtype={state_dict[rk].dtype}`.
5. Each of `ks_pairs` calls `_revert_to_original(mk + ".weight", val, "keep_sensitive")` and
   increments `sensitivity_reverted`.

Order of operations is the invariant to remember: **quantize all candidates → revert the top K →
apply Card 1 deltas to the remaining INT8 layers → save.** The delta application is `if
bias_correction and bias_corr_pending:` over the pending dict after the pops, so a reverted layer
is skipped without any special case: its delta was still pending, has just been popped, and its
bias is saved as loaded from the input.

### 7.6 Output metadata and closing prints

The saved metadata is exactly

```json
{"_quantization_metadata": "{\"format_version\": \"1.0\", \"layers\": { ... }}"}
```

with `layers` holding `quant_meta_layers` (short module key → quant config) for the remaining INT8
layers only. `format_version` is "1.0" in v1.1 — the compatibility stamp of the pack layout, not a
pipeline version. The quant config entries are `int8_tensorwise` with `convrot: true` and
`convrot_groupsize` for rotated layers, or plain `int8_tensorwise` for the plain branch.

Closing prints (L1177-1202):

```
Saving to: <output>
Converted layers: <converted_count>, Kept (other): <skipped_count>
BF16 keep (non-diffusion): <bf16_keep>
keep_sensitive reverted to original dtype: <sensitivity_reverted>      # only when > 0
Per-channel INT8 (Card 3 plain packs): <per_channel_int8>
Bias correction (Card 1): <bias_correction>
  Bias-corrected INT8 layers: <bias_corr_applied>                      # when bias_correction
Reverse protect keep_sensitive: <keep_sensitive>
  Ranking: trajectory impact (moss/diag_impact.py impacts json, descending = highest impact first)   # when use_keep_sensitive
ConvRot FULL (Linear+Conv2d): <enable_convrot>
  ConvRot Linear: <n>, ConvRot Conv2d: <n>, plain INT8 (no eligible group size): <n>
```

`Converted layers` is `converted_count` **after** the decrements of the reversion: a one-pass run
with 185 candidates and `--keep_sensitive K` prints `Converted layers: 185 − K`. `Kept (other)`
(`skipped_count`) counts the tensors that are not candidates — on the reference geometry the 177
one-dimensional norms and the 16 biases. `BF16 keep (non-diffusion)` (`bf16_keep`) counts the keys
matched by `_is_non_diffusion_key` plus any `float32` `.weight` of 2 or 4 dimensions under the
prefix, which the converter keeps in `float32`. `ConvRot Linear` counts the layers stamped with a
group size; `plain INT8` counts the modules that fell to the plain branch.

### 7.7 Synthetic exercise of the one-pass form

On the same synthetic checkpoint as §6.5 (five candidates: three named `ffn_down` `[8, 8]` —
`(8 % 4 == 0)` so group size 4 applies — plus `shared_block_modulation` and `ffn_up_gate`), with an
impact map `{mod A: 0.5, mod B: 0.1, mod C: 0.9}` and `--keep_sensitive 2 --impact <json>`:

- `--keep_sensitive 0`: `Converted layers: 5`, `ConvRot Linear: 5`, `ConvRot Conv2d: 0`,
  `plain INT8 (no eligible group size): 0`.
- `--keep_sensitive 2` with the impact map: pool = 5, ranked = 3, `no impact = 2`; the top two
  (0.9 and 0.5) are reverted to BF16 — their saved `.weight` equals the input base tensor, no
  `.weight_scale` / `.comfy_quant` present, and their entries absent from the metadata; the
  remaining three layers are `int8_tensorwise` with `convrot: true` and their scales/stamps;
  `Converted layers: 3`; `keep_sensitive reverted to original dtype: 2`; the metadata `layers`
  count is 3.
- `--keep_sensitive 2` **without** `--impact`: raises
  `ValueError: v1.1 keep_sensitive requires --impact <impact json from moss/diag_impact.py> (trajectory-impact reverse ranking; DualMonitor composite ranking is v1.0 only)`.
- `--impact Z.json` with a non-existent file: `FileNotFoundError: impact json not found: Z.json`.

The synthetic run also confirms the output loads: every INT8 layer carries a `weight_scale` and a
`comfy_quant` stamp decodable to `int8_tensorwise` + `convrot` + `convrot_groupsize`, the reverted
layers carry neither, and `py_compile` plus the module import succeed. These are mechanics checks on
a toy geometry; the real checkpoint's numbers are in §10 (under their own labels).

---

## 8. Compatibility, pack layout and the runtime load path

### 8.1 Pack layout produced by v1.1

The v1.1 converter writes the **same safetensors layout** as v1.0. For an INT8 layer key `K` (for
example `model.diffusion_model.layers.0.proj.qkv`):

| Tensor key | dtype | Content |
|---|---|---|
| `K.weight` | `int8` | The quantized weight: the rotated ConvRot Linear weight `q` (per-out-channel symmetric codes) for ConvRot layers, or the tensorwise codes for the plain branch. |
| `K.weight_scale` | `float32` | The per-out-channel scale, shape `[O, 1]` for a 2-D Linear (or `[O, 1, 1, 1]` for a 4-D Conv2d); plain tensorwise scale is a scalar tensor. |
| `K.comfy_quant` | `uint8` | The serialized quant stamp: the UTF-8 bytes of the compact JSON config (`separators=(",", ":")`), stored as a 1-D uint8 tensor by `_encode_comfy_quant`. |
| `K.bias` (if the layer has one) | original dtype (`bfloat16` or `float16`) | Bias (carrying a Card 1 delta if `--bias_correction` was on). |
| `K.weight` for a **reverted** layer | original dtype (`bfloat16`/`float16`) | The untouched source tensor; **no** `K.weight_scale`, **no** `K.comfy_quant`, **no** metadata entry. |

The stamp JSON for a ConvRot layer is exactly

```
{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}
```

(67 bytes for `256`; 66 bytes for `64`), and for a plain non-ConvRot layer

```
{"format":"int8_tensorwise"}
```

The stamp byte length is not padded: on the reference artifact the 152 layers with `convrot_groupsize 256`
and the single layer with `64` contribute $152 \times 67 + 1 \times 66 = 10{,}250$ bytes of uint8 stamps,
which is exactly the `uint8` tensor bytes measured in the pack (§11). The file-level metadata is a
single string entry

```json
{"_quantization_metadata": "{\"format_version\": \"1.0\", \"layers\": {\"layers.0.proj.qkv\": {\"format\": \"int8_tensorwise\", \"convrot\": true, \"convrot_groupsize\": 256}, ...}}"}
```

`format_version` stays `"1.0"` in v1.1: it describes the on-disk layout, which is unchanged. The
`layers` map's keys are short module names (prefix and `.weight` removed, `_meta_base_key`); the
values are the same config dicts that were stamped into the tensors. The v1.1 pipeline does not add
any new tensor, field or format; v1.0 and v1.1 packs are indistinguishable by layout — the
difference is which layers the K selection moved back to original dtype.

### 8.2 What the runtime reads

Read from `comfy/ops.py` (`_load_quantized_module` and the linear forward) and `comfy_kitchen`
(`int8_linear`, `tensor/int8.py`) of the reference runtime, and from the patch the gate applies
before loading (`benchmark/int8/comfy_quant_int8.py`, `apply_comfy_quant_int8_patches`):

- **Detection**: the pack's base is detected as the MOSS-Image family by the pair
  `shared_block_modulation.weight` + `layers.0.proj.ffn_up_gate.weight`; the geometry is read by
  `detect_moss_dit_config` (§4.3) and must equal the checkpoint's own shapes. The converter's failure
  on a missing key is fatal; the impact tool runs the same signature test first (§5.2).
- **An INT8 layer is loaded as a quantized weight.** The loader pops the layer's `comfy_quant`
  tensor, decodes it with `json.loads(layer_conf.numpy().tobytes())` and takes its `format` as the
  layer's quant format. For `int8_tensorwise` it requires `weight_scale` (`Missing INT8 weight
  scale for layer …` otherwise) and, when the stamp carries `convrot: true`, records `convrot` and
  `convrot_groupsize` (default 256) on the weight's parameters. The `int8` `weight` and the
  `float32` `weight_scale` are then held as one quantized tensor.
- **The forward is `int8_linear` with the ConvRot flag.** The linear forward passes `convrot` and
  `convrot_groupsize` from those parameters to `comfy_kitchen`'s `int8_linear`. For a ConvRot layer
  that function rotates the activation group-wise ($x' = xH_g$, the expression
  `x_grouped @ H` of `_rotate_activation`), quantizes it **row-wise to INT8** (one `float32` scale
  per row; the eager reference sets it to $\max_k |x'_{\cdot,k}|/127$), runs an int8 × int8 GEMM
  against the stored codes and applies the row scales and the per-channel weight scale to the
  result. The weight side of the output is $x\,W_q^\top$ (§2.3); the row-wise quantization of the
  activation is the runtime's own additional error.
- **The gate patches the rotation path.** `benchmark/moss_int8_traj_compare.py` calls
  `apply_comfy_quant_int8_patches()` before loading a pack. The patch disables the fused CUDA
  ConvRot kernels and rebinds `_rotate_activation` in `comfy_kitchen` to a batched
  `torch.matmul(x_grouped, h)` that casts $H$ to the activation's dtype, in which its entries
  $\pm 2^{-k}$ are exact (§2.2). The rotation therefore runs as a plain matmul in the activation
  dtype, followed by the row-wise quantization. (The remaining parts of the patch concern Conv2d
  layers, stamp normalization and LoRA loading.)
- **Kernel-level requirements, read from the installed `comfy_kitchen` code**: the ConvRot path is
  valid only with a **per-channel** scale — the tensorwise layout's quantizer raises
  `convrot is only supported when per_channel is True` and its dequantizer branches on
  `weight_scale.numel() == 1 and not convrot`. This is the reason the ConvRot layers must be packed
  with `pack_channelwise` ([O, 1] scale; §2.5), and the reason `--per_channel_int8` exists for the
  plain branch only: the v1.1 ConvRot branch never emits a scalar scale. A pack that stamps
  `convrot: true` with a scalar scale is not loadable by that quantizer.
- **A reverted layer is loaded as an ordinary weight.** With no `comfy_quant` key, the loader
  stores the weight as a plain parameter in the model's compute dtype and the layer runs the
  ordinary float linear; no activation is rotated for it, which is what its unrotated source weight
  requires. This is why a reversion removes the scale and the stamp together with replacing the
  weight: a reverted weight with a leftover stamp would be loaded as quantized, and a stamp without
  its scale fails with `Missing INT8 weight scale`.

### 8.3 Verification matrix for a freshly built v1.1 pack

After a build, the following identities are the acceptance of the **artifact** (they do not replace
the trajectory gate, §9):

| Check | Expected |
|---|---|
| Candidate count (2-D `.weight` under the prefix) | 185 for the 42-layer MOSS geometry (§4.5). |
| `.weight` keys | 362 = 185 two-dimensional + 177 one-dimensional (structure unchanged). |
| INT8 layers | `185 − K` for `K ≤ 185` (`Converted layers: 185 − K` in the converter print; `reverted K` plus "remaining INT8 layers in metadata" `185 − K` in the reverse builder print). |
| `int8` `.weight` tensors = `weight_scale` tensors = `comfy_quant` stamps = `_quantization_metadata.layers` entries | All four numbers equal; no orphan scale or stamp exists. |
| Every stamp decodes to | `format: int8_tensorwise`, and for ConvRot layers `convrot: true` with `convrot_groupsize` equal to `convrot_group_size_for_features(in_features, 256)` — on the reference geometry this rule matched the stamp 153/153 with 0 mismatches (§2.4). |
| Plain branch count | 0 on this geometry (every candidate has a power-of-4 divisor), so no stamp lacks `convrot`. |
| Scale shape | `[O, 1]` float32 per 2-D ConvRot layer. |
| Reverted layer | `.weight` dtype equal to that tensor's dtype in the base checkpoint, and the tensor equal to the base tensor; no `.weight_scale`, no `.comfy_quant`; absent from `layers`. (The r100 pack holds its 100 reverted weights as 90 `bfloat16` and 10 `float16` tensors, §11.4.) |
| `format_version` | `"1.0"`. |

The byte-level arithmetic of these counts is in §11. Measured on the two packs whose headers were
read for this guide — the reference v1.0 pack (153 INT8 + 32 protected, 684 tensors) and the v1.1
pack `OneObsession_BASE_v2_hswq_1off_r100.safetensors` (85 INT8 + 100 reverted, 548 tensors) —
the scales and stamps are present on exactly the INT8 layers, the metadata keys are exactly the
INT8 layers, every scale has shape `[O, 1]`, and the divisor rule reproduces the stamped group size
on every INT8 layer (153 of 153 and 85 of 85). The all-INT8 pack (`K = 0`) carries 185 of each.

---

## 9. The trajectory gate

### 9.1 What is compared

`benchmark/moss_int8_traj_compare.py` runs, for each seed, a trajectory on the FP16 base and one on
the candidate pack through the **production sampler** (`comfy.sample.sample`) on the same fixed
latent and the same noise, recording the latent of every step, and compares the two per-step
sequences. It is the same mechanism as the impact tool (§5.4) — fixed `latent0`,
`prepare_noise(latent0, seed, None)`, the same callback, `euler` / `simple` — with the pack's
trajectory in place of the probe's. It also records the model's `denoised` prediction of each
step (reported as `x0_cos` in the optional json output); the verdicts below use only the latent.

The records are those of §2.6: with `--steps T` the callback fires $T$ times, and record $t$
($0 \le t \le T-1$) is the latent that enters step $t$. For a seed $s$, with $r_t^{\text{FP16}}$
and $r_t^{\text{pack}}$ the two records:

$$\cos_t = \frac{\langle r_t^{\text{FP16}}, r_t^{\text{pack}}\rangle}{\lVert r_t^{\text{FP16}}\rVert\,\lVert r_t^{\text{pack}}\rVert}, \qquad
\mathrm{final\text{-}cos} = \cos_{T-1}, \qquad
\mathrm{final\text{-}mse} = \frac{\lVert r_{T-1}^{\text{FP16}} - r_{T-1}^{\text{pack}}\rVert^2}{\lVert r_{T-1}^{\text{FP16}}\rVert^2}$$

$$\mathrm{max\_step\_drop} = \max_{1 \le t \le T-1}\big(\cos_{t-1} - \cos_t\big)$$

The script's "final" latent is `xs[-1]`, the last record: the input of the last step, which is also
the output of step $T-2$. The output of the last step itself — the tensor `sample` returns — is not
compared. The step printed with a bifurcation (`@step N`) is the index $t$ of the record at which
the largest step-to-step decrease ends, counted from 0: `@step 24` of a 25-step run is the decrease
from record 23 to record 24, the last update the records cover. Record 0 is the common starting
latent of the two runs (same seed and latent shape, hence the same noise), so $\cos_0 = 1$.

### 9.2 Verdicts and the gate line

The script's own definitions (docstring and constants):

| Label | Rule |
|---|---|
| **same-image** | final cosine $\ge 0.98$ (`SAME_IMG_COS = 0.98`) and no step crossed the drop threshold. |
| **bifurcated @step N** | one step's cosine drops by more than `0.05` (`BIFURC_DROP = 0.05`) at step N — the trajectory jumps to a different picture, not a gradual degradation. |
| **drifted (different image)** | anything else (final cosine below 0.98 with no single-step jump). |
| **PASS** | `mean final cosine >= 0.95` **and** `0/25 bifurcated` (with the default 25-seed list). The printed line is exactly `GATE: mean >= 0.95 AND 0/{n} bifurcated -> PASS` or `-> FAIL`. |

The script prints per-seed rows `final-cos=…  max_step_drop=…  -> verdict`, the summary table
(`seed final-cos final-mse max-drop verdict`), `final-cosine: min=… mean=… max=…`,
`same-image seeds : k/n`, `bifurcated seeds : k/n`, the `GATE:` line and `avg wall/seed: FP16 …s | INT8 …s (+…%)`.
The percentage of the wall line is the time the INT8 run saves relative to the FP16 run,
$(t_{\text{FP16}} - t_{\text{INT8}})/t_{\text{FP16}}$.

### 9.3 Default settings and the seed list

`--steps 25`, `--width 1024`, `--height 1024`, `--cfg 1.0`, `--sampler euler`, `--scheduler simple`,
`--prompt "masterpiece, best quality, 1girl, solo, standing, simple background"`, `--negative ""`,
and `--seeds` defaults to the canonical 25:

```
42,137,849,2024,7391,18429,53082,149206,382715,826401,1938502,4710928,
8391642,15820493,36192847,71058294,128491703,285039184,491730285,762019483,
938174026,1409285713,2683910547,3851729406,4195820371
```

A gate verdict is reported only together with the seed list it was measured on. The scores in
§10 were recorded on a 25-seed list that is not that canonical list (the MOSS benchmark's recorded
list: `42, 1337, 2024, 8888, 12345, 45678, 98765, 102030, 246810, 314159, 555555, 777777, 849201,
1048576, 2847193, 5928104, 7182818, 9999999, 14285714, 27182818, 48151623, 67391024, 83910294,
105829104, 204858291`); comparisons between runs are valid only within the same list and settings.

### 9.4 What the gate does and does not establish

- It establishes whether the pack's sampler trajectory stays on the base's trajectory under the
  gate's own fixed seeds and settings. It is a deterministic latent comparison — the same seed and
  noise always give the same numbers.
- It is **not** a picture-quality measurement. Identical noise pictures correlate at 0.99; a
  high cosine cannot certify that either image is sound. "Does the decode look like a picture" is
  judged by decoding the latent and looking at the image, never inferred from the numbers here.
- The gate uses the **final** cosine for its mean/PASS rule and the per-step drop only for the
  bifurcation verdict; the per-step average is the separate impact metric of §2.6.

---

## 10. Measured results

### 10.1 The recorded v1.1 arm and its baseline

The only measured v1.1 real-checkpoint point recorded in the repository is the arm
**`OneObsession_BASE_v2 1off r100`** (K = 100) against **native ConvRot INT8** (the all-INT8 pack
with no layer protected, K = 0) in `benchmark result/score_moss_int8.txt`, reported in
`benchmark result/benchmark_moss_int8.md` §2.8. The reported numbers (25-seed run on the recorded
list of §9.3; the score block prints no steps, resolution, cfg, sampler or scheduler, and the
script's defaults are §9.3):

| Arm | mean final-cos | min final-cos (seed) | max final-cos (seed) | mean final-mse | same-image | drifted | bifurcated | GATE line | avg wall/seed |
|---|---|---|---|---|---|---|---|---|---|
| **HSWQ v1.1 r100** (K=100) | **0.95108** | **0.74043** (9999999) | **0.99605** (204858291) | **0.097951** | 5/25 | 19/25 | 1/25 (9999999 @step 24) | `GATE: mean >= 0.95 AND 0/25 bifurcated -> FAIL` | FP16 15.67 s → INT8 11.68 s (+25.4%) |
| **native ConvRot INT8** (K=0) | **0.90663** | **0.62502** (204858291) | **0.99278** (67391024) | **0.186134** | 4/25 | 17/25 | 4/25 (@step 24: 5928104, 7182818, 9999999, 204858291) | `GATE: mean >= 0.95 AND 0/25 bifurcated -> FAIL` | FP16 15.68 s → INT8 6.82 s (+56.5%) |

Diff and per-seed tallies, computed from the same 25×2 rows:

- Δ(mean final-cos) = **+0.04446**; mean final-mse falls from 0.186134 to 0.097951 — a
  **47.4%** reduction.
- Per-seed winner (higher final-cos): HSWQ r100 **19**, native **6**, ties 0. (The six native-better
  seeds: 12345, 2847193, 27182818, 48151623, 67391024, 105829104.) The mean final-mse is lower
  for HSWQ on the same 19 seeds.
- **Both arms FAIL the gate.** The r100 arm's mean 0.95108 clears the 0.95 threshold by
  0.00108, but seed 9999999 drops 0.0619 at step 24 to a final cosine of 0.74043 (bifurcated); the
  gate rule requires 0/25 bifurcated, so the printed verdict is FAIL. The native arm fails on mean
  and on four bifurcated seeds. No claim of a passing v1.1 configuration is made here — the single
  recorded point is a FAIL.

**Size, read together with the trajectory numbers.** The r100 pack is the file
`OneObsession_BASE_v2_hswq_1off_r100.safetensors`, measured at **7,835,645,062 B** (§11.4). It
holds 85 INT8 layers and 100 layers in their original dtype — 90 `bfloat16` and 10 `float16` — so
the trajectory gains above were obtained by keeping 100 of the 185 candidate layers out of INT8.
An all-INT8 pack of the same 185 layers weighs 5,088,552,570 B (measured for the native pack of
the reference geometry, §11.3), so the r100 pack is 2,747,092,492 B (54.0%) larger.

### 10.2 Per-seed transitions relative to the all-INT8 arm

Seeds whose verdict changed between native (K=0) and r100 (K=100):

| Seed | native verdict (cos) | r100 verdict (cos) | Transition |
|---|---|---|---|
| 2024 | drifted (0.96973) | same-image (0.98592) | drift → same |
| 5928104 | bifurcated @step 24 (0.76654) | same-image (0.98183) | bifurcated → same |
| 204858291 | bifurcated @step 24 (0.62502) | same-image (0.99605) | bifurcated → same |
| 7182818 | bifurcated @step 24 (0.76448) | drifted (0.85934) | bifurcated → drifted |
| 9999999 | bifurcated @step 24 (0.68643) | bifurcated @step 24 (0.74043) | bifurcated in both arms |
| 67391024 | same-image (0.99278) | drifted (0.96806) | same → drift |
| 105829104 | same-image (0.98653) | drifted (0.97759) | same → drift |

All bifurcated rows listed here are at step 24; every seed not listed keeps in the r100 arm the verdict it had in the native arm.

### 10.3 Synthetic-checkpoint mechanics tests

The mechanics of the two v1.1 paths were exercised on a tiny synthetic checkpoint of MOSS-like key
names (five candidates: three `ffn_down` `[8, 8]` — group size 4 by the divisor rule — plus
`shared_block_modulation` and `ffn_up_gate`), explicitly **a synthetic test, not a model
measurement**:

- Impact map `{A: 0.5, B: 0.1, C: 0.9}`; `gen_reverse_int8.py 2 …` reverted the 0.9 and 0.5 layers
  (descending), kept 0.1 INT8, restored each reverted layer's `.weight` to the base tensor and
  `.bias` to the base bias, removed their scales/stamps and metadata entries (`3 -> 1`), and printed
  `reverted 2 layers to original dtype (... skipped 0, 0)` / `remaining INT8 layers in metadata: 1`.
  Skipping a non-INT8 or base-missing layer and the `0 layers reverted` refusal were exercised as
  documented in §6.2.
- The one-pass converter with `--keep_sensitive 2 --impact <json>` reverted the same two layers
  from its in-memory originals, printed `Converted layers: 3` and
  `keep_sensitive reverted to original dtype: 2`, left the metadata with three layers, and every
  remaining INT8 layer loaded with a decodable `convrot` stamp; with `--keep_sensitive 0` it
  converted all five (`ConvRot Linear: 5`, `ConvRot Conv2d: 0`, plain 0); without `--impact` and
  `--keep_sensitive 2` it raised the ValueError of §7.3; a missing impact file raised the
  FileNotFoundError of §7.3.
- The quantizer-agreement measurement of §2.5 (probe `quantize_int8_channelwise` vs converter
  `pack_channelwise`: identical codes and scales on four random shapes) is likewise a
  synthetic-tensor fact.

### 10.4 What is not recorded here

- **No K sweep for v1.1.** The benchmark contains a single v1.1 point (r100). Values of K other
  than 100 have not been measured on this checkpoint in the recorded results, so no "optimal K" is
  claimed and none should be inferred. The selection procedure for a new K is §12.
- **No pass of the gate for v1.1.** The r100 arm is a FAIL as printed in §10.1; any future passing
  configuration must carry its own `GATE: … PASS` line and seed list.
- **The impact values behind r100 are not recorded.** The ranking that selected the 100 reverted
  layers — its `impacts` map, its measurement settings and the json path — is not in the
  repository, and no impact json for this checkpoint was found on the machine where the pack was
  read. The only trace of the selection is the set of reverted layers in the pack (§11.4).
- **Wall times are recorded per arm in the score log** (the `avg wall/seed` line quoted in §10.1)
  and are not a controlled benchmark of a single variable. The r100 arm's pack time (11.68 s) is
  longer than the all-INT8 arm's (6.82 s), in line with 100 of its 185 candidate layers running on
  the float path instead of the integer kernel; the log records no other difference between the
  two runs.

---

## 11. Pack size arithmetic (measured)

### 11.1 The reference artifact, byte by byte

Measured on the 153-INT8 + 32-protected reference pack (`…_hswq_r128_1off_s32_convrot_int8.safetensors`,
5,657,523,266 bytes, 684 tensors). Header = 100,912 B, prefix = 8 B, payload = 5,657,422,346 B;
the columns sum to the file size with **0 B difference**:

| Component | Tensors | Bytes |
|---|---|---|
| INT8 weights (`q`, `int8`) | 153 | 4,512,546,816 |
| Scales (`float32`) | 153 | 5,341,696 |
| Stamps (`uint8`) | 153 | 10,250 |
| Protected layers' weights (`bfloat16`) | 32 | 1,138,753,536 |
| Norms (`bfloat16`, 1-D) | 177 | 569,344 |
| Biases (`bfloat16`) | 16 | 200,704 |
| **Payload total** | | **5,657,422,346** |
| Header | | 100,912 |
| Prefix | | 8 |
| **File** | 684 | **5,657,523,266** |

The same 185 weights in `bfloat16` would be 10,163,847,168 B; the pack's INT8 weight bytes are
44.40% of that (**55.60%** reduction). Keeping the 32 layers out of INT8 costs 568,981,408 B over
the all-INT8 configuration (§11.2) — **10.06%** of the pack.

### 11.2 The byte delta of one protected layer

For a layer with $O$ output channels and $K_{\text{in}}$ input features (a Linear), an INT8
ConvRot layer stores

$$1\cdot O K_{\text{in}} \text{ (codes)} + 4 O \text{ (scale, float32)} + s_{\text{stamp}} \text{ (stamp bytes)}$$

and the same layer kept in `bfloat16` stores $2 O K_{\text{in}}$ bytes (no scale, no stamp). Per
protected layer the file grows by

$$\Delta(K_{\text{in}}, O) = 2 O K_{\text{in}} - \big(O K_{\text{in}} + 4 O + s_{\text{stamp}}\big) = O K_{\text{in}} - 4 O - s_{\text{stamp}}$$

where $s_{\text{stamp}}$ is the exact byte length of that layer's stamp JSON (§8.1: 67 B for
group size 256, 66 B for 64 on the reference geometry). The scales' 4 bytes per output channel are
what the protection gives up together with the stamps.

The sums come from the shapes of §4.5. Over all 185 candidates, $\sum O = 1{,}433{,}728$ and
$\sum OK_{\text{in}} = 5{,}081{,}923{,}584$. Read from the reference pack's tensor headers, the
153 INT8 layers contribute $\sum O = 1{,}335{,}424$ and $\sum OK_{\text{in}} = 4{,}512{,}546{,}816$,
and the 32 protected layers $\sum O = 98{,}304$ and $\sum OK_{\text{in}} = 569{,}376{,}768$ — the
two pairs add up to the shape-table totals exactly. Per block module, the cost of protecting one
layer is:

| Module | $OK_{\text{in}}$ | $4O$ | Bytes added by protecting the layer |
|---|---|---|---|
| `layers.N.proj.qkv` | 28,311,552 | 36,864 | 28,274,621 |
| `layers.N.proj.o` | 9,437,184 | 12,288 | 9,424,829 |
| `layers.N.proj.ffn_up_gate` | 50,331,648 | 65,536 | 50,266,045 |
| `layers.N.proj.ffn_down` | 25,165,824 | 12,288 | 25,153,469 |

For a v1.1 pack the same arithmetic runs with **185 − K** INT8 layers and **K** protected ones;
the total is `header + payload`, and every term is a deterministic function of the layer shapes
and of the layers K selects.

### 11.3 The all-INT8 pack

Converting every one of the 185 candidates to ConvRot INT8 gives weights $5{,}081{,}923{,}584$ B
(int8), channelwise scales $4 \times 1{,}433{,}728 = 5{,}734{,}912$ B and stamps
$184 \times 67 + 1 \times 66 = 12{,}394$ B (the single 66-byte stamp is `video_embedder`, group
size 64). With the norms (569,344 B) and the biases (200,704 B) the payload is 5,088,440,938 B and
the pack carries $3 \times 185 + 177 + 16 = 748$ tensors. These are sums over the measured shapes
of §4.2 and §4.5. They agree with the measured all-INT8 file of the reference geometry,
5,088,552,570 B: the difference, 111,624 B, is the file header with its metadata string.

For v1.1 the all-INT8 pack is the `--keep_sensitive 0` output of the converter (the input of
`gen_reverse_int8.py`), and any K pack differs from it by the per-layer terms of §11.2.

### 11.4 The r100 pack, byte by byte

Measured from the header of `OneObsession_BASE_v2_hswq_1off_r100.safetensors` (the pack of §10.1;
the score log does not name its pack file, and this is the one file in the model directory whose
name carries this checkpoint and K):

| Component | Tensors | Bytes |
|---|---|---|
| INT8 weights (`q`, `int8`) | 85 | 2,331,770,880 |
| Scales (`float32`, `[O, 1]`) | 85 | 2,716,160 |
| Stamps (`uint8`) | 85 | 5,694 |
| Reverted weights (`bfloat16` 90, `float16` 10) | 100 | 5,500,305,408 |
| Norms (`float16`, 1-D) | 177 | 569,344 |
| Biases (`float16`) | 16 | 200,704 |
| **Payload total** | | **7,835,568,190** |
| Header | | 76,864 |
| Prefix | | 8 |
| **File** | 548 | **7,835,645,062** |

The columns sum to the file size with **0 B difference**. The 85 INT8 layers have
$\sum O = 679{,}040$ and $\sum OK_{\text{in}} = 2{,}331{,}770{,}880$; the 100 reverted layers have
$\sum O = 754{,}688$ and $\sum OK_{\text{in}} = 2{,}750{,}152{,}704$. The cost of the protection is
the §11.2 formula over the 100 layers,
$2{,}750{,}152{,}704 - 4 \times 754{,}688 - 6{,}700 = 2{,}747{,}127{,}252$ B, which is the r100
payload minus the all-INT8 payload of §11.3.

Where the 100 reverted layers sit, by module family:

| Family | Reverted | INT8 | Total |
|---|---|---|---|
| `layers.N.proj.ffn_down` | 27 | 15 | 42 |
| `layers.N.proj.qkv` | 23 | 19 | 42 |
| `layers.N.proj.o` | 20 | 22 | 42 |
| `layers.N.proj.ffn_up_gate` | 20 | 22 | 42 |
| `text_embedder.blocks.*` | 7 | 3 | 10 |
| `shared_block_modulation`, `video_head_modulation`, `time_embedding.0` | 3 | 0 | 3 |
| `text_embedder.proj`, `time_embedding.2`, `video_embedder`, `final_linear_video` | 0 | 4 | 4 |
| **Total** | **100** | **85** | **185** |

The reverted set is where the measured ranking placed its 100 highest-impact layers; the impact
values themselves are not recorded (§10.4).

### 11.5 Size identically from metadata

An independent check that uses only the saved file: sum the byte sizes of all tensors (the
`safetensors` data offsets), add the header size parsed from the 8-byte little-endian header length
prefix, and compare with the file size. The reference pack and the r100 pack both give **0 B
difference** (§11.1, §11.4). The tensor count is the all-INT8 count of §11.3 minus two per
reverted layer — the reverse builder replaces one tensor and deletes one scale and one stamp per
reverted layer — so the r100 pack has $748 - 2 \times 100 = 548$ tensors (measured: 548).

---

## 12. Choosing K

### 12.1 What K means

K is the number of highest-impact layers taken out of INT8 by the reverse step: the saved pack has
`185 − K` INT8 layers (for `K ≤ 185`) and its size grows monotonically with K by the §11.2 terms.
In v1.1 converter terms, `--keep_sensitive K` with `--impact <json>`; in the two-stage flow the
positional `k` of `gen_reverse_int8.py`. K is a property of the checkpoint and its measured
ranking — not a constant of the method, not a number to copy from a table.

### 12.2 The measured state and the boundary of what can be said

- The only measured v1.1 point recorded here is K = 100 on `OneObsession_BASE_v2 1off`, and it
  **fails** the gate (§10.1: mean 0.95108, one bifurcated seed). No other K has a recorded v1.1
  gate result, so no K is recommended by this document.
- For the all-INT8 arm (K = 0) the recorded gate is also FAIL (§10.1: mean 0.90663, 4/25
  bifurcated). The reverse protection at K = 100 improves both summary numbers relative to the
  all-INT8 arm but does not meet the bifurcation rule at seed 9999999.
- A new K is chosen by measurement, bottom-up. Pack size grows with K (§11.2), so the smallest
  passing K gives the smallest passing pack. The procedure is: from the same `impact.json` and the
  same all-INT8 pack, build the K packs from small K to large, run the gate on each, and take the
  smallest K whose gate line reads PASS (mean final cosine ≥ 0.95 and 0/n bifurcated); record the
  whole scanned curve (K, size, mean, min, MSE, bifurcated, gate line) rather than a single chosen
  point. A larger K is adopted only when its gain over the smallest passing pack is a meaningful
  fraction of the gate's margin, $\text{gain}/(\text{mean} - 0.95)$.
- The scan is cheap in the ranking dimension: the impact json is computed once (§5), the all-INT8
  pack once (§7), and each K is a `gen_reverse_int8.py` run over the same files. It is expensive in
  gate time (25 seeds × 25 steps per arm), which is the actual cost of the curve.
- Every checkpoint needs its own impact json and its own scan. Reusing a ranking measured on a
  different checkpoint — even one with the same architecture — is not a measurement of this
  checkpoint's sensitivity (§13).

### 12.3 The K arithmetic in the converter and the builder

- **Converter one-pass**: `n_ks = min(keep_sensitive, len(ranked))`, where `ranked` is the
  converted-layer pool intersected with `impacts`. `keep_sensitive` larger than the pool reverts
  the whole pool and prints `WARN: only {n_ks} of {keep_sensitive} requested layers had an impact
  entry`. `--keep_sensitive 0` never reads the ranking (an `--impact` given with 0 prints
  `nothing is protected` and the pack is all-INT8).
- **Reverse builder**: `ranked[:k]` iterates the first k entries of the descending ranking over the
  **json's** `impacts` (not the converter's pool); entries whose source `weight` is not `int8` or
  whose base weight cannot be found are skipped and counted, so `reverted N` can be less than `k`
  when the json names non-candidates. `k = 0` hits the refusal exit
  (`Error: 0 layers reverted; refusing to save an unchanged pack`); `k` above the number of
  ranked entries reverts all of them.
- **`K ≤ 185`** is the meaningful range on this geometry: beyond 185 the pool is exhausted (the
  converter clamps with the WARN, the builder skips non-INT8 entries).

---

## 13. Forbidden mistakes and operational contracts

1. **Never reuse an impact json across checkpoints.** The ranking is a measurement on the base
   recorded in the json's `base` field, at the settings recorded beside it (§5.6). A json measured
   on another checkpoint is not this checkpoint's ranking.
2. **Never rank ascending.** Both the converter (`ranked.sort(..., reverse=True)`) and
   `gen_reverse_int8.py` (`sorted(..., reverse=True)`) take the **highest**-impact layers first.
   The rank-per-seed statistic in the json is ascending (1 = safest); it is not the selection
   order.
3. **Never run `--keep_sensitive K > 0` without `--impact`.** The converter raises rather than
   falling back to any other ranking (§7.3); a workaround that re-enables the v1.0 composite or
   invents a ranking is a different method and is not v1.1.
4. **Never feed `gen_reverse_int8.py` a base other than the checkpoint the pack was built from.**
   `--fp16` must be the original bf16/fp16 base; the reverted tensors are copied from this file
   verbatim. The script has no shape or hash cross-check against the source pack — the caller
   enforces the identity.
5. **Never pass a partial-coverage impact json as a full ranking.** If `--artifact` or `--limit`
   narrowed the impact run, the missing layers have no entry and the converter counts them in
   `no_impact` (never as zero impact); the ranking is only valid for the surface measured.
6. **Never leave an orphan scale, stamp or metadata entry.** After a revert, the reverted layer
   has no `.weight_scale`, no `.comfy_quant` and no `_quantization_metadata.layers` entry (all three
   key spellings are popped), and the counts `INT8 weights = scales = stamps = metadata entries`
   hold on the saved file (§8.3).
7. **Never carry a reverted layer's Card 1 delta.** The pending bias delta is popped for a
   reverted layer in the one-pass converter and the base bias replaces the source bias in the
   reverse builder; a reverted layer is the original layer.
8. **Never emit a ConvRot stamp with a scalar scale.** The ConvRot quantizer requires a
   per-channel scale (`convrot is only supported when per_channel is True`); `pack_channelwise`
   `[O, 1]` is the ConvRot scale form, and `--per_channel_int8` belongs to the plain branch.
9. **Never use a stamp group size that differs from the divisor rule.** `convrot_groupsize` is
   `convrot_group_size_for_features(in_features, preferred)`, the rule of §2.4 (with the default
   256: the largest power of 4 not greater than 256 that divides `in_features`), computed from
   `in_features`, never from output features and never hand-set.
10. **Never quantize the protected layers again.** A protected/reverted layer is the source tensor
    (restored from the input `state_dict` in the one-pass form, read from the base in the builder),
    not a dequantized INT8 reconstruction and not a re-quantized approximate.
11. **Never report a gate verdict without the `GATE:` line and the seed list.** The verdict is the
    script's printed line on a named list; a "mean ≥ 0.95" quoted without the bifurcation count is
    not the gate.
12. **Never present the trajectory cosine as picture quality.** A high cosine can occur between two
    noise pictures; the decode must be looked at. The impact score is a relative MSE on latents and
    is not an image metric either.
13. **Never change the sampling settings silently.** `steps`, `seeds`, `width`, `height`, `cfg`,
    `sampler`, `scheduler` are recorded in the impact json; the tool's defaults for steps,
    resolution, cfg, sampler and scheduler are the gate's (§9.3), and its seeds are its own. A
    curve measured at other settings is not comparable to a gate measured at these.
14. **Never edit any file under `ComfyUI-master/` and never load a modified reference runtime.**
    The gate, the impact tool and the converter read the reference runtime; the pack's
    evidence is produced against it.
15. **Never build or test from a second process at once.** Each trajectory run owns the GPU and
    model memory; one job at a time, finish and release before the next.
16. **Never write v1.1 numbers under a v1.0 label (or the converse).** The benchmark's arm label
    table distinguishes `s+N` (v1.0 keep_sensitive N) and `rN` (v1.1 reverse K = N); a v1.1 result
    is reported as an r-arm with its K.
17. **Never alter the on-disk format for v1.1.** `format_version` is `"1.0"`, the metadata shape
    and stamp JSON are the §8.1 layouts; v1.1 differs only in which layers are reverted.
18. **Never state an unmeasured number as measured.** In this document the measured real-model
    trajectory numbers of v1.1 are §10.1–10.2, the measured pack is §11.4 (and the reference pack
    of §4.2, §11.1), §10.3 is synthetic mechanics, and §11.3 is a sum over measured shapes checked
    against one measured file. Keep those labels with the numbers.
19. **Never tune K by re-running the impact per K.** The impact is K-independent (one ranking, one
    json per checkpoint); K only selects a prefix of the descending order. Re-measuring the ranking
    per K would waste GPU time and produce K-dependent orderings that are not comparable.
20. **Never drop a layer from the candidate surface silently.** The converter restricts the
    reversion pool to layers it actually converted (`converted_module_keys`, printing `pool=…`);
    a layer the converter did not convert is not "reverted" and must not be counted in K's effect.
21. **Never call the last record the sampler's output.** `xs[-1]` is the latent that enters the
    last step, not the tensor `sample` returns (§2.6); the gate's "final" cosine and MSE are taken
    on that record, and the `@step N` of a bifurcation is a record index counted from 0 (§9.1).

---

## 14. Key formulas and function map

### 14.1 Formula-to-code table

| Formula | Expression | Code |
|---|---|---|
| Hadamard | $H_{4^k}=h_4^{\otimes k}$, $H \leftarrow H/\sqrt{n}$ | `build_hadamard` — `diag_impact.py:293`; `hswq_convrot_int8_moss_v1.1.py:194` |
| Group size | first of $\text{preferred}, \text{preferred}/4, \dots \ge 4$ that is a power of 4 and divides $n$ (§2.4) | `convrot_group_size_for_features` — `diag_impact.py:281`; `v1.1.py:227` |
| Rotation | $W_{\text{rot}} = W H_g^\top$ group-wise | `rotate_weight` — `diag_impact.py:315`; `v1.1.py:241` (Conv2d `:257`) |
| Un-rotation | $unrotate(dq_{\text{rot}}) = dq_{\text{rot}}\,H_g$ | `_unrotate` — `diag_impact.py:359` |
| Channelwise quant | $s_o = \max(\max_k\lvert W_{o,k}\rvert,10^{-6})/127$, $q_o = \operatorname{clamp}(\operatorname{round}(W_o/s_o),\pm127)$ | `quantize_int8_channelwise` — `diag_impact.py:325`; `pack_channelwise` — `v1.1.py:322` |
| Tensorwise quant | $s=\max(\max\lvert W\rvert,10^{-6})/127$, $q=\operatorname{clamp}(\operatorname{round}(W/s),\pm127)$ | `pack_tensorwise` — `v1.1.py:313` |
| Probe weight | $W_q = (\operatorname{dequant}(\operatorname{INT8}(W H_g^\top)))\,H_g$, rounded to $W$'s storage dtype before injection | `convrot_int8_quant_error` — `diag_impact.py:335`, called `:659`, rounded `:663` |
| Relative MSE | $\mathrm{relMSE}(a,b)=\sum(a-b)^2/\sum b^2$ over `(batch, -1)` | `rel_mse` — `diag_impact.py:459` |
| Per-layer impact | mean over $T$ records and $\lvert S\rvert$ seeds of $\mathrm{relMSE}(r_t^{(l)}, r_t^{\text{ref}})$ (§2.6) | loop `diag_impact.py:669–677`; mean `:711–714` |
| Aggregate stats | population std, max, p95 index $\operatorname{round}(0.95(n-1))$ | `diag_impact.py:705–722` |
| Rank per seed | ascending position (1 = safest) for complete layers | `diag_impact.py:724–728` |
| Spearman | Pearson of average ranks | `_rank_average` `:680`, `_spearman` `:694`, pairs `:730–746` |
| Reverse selection | descending impact, first K | `gen_reverse_int8.py:85–89`, `:113`; `v1.1.py:1124–1126` |
| Revert (builder) | `sd[wk] = base.get_tensor(wk_base)`, del scale/stamp, pop metadata, restore bias | `gen_reverse_int8.py:131–145` |
| Revert (one-pass) | `new_state_dict[rk] = state_dict[rk]`, del scale/stamp, pop metadata, drop pending delta | `v1.1.py:1079–1097` |
| Bias delta store | `bias_corr_pending[module_key] = (-delta).float().cpu()` (after rotating $\mu_x$) | `v1.1.py:1051–1075` |
| Card 1 bias delta | $\Delta b = -(W_q - W)\mu_x = -(dq_{\text{rot}} - W_{\text{rot}})\,H_g\mu_x$ | `compute_int8_bias_delta` — `v1.1.py:174`; rotated mean `:1063–1069` |
| Stamp | `_encode_comfy_quant`: uint8 of compact JSON | `v1.1.py:276–280` |
| Metadata | `{"format_version": "1.0", "layers": quant_meta_layers}` | `v1.1.py:1171–1175` |
| Gate | mean final cos ≥ 0.95 and 0/n bifurcated | `benchmark/moss_int8_traj_compare.py:502–546` |

### 14.2 Function map — `moss/diag_impact.py` (774 lines)

| Line | Symbol | Role |
|---|---|---|
| 68 | `_resolve_impact_out` | Default output path rule (`<repo>/impact/impact_<stem>.json` / bare name / path). |
| 82, 88 | `_clear_argv_for_comfy`, `_restore_argv` | Hide this script's argv from Comfy's arg parser. |
| 92, 140 | `_install_torchaudio_stub`, `_install_comfy_aimdo_stub` | Optional-dependency stubs for importing Comfy. |
| 229, 270 | `setup_comfy`, `import_comfy` | Put the Comfy root on `sys.path`, import Comfy modules. |
| 281 | `convrot_group_size_for_features` | Divisor rule (§2.4). |
| 293 | `build_hadamard` | Order-4 Kronecker matrix, normalized, cached nowhere (recomputed per call). |
| 315 | `rotate_weight` | $W H^\top$ per group, `float32` matrix on `w.device`. |
| 325 | `quantize_int8_channelwise` | Per-out-channel INT8 quantizer of the probe. |
| 335 | `convrot_int8_quant_error` | $W_q = dq_{\text{rot}} H_g$ (None if no group / not 2-D). |
| 359 | `_unrotate` | $dq_{\text{rot}} H_g$ per group. |
| 372 | `load_moss_clip_and_encode` | Qwen3.5-9B CLIP on CPU, encode, CPU offload, unload. |
| 417 | `make_latent` | `[1, 128, H/16, W/16]` zeros → `fix_empty_latent_channels`. |
| 429 | `run_trajectory` | `prepare_noise` + `comfy.sample.sample` + per-step CPU callback capture. |
| 450 | `_pack_key` | Namespace the module name as `model.diffusion_model.<name>`. |
| 459 | `rel_mse` | $\sum(a-b)^2/\sum b^2$. |
| 469 | `verify_moss_signature` | Fatal signature test on the two keys. |
| 497 | `parse_args` | CLI (§5.1). |
| 525 | `main` | Load → targets → seed loop → aggregate → json. |
| 638 | seeds split | `--seed` comma list; empty → `no seeds given`. |
| 643–678 | per-seed loop | pristine run; clone → probe → restore (`finally`); finite check. |
| 680–746 | rank / Spearman / p95 | Statistics of §5.6. |
| 751–767 | payload | `json.dump(..., indent=1)` with the fields of §5.6. |

### 14.3 Function map — `moss/gen_reverse_int8.py` (175 lines)

| Line | Symbol | Role |
|---|---|---|
| 42 | `_PREFIXES` | `("model.diffusion_model.", "diffusion_model.")`. |
| 45, 52 | `_strip_model_prefix`, `_strip_weight_suffix` | Key normalization. |
| 56 | `parse_args` | `k out_name src impact --out-dir --fp16` (§6.1). |
| 75 | `main` | Ranking load → source load → per-layer revert → metadata rebuild → save. |
| 80–89 | ranking | `impacts` required; descending sort. |
| 95–106 | source | `safe_open`; full `sd` dict; metadata json; prefix detection. |
| 111–151 | loop | Weight lookup, base lookup, swap, scale/stamp delete, bias restore, metadata pop, print. |
| 153–159 | counters | `reverted … (skipped …)`; `remaining INT8 layers in metadata`; refusal at 0. |
| 161–170 | save | Metadata rebuild, `save_file`, decimal-GB print. |

### 14.4 Function map — `moss/hswq_convrot_int8_moss_v1.1.py` (1,343 lines)

| Line | Symbol | Role |
|---|---|---|
| 71–73 | constants | `_DEFAULT_GROUPSIZE = 256`, `_MODEL_TYPE = "Moss-v1.1"`, Hadamard cache. |
| 78–93 | `_NON_DIFFUSION_MARKERS` | Non-diffusion key markers (text encoders, VAE, etc.). |
| 99 | `class DualMonitor` | Activation-moment collector (Card 1 only). |
| 168, 174 | `hook_fn`, `compute_int8_bias_delta` | Moment hook; bias delta formula. |
| 194 | `build_hadamard` | Order-4 Kronecker matrix, normalized, process-local cache. |
| 227 | `convrot_group_size_for_features` | Divisor rule. |
| 241, 257 | `rotate_weight`, `rotate_weight_conv2d` | Offline rotation $W H^\top$ (Linear / Conv2d along in-channels). |
| 276 | `_encode_comfy_quant` | Compact JSON → uint8 tensor stamp. |
| 283, 287, 305 | `_is_non_diffusion_key`, `_find_moss_key_prefix`, `_meta_base_key` | Key helpers. |
| 313, 322 | `pack_tensorwise`, `pack_channelwise` | INT8 quantizers (plain scalar / per-channel `[O,1]`). |
| 344 | `_ensure_comfyui_on_sys_path` | Comfy path bootstrap. |
| 489 | `detect_moss_dit_config` | Geometry derivation from `shared_block_modulation` and `ffn_up_gate` (§4.3). |
| 516 | `_encode_moss_calib_contexts` | Calibration prompts → CLIP contexts. |
| 613 | `load_moss_from_safetensors` | Load DiT for calibration (CUDA required; refuses CPU). |
| 687 | `run_card1_calib` | DualMonitor forward-hook calibration (Card 1 only). |
| 841 | `convert_to_int8` | The conversion, guard matrix, reversion, bias application, save. |
| 886–915 | guards | §7.3 guard matrix. |
| 1009–1049 | quant branches + write | Plain / ConvRot branches; `weight_dq`, scale, stamp, metadata, pool append. |
| 1051–1075 | bias pending | Rotated-mean delta stored per module (`.float().cpu()`). |
| 1079–1097 | `_revert_to_original` | In-memory source tensor restore; scale/stamp/metadata/pending removal. |
| 1099–1140 | `keep_sensitive` block | Rank from json descending; revert top `n_ks`; WARN if short. |
| 1142–1169 | bias apply | Apply pending deltas to remaining INT8 layers; prints applied/no_bias/no_act/bad_shape. |
| 1171–1175 | metadata | `{"format_version": "1.0", "layers": ...}`. |
| 1177–1202 | prints + save | Closing prints (§7.6); `save_file`. |
| 1205 | `main` | CLI (§7.2); `set_defaults(enable_convrot=True)`. |

---

## 15. Reproduction checklist

A complete v1.1 build and evaluation from a checkpoint, in order. Paths are placeholders; the
outputs belong next to the source checkpoint, and each step's printed counts are the acceptance of
that step.

1. **Confirm the base.** `moss/diag_impact.py`'s signature test must pass on the FP16/bf16 base:
   `shared_block_modulation.weight` and `layers.0.proj.ffn_up_gate.weight` are present under one of
   the three prefixes. The converter's `detect_moss_dit_config` must produce
   `dim 3072, ffn_dim 8192, num_heads 24, num_layers 42, text_dim 4096, latent_channels 128,
   fused_qkv True` for the 42-layer geometry; any other value means the file is not what the
   candidate table of §4.5 describes.
2. **Measure the ranking (once per checkpoint).**
   `python moss/diag_impact.py <base_fp16> --clip_path <qwen3.5-9b> --seed 42 --steps 25 --width 1024 --height 1024 --cfg 1.0 --sampler euler --scheduler simple`
   (the defaults are those values; a comma list for `--seed` averages the seeds). Check the prints:
   `[target] modules eligible for ConvRot INT8: 185`, `[target] measuring: 185`,
   `[target] artifact mode:` absent (full surface), and after the run `saved <repo>/impact/impact_<stem>.json`.
   Verify the json's `base`, `steps`, `seeds`, `width`, `height`, `cfg`, `sampler`, `scheduler` are
   the intended measurement settings, and that `impacts` has 185 entries.
3. **Build the all-INT8 pack with the v1.1 converter.**
   `python moss/hswq_convrot_int8_moss_v1.1.py --model <base_fp16> --output <name>_convrot_int8_all.safetensors`
   (`--keep_sensitive` defaults to 0; an `--impact` given with 0 prints `nothing is protected`).
   Check the closing prints: `Converted layers: 185, Kept (other): …`,
   `ConvRot Linear: 185, ConvRot Conv2d: 0, plain INT8 (no eligible group size): 0` for the
   reference geometry, `Reverse protect keep_sensitive: 0`. This file is the input of step 4.
4. **Build the K pack — one of two routes.**
   - *Two-stage*: `python moss/gen_reverse_int8.py <K> <name>_hswq_convrot_int8_s<K>.safetensors <all_int8_pack> impact/impact_<stem>.json --out-dir <dir> --fp16 <base_fp16>`.
     Check `ranked layers available: 185`, `reverted <K> layers to original dtype (skipped: not-int8-in-source=0, base-missing=0)`
     (for `K ≤ 185` on a full-coverage json), `remaining INT8 layers in metadata: 185 − K`, and the
     saved size print.
   - *One-pass*: `python moss/hswq_convrot_int8_moss_v1.1.py --model <base_fp16> --output <name>_hswq_convrot_int8_s<K>.safetensors --keep_sensitive <K> --impact impact/impact_<stem>.json`.
     Check `pool=185 ranked=185 (no impact=0)`, `Reverting top K highest-impact layers:`,
     `keep_sensitive reverted to original dtype: K`, `Converted layers: 185 − K`,
     `Reverse protect keep_sensitive: K`, and the `Ranking: trajectory impact … descending` line.
5. **Verify the artifact identities (§8.3) on the saved file.** Count tensors: `int8` `.weight`s,
   `weight_scale`s, `comfy_quant`s and `_quantization_metadata.layers` keys must all equal
   `185 − K`; decode each stamp and check `convrot: true` with the divisor-rule `convrot_groupsize`;
   check every reverted layer is in its base checkpoint's dtype with no scale/stamp and absent from
   `layers`; check the byte sum (§11.5) equals the file size; check no orphan key exists for a
   reverted layer.
6. **Run the gate.**
   `python benchmark/moss_int8_traj_compare.py --fp16 "<base_fp16>" --int8 "<pack>" --clip_path "<qwen3.5-9b pack>" --comfy_path "<ComfyUI root>" --steps 25 --width 1024 --height 1024 --cfg 1.0 --sampler euler --scheduler simple --seeds "<seed list>"`
   (steps, resolution, cfg, sampler and scheduler are the script's defaults); read the printed
   `GATE: mean >= 0.95 AND 0/25 bifurcated -> …` line, the `final-cosine: min=… mean=… max=…` line,
   `same-image seeds`, `bifurcated seeds` and `avg wall/seed`.
7. **Record the arm.** In the benchmark report add one arm with its label (`r<K>` for the v1.1
   reverse at K), its per-seed rows and summary (mean/min/max, mean final-mse, same-image,
   drifted, bifurcated with seeds and steps, GATE line, wall), its K and its measured file size.
   Do not mix r-arm rows with s-arm rows; the label table of the benchmark report defines both.
8. **Look at the pictures.** Decode the sampler's output latents with the VAE and inspect the
   resulting images directly; a cosine value — high or low — is not a statement about the picture.
   (The decoded latent is the tensor `sample` returns, one Euler update later than the last record
   the cosine is taken on, §2.6.) If a
   quality judgement is recorded, it is recorded from the decoded images and kept separate from the
   trajectory numbers.
9. **The scan for another K** repeats steps 4–7 from the same step-2 json and step-3 pack, from
   small K to large, recording each arm's gate line and size, until the curve is complete across
   the range being considered (§12.2). Change nothing in the impact json or the all-INT8 pack
   between arms.

---

*End of guide. The v1.0 companion document is [HSWQ ConvRot INT8 (MOSS-Image, v1.0) — Technical Guide](MOSS_ConvRot_INT8_HSWQ_Technical_Guide.md); the operating procedure is [How to quantize MOSS-Image](How%20to%20quantize%20MOSS-Image.md); the measured tables are in [MOSS-Image ConvRot INT8 Benchmark Test Results](../benchmark%20result/benchmark_moss_int8.md).*
