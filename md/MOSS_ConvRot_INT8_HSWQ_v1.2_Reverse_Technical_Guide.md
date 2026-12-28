# HSWQ ConvRot INT8 (MOSS-Image, v1.2 W8A8 Reverse) — Technical Guide

**Document version:** 1.0
**Date:** 2026-12-28
**Scope:** the MOSS-Image HSWQ ConvRot INT8 v1.2 W8A8 trajectory-impact reverse pipeline, as implemented by:

| Stage | Script / Module | Output |
|---|---|---|
| Per-layer W8A8 trajectory impact ranking | `moss/diag_impact_v2.py` | `impact/impact_<stem>.json` |
| Complete ConvRot INT8 pack | `moss/hswq_convrot_int8_moss_v1.2.py` (`--keep_sensitive 0`, the default) | `<model>_convrot_int8_all.safetensors` |
| Reverse hybrid builder | `moss/gen_reverse_int8.py` (unchanged; reads the same `impacts` map) | `<model>_hswq_convrot_int8_s<K>.safetensors` |
| One-pass protection | `moss/hswq_convrot_int8_moss_v1.2.py --impact <impact.json> --keep_sensitive K` | the same HSWQ ConvRot INT8 layout |
| Acceptance gate | `benchmark/moss_int8_traj_compare.py` | per-seed cosines, verdicts, `GATE: … PASS/FAIL` |
| ComfyUI nodes | `comfyui_nodes/hswq_sdxl_diag_impact.py` (`model_type = MOSS-Image`), `comfyui_nodes/hswq_sd15_quantize.py` (`model_type = MOSS-Image`) | node-driven runs of the two scripts above |
| Runtime | ComfyUI core mixed-precision ops → `comfy_kitchen` `int8_linear` | `int8_tensorwise` + `convrot` |

This document is **MOSS-Image-specific**. The v1.1 weight-only reverse pipeline is
[HSWQ ConvRot INT8 (MOSS-Image, v1.1 Reverse) — Technical Guide](MOSS_ConvRot_INT8_HSWQ_v1.1_Reverse_Technical_Guide.md);
the v1.0 DualMonitor x HistMSE pipeline is
[HSWQ ConvRot INT8 (MOSS-Image, v1.0) — Technical Guide](MOSS_ConvRot_INT8_HSWQ_Technical_Guide.md).
The operating procedure is
[How to quantize MOSS-Image](How%20to%20quantize%20MOSS-Image.md).
Measured results are in [MOSS-Image ConvRot INT8 Benchmark Test Results](../benchmark%20result/benchmark_moss_int8.md).

v1.2 differs from v1.1 in one place only — the **probe** that defines the per-layer impact. v1.1
replaced one layer's weight by its ConvRot INT8 reconstruction and left the activation in
`bfloat16`; v1.2 replaces one layer's **forward** by the runtime's own W8A8 operator
(`comfy_kitchen.int8_linear` with `convrot=True`), so the measurement contains the weight error,
the activation-quantization error and their cross term. The ranking is still the descending
impact, the reversion is still exact-tensor restore, the pack format is unchanged. Every section
that is shared with v1.1 is stated here in full; where a fact is a measurement recorded in the
v1.1 guide, the measurement is cited with its source.

---

## 1. What this pipeline is (one paragraph)

This pipeline builds an **HSWQ ConvRot INT8** MOSS-Image pack by the **reverse** method: it starts
from the complete all-INT8 ConvRot pack, ranks every ConvRot-eligible layer by the trajectory
divergence that **this layer's own W8A8 quantization** causes, and returns the **K highest-impact
(most sensitive) layers** from ConvRot INT8 to their original `bf16`/`fp16` dtype — the exact
source tensors of the base checkpoint, with their quantized scale, stamp and metadata entry
removed. The ranking is measured, not assumed: `moss/diag_impact_v2.py` replaces one layer at a
time by the **actual deployed layer** — activation rotated per group, quantized row-wise to INT8,
multiplied against the rotated INT8 weight in int8 arithmetic — and runs the production sampler
(`comfy.sample.sample`) on the otherwise unmodified base at the gate's steps, resolution, cfg,
sampler and scheduler; the score is the mean relative MSE of every recorded per-step latent. A
layer whose quantization error propagates through the network and the sampling trajectory receives
a high impact; ascending impact is the safest order to quantize, descending impact is the order
the reverse protection reverts in. The same protection is available as a one-pass converter form
(`moss/hswq_convrot_int8_moss_v1.2.py --impact <impact.json> --keep_sensitive K`), and
`--keep_sensitive 0` writes the complete all-INT8 pack the reverse builder reads. The output has
the same ConvRot INT8 layout as v1.0 and v1.1 — protected layers in their original dtype, the
rest `int8_tensorwise` with the ConvRot stamp.

### 1.1 What changed from v1.1 (delta table)

| Element | v1.1 | v1.2 |
|---|---|---|
| Diag script | `moss/diag_impact.py` (773 lines) | `moss/diag_impact_v2.py` (876 lines) |
| Per-layer perturbation | one layer's `weight.data` replaced by its ConvRot INT8 reconstruction $W_q$ (weight error $\varepsilon$ only; activation stays `bfloat16`) | one layer's **output** replaced by the W8A8 operator `int8_linear(x, q_int8, scale, bias, code, convrot=True, gs)` — weight error + activation quantization error + their cross term |
| Error terms in the measured drift | $z\varepsilon^\top$ (and the storage-dtype rounding of $W_q$) | $z\varepsilon^\top + \delta R^\top + \delta\varepsilon^\top$ (exact) |
| Probe mode switch | — | `--perturbation w8a8` (default), or `weight_only` (v1.1 replica) |
| New CLI options | — | `--act_dtype {bf16,fp16,float}` (default `bf16`), `--perturbation {w8a8,weight_only}` (default `w8a8`) |
| New json fields | — | `perturbation`, `act_dtype`, `layer_forward_calls` |
| Converter | `moss/hswq_convrot_int8_moss_v1.1.py` (1342 lines) | `moss/hswq_convrot_int8_moss_v1.2.py` (1356 lines) |
| Converter change | — | export labels say v1.2; when the impact json carries `perturbation != "w8a8"` the run prints a `WARN` (the CLI does not abort; the node wrapper raises) |
| Pack layout, stamp, metadata, byte arithmetic | — | **identical** to v1.1 |
| Gate | `benchmark/moss_int8_traj_compare.py` | unchanged |

---

## 2. Mathematical foundations

### 2.1 Notation

| Term | Definition / Meaning |
|---|---|
| **candidate layer** | A tensor that satisfies the converter's four tests: the key lies under the detected prefix, ends with `.weight`, has `ndim ∈ {2,4}`, and its dtype is `float16` or `bfloat16`. A `float32` `.weight` is never a candidate (the converter keeps it in `float32`). Measured on the reference artifact: **185** (185 two-dimensional, 0 four-dimensional). |
| **diag target** | A module the impact tool probes: its `weight` is a tensor with `ndim == 2` and `convrot_group_size_for_features(int(weight.shape[1]), groupsize)` returns a group size. `--artifact`, `--protect_list` and `--limit` can narrow the list. On the reference checkpoint every candidate is a 2-D Linear with a valid group, so the two definitions describe the same 185 modules. |
| **ConvRot** | The pair $W_{\text{rot}} = W H^\top$ applied offline and $x' = xH$ applied online, per group of `in_features`; stamped per layer as `convrot: true` with `convrot_groupsize`. |
| **group size $g$** | The power-of-4 divisor of `in_features` chosen by `convrot_group_size_for_features`; the rotation never mixes channels across a group boundary. Measured distribution on the reference pack: **152** layers at 256 and **1** at 64. |
| **rotation basis** | With $H_g = \operatorname{diag}(H,\dots,H)$ the block-diagonal matrix of $K/g$ copies of the group Hadamard: $z = x H_g$ (rotated activation), $R = W H_g^\top$ (rotated weight). Both are row-major over the token axis. |
| **weight reconstruction** | $\hat R = \operatorname{dequant}(\operatorname{INT8}(R)) = q\cdot s$ (per-out-channel scale), the rotated INT8 weight the pack stores; $\varepsilon = \hat R - R$. In the original basis the effective weight is $W_q = \hat R H_g$. |
| **activation reconstruction** | $\hat z = \operatorname{dequant}(Q_{\text{row}}(z))$ with per-row scale $s_x$ ($Q_{\text{row}}$ = row-wise INT8: $s_x = \max_k\lvert z_{\cdot,k}\rvert/127$, $q = \operatorname{round}(z/s_x)$, clamp to the int8 range); $\delta = \hat z - z$. |
| **W8A8 layer** | The deployed layer: $y = \hat z\,\hat R^\top + b = \operatorname{diag}(s_x)\,Q_{\text{row}}(xH_g)\,dq_{\text{rot}}^\top + b$. This is what `comfy_kitchen.int8_linear(..., convrot=True)` computes. |
| **v1.1 probe value** | $W_q = \operatorname{dequant}(\operatorname{INT8}(W H_g^\top))\,H_g$ (§2.3 of the v1.1 guide): the error is $z\varepsilon^\top$ alone (the weight term). |
| **v1.2 probe value** | The W8A8 operator above, evaluated in place of one layer's output: the error is $z\varepsilon^\top + \delta R^\top + \delta\varepsilon^\top$ (§2.3). |
| **impact** $I(l)$ | Per-layer score: the mean, over the records of the trajectory (§2.7), of the relative MSE between the base trajectory and the trajectory with layer $l$ alone replaced by its W8A8 operator. Ascending = safest, descending = most sensitive. |
| **K** | The number of highest-impact layers reverted to their source dtype: `--keep_sensitive K` on the v1.2 converter, or the positional `k` of `gen_reverse_int8.py`. A per-checkpoint search value, not a method constant. |
| **reverted / protected layer** | A candidate whose `.weight` is the source tensor after the reverse step; its `.weight_scale`, `.comfy_quant` and `_quantization_metadata.layers` entry are absent. |
| **reverse** | Building the hybrid from the complete all-INT8 pack by moving the K highest-impact layers back to their original dtype (§6), as opposed to re-quantizing from the base. |
| **seeds** | `diag_impact_v2.py --seed` accepts a comma-separated list; the stored impact is the mean of the per-seed impacts. Default: one seed, `42`. |
| **gate** | The deterministic 25-seed latent-trajectory comparison (`benchmark/moss_int8_traj_compare.py`), which prints per-seed rows and its own `GATE: mean >= 0.95 AND 0/n bifurcated -> PASS` line. |

### 2.2 The Hadamard matrix

Both `moss/diag_impact_v2.py` and `moss/hswq_convrot_int8_moss_v1.2.py` build the rotation matrix
locally and import no other converter for it. The construction is a Kronecker power of the order-4
seed

$$h_4 = \begin{bmatrix} 1 & 1 & 1 & -1 \\ 1 & 1 & -1 & 1 \\ 1 & -1 & 1 & 1 \\ -1 & 1 & 1 & 1 \end{bmatrix}, \qquad H_{4^k} = \underbrace{h_4 \otimes \cdots \otimes h_4}_{k}, \qquad H \leftarrow \frac{H}{\sqrt{n}}$$

with the same four properties as v1.1 (measured on the `diag_impact.py` copy of the identical
`build_hadamard`; `diag_impact_v2.py` carries the same function unchanged at `:279`):

- **Order must be a power of 4.** The size test rejects `size < 4`, non-powers-of-two, and any
  size whose base-4 logarithm is not integral; sizes 4, 16, 64, 256 are accepted.
- **Every entry is exactly $\pm 2^{-k}$.** Built as a Kronecker power of $\pm 1$ and divided once
  by $\sqrt{n} = 2^k$; the set of absolute values of $H$ at $n \in \{4,16,64,256\}$ is the single
  number $2^{-k}$ in `float16`, `bfloat16`, `float32` and `float64`. In `float64` the identities
  $\|H-H^\top\|_\infty = 0$, $\|HH^\top - I\|_\infty = 0$ and $\|H^2 - I\|_\infty = 0$ hold exactly
  at every order.
- **The builders agree.** `diag_impact_v2.build_hadamard`, the converter's `build_hadamard` and
  `comfy_kitchen`'s `_build_hadamard` use the same seed, recursion and normalization; measured in
  `float32` at $n \in \{4,16,64,256\}$, the matrices are bit-identical (`torch.equal` true).
- **The matrix is a contract, not an implementation detail**: the identity of §2.3 is exact only
  under that agreement. The pack stores no rotation matrix, only the stamp.

### 2.3 The exact runtime layer and the error decomposition

**The deployed layer.** With $z = x H_g$ (row-wise, one row per token), the runtime output of a
ConvRot INT8 Linear with bias is

$$y \;=\; \operatorname{diag}(s_x)\,Q_{\text{row}}(z)\,\hat R^\top + b \;=\; \hat z\,\hat R^\top + b, \qquad \hat z = z + \delta,\quad \hat R = R + \varepsilon,$$

where $\hat z = \operatorname{diag}(s_x) Q_{\text{row}}(z)$ is the row-wise INT8-rounded activation
and $\hat R = q\cdot s$ the per-out-channel INT8-rounded weight, both re-expressed in the rotated
basis. The **exact** error relative to the float layer $y_0 = xW^\top + b = zR^\top + b$ is

$$\boxed{\;\Delta y \;\equiv\; y - y_0 \;=\; z\varepsilon^\top \;+\; \delta R^\top \;+\; \delta\varepsilon^\top\;}$$

This is an identity, not an approximation: expanding $(z+\delta)(R+\varepsilon)^\top$ and
subtracting $zR^\top$ gives the three terms. They are, in order:

- **the weight term** $z\varepsilon^\top$ — the error a weight-only probe reproduces (v1.1 measured
  this term alone: $\varepsilon = \hat R - R$, and in the original basis
  $W_q - W = \varepsilon H_g$);
- **the activation term** $\delta R^\top$ — the error caused by quantizing the rotated activation
  row-wise to INT8 against the (float) rotated weight;
- **the cross term** $\delta\varepsilon^\top$ — quadratic in the two quantization residuals.

The three terms are not independent: the squared error includes
$2\langle z\varepsilon^\top, \delta R^\top\rangle$, which can add or cancel.

**What the v1.1 probe measured.** `moss/diag_impact.py` replaces `module.weight.data` by
$W_q = \hat R H_g$ (rounded to the module's storage dtype) and runs the plain float module: its
perturbation is $x (W_q - W)^\top = x H_g \varepsilon^\top = z\varepsilon^\top$. The activation
quantization term is absent; the v1.1 guide states this explicitly (§2.9 of that document).

**What the v1.2 probe measures.** For one candidate layer at a time, a forward hook on that
module returns the output of the runtime operator

$$y = \operatorname{int8\_linear}(x,\; q,\; s,\; b,\; \text{code},\; \text{convrot}=\text{True},\; g)$$

instead of the module's float output. That single output equals $\hat z\hat R^\top + b$ of this
section, with the same $q,s,H_g$ convention as the shipped pack (§2.4–§2.5): the perturbation applied
to the layer is exactly $\Delta y = z\varepsilon^\top + \delta R^\top + \delta\varepsilon^\top$.
The measured drift on the trajectory is the response to the layer's **full** W8A8 error.

**Sizes of the terms (recorded on synthetic data in the v1.1 guide).** With random $64\times K$
weights and random $7\times K$ activations (`float32`, the eager row-wise quantizer of
`comfy_kitchen`), the v1.1 guide records the relative errors of the two single terms and of their
sum:

| $K$ | weight term $\lVert xW_q^\top - xW^\top\rVert/\lVert xW^\top\rVert$ | activation term $\lVert \text{runtime} - xW_q^\top\rVert/\lVert xW_q^\top\rVert$ | both $\lVert \text{runtime} - xW^\top\rVert/\lVert xW^\top\rVert$ |
|---|---|---|---|
| 256 | 6.8e-03 | 6.7e-03 | 9.3e-03 |
| 768 | 7.8e-03 | 7.2e-03 | 1.03e-02 |
| 3072 | 8.8e-03 | 8.9e-03 | 1.25e-02 |

For these rows the quadrature sum $\sqrt{w^2+a^2}$ is 9.55e-03, 1.06e-02 and 1.25e-02; the
recorded both-term values 9.3e-03, 1.03e-02, 1.25e-02 sit 2.6%, 3.0%, 0.1% below it. The implied
cosine between the two terms is
$\cos = \frac{c^2 - w^2 - a^2}{2wa} = -0.051$ ($K=256$), $-0.059$ ($K=768$), $-0.003$ ($K=3072$).
**Caveat: the table values have only two significant digits of mantissa** (6.8e-03 etc.), and the
formula amplifies that rounding: with the entries rounded to ±5e-05, the implied $\cos$ ranges are
−0.076 … −0.026 ($K=256$), −0.081 … −0.036 ($K=768$), **−0.022 … +0.017** ($K=3072$ — crossing zero).
So the correct reading is only: on these three rows the two terms are **weakly correlated (near
orthogonal, slightly negative on the first two, indeterminate on the third)**, not that a negative
correlation is established. The differences from the quadrature sums are 2.6%, 3.0% and 0.1%. The ratio on the real layers
was not measured in the v1.1 table and is not measured in this document.

**What the omission did to a ranking.** A weight-only score orders layers by
$\lVert z\varepsilon^\top\rVert$ (propagated); the deployed error is $\lVert \Delta y\rVert$ with
$\Delta y$ above. The activation term is non-negative in squared error and its size differs from
layer to layer (it depends on the activation's dynamic range, not only on the weight), so a
weight-only ranking is an approximation with a layer-dependent omitted term; no statement that the
ranking is preserved exists. The v1.2 probe realizes the complete $\Delta y$; §2.10 states what
remains approximate after that.

### 2.4 The runtime `int8_linear` operator the probe calls

`torch.ops.comfy_kitchen.int8_linear` is the dispatched op: on GPU it dispatches through
`comfy_kitchen`'s registry to a capable backend (CUDA / Triton / eager), and the eager reference
implementation is `comfy_kitchen.backends.eager.quantization.int8_linear`. Mathematically (in
every backend) with a ConvRot flag the operator performs,
in order:

1. `_build_hadamard(convrot_groupsize, device=x.device, dtype=x.dtype)` and
   `_rotate_activation(x, h, gs)`: reshape `x` to rows and multiply each group of `gs` channels by
   $H$ ($x' = xH_g$). Note the matrix is built in the **activation dtype** (all its entries are
   exact $\pm 2^{-k}$, §2.2).
2. `quantize_int8_rowwise(x_2d)`: `abs_max = x.abs().amax(dim=-1, keepdim=True)`,
   `scale = (abs_max.float()/127).clamp(min=1e-30)`, `q = round(x/scale).clamp(-128,127).to(int8)`.
3. int8 GEMM: `result = x_8 @ weight.T` (int32 accumulator) against the stored INT8 weight `q`.
4. scale by `weight_scale * x_scale`, cast to the requested output dtype, add `bias` (if given).
5. optional residual/`input_act` folding (unused by this pipeline).

The probe calls exactly

```python
torch.ops.comfy_kitchen.int8_linear(x2, qdata, qscale, b, code, True, gs)
```

with `x2 = x.reshape(-1, K).contiguous()`, `convrot=True`, `convrot_groupsize=gs`, and
`output_dtype_code = code`. The code mapping used by the probe (verified by calling the op with
each code and reading the returned dtype) is `float32 -> 0`, `float16 -> 1`, `bfloat16 -> 2`.
On this family the activations are `bfloat16`, so the default `--act_dtype bf16` selects code 2.

**Inputs to the op are the pack's own tensors.** `build_w8a8_quant_state(w, gs, device)` computes
the weight side with the runtime's own quantizer:

```python
qdata, qscale = eq.quantize_int8_convrot_weight(w.float(), gs)   # rotate W@H^T -> rowwise INT8
```

`quantize_int8_convrot_weight` is `_build_hadamard(gs, dtype=weight.dtype)` →
`_rotate_weight(weight, h, gs)` → `quantize_int8_rowwise(weight_rot)` — i.e. the same rotate-then-
row-wise-INT8 as §2.3 with `float32` weights. It is the same function the runtime quantizer
`TensorWiseINT8Layout.quantize(..., convrot=True, per_channel=True)` calls.

### 2.5 The weight side equals the shipped pack (measured)

**The converter's pack path.** `moss/hswq_convrot_int8_moss_v1.2.py` computes, per candidate:

```python
w_fp = tensor.float()
h_matrix = build_hadamard(used_gs, device="cpu", dtype=torch.float32)
w_fp = rotate_weight(w_fp, h_matrix, used_gs)
q, scale = pack_channelwise(w_fp)
```

with `pack_channelwise` reducing `abs().amax(dim=1)` per output row, `scale = clamp(amax, min=1e-6)/127`,
`q = round(w/scale).clamp(-127,127)`.

**Measured equality.** On four random `bfloat16` weights (seed 0; shapes 64×256 twice, 128×512,
256×256; group size 256), `rotate_weight` + `pack_channelwise` (converter path) and
`comfy_kitchen.backends.eager.quantization.quantize_int8_convrot_weight(w.float(), gs)` (probe
path) produced **identical int8 codes** (`torch.equal(q1, q2)` true four times; maximum code
difference 0) and **identical scales** (maximum relative difference 0.0). Both clamp the scale at
different floors (`1e-6` vs `1e-30`) and their round-clamps differ in name (`±127` vs `-128..127`);
on the tested shapes these differences changed nothing (no row hit the floor; the bound
$|w|/s \le 127$ holds in float32). The equality on every possible tensor is not claimed; the
measured agreement covers the four tested shapes.

**Measured equivalence of the two execution paths.** Taking a `QuantizedTensor` weight
(`TensorWiseINT8Layout.Params(scale=qscale, orig_dtype=bfloat16, convrot=True, convrot_groupsize=gs)`)
and calling `torch.nn.functional.linear(x, qt_w, bias)` — the path a loaded pack takes through the
ComfyUI mixed-precision Linear — returns the same values as the probe's direct call to
`torch.ops.comfy_kitchen.int8_linear(x, qdata, qscale, bias, code, True, gs)`: **maximum absolute
difference 0.0** on a `bfloat16` 16×256 weight, 7×256 input (`torch.manual_seed(0)`), and 0.0 on a
`float32` 32×256 synthetic linear. `verify_w8a8_probe_matches_runtime_linear` repeats this check
inside every run for every target (§5.5) and raises on any non-zero difference.

### 2.6 The probe pipeline: what is replaced and what is not

- **One layer at a time.** For target $l$, the hook intercepts that module's forward, computes the
  W8A8 operator on the received input and returns it (same shape, dtype of the original result).
  The module's parameters are never modified; after the trajectory the hook is removed. All other
  layers run exactly as in the base.
- **No storage-dtype rounding of the weight.** v1.1 copied $W_q$ into a `bf16`/`fp16` parameter,
  so the error actually injected included the rounding of $W_q$ to the storage dtype. v1.2 passes
  the INT8 codes and float32 scales straight to the op; the weight term is the unrounded
  $\hat R - R$ inside int8 arithmetic with float32 scales, and the output is cast to the layer's
  result dtype (`… .to(result.dtype)`), as the real runtime does.
- **The activation error is the runtime's own.** The activation is rotated and quantized by the op
  itself (steps 1–2 of §2.4); no re-implementation is involved on the activation side.
- **Bias.** `mod.bias.reshape(-1)` is passed to the op (or `None`); the op adds it after scaling.
  This matches the plain module's bias.

### 2.7 The impact metric

**What a record is.** `comfy.k_diffusion.sampling.sample_euler` calls the callback once per step
$i$, after the model evaluation of that step and before its Euler update, passing the latent that
was the *input* of that evaluation. With `--steps T` the callback fires $T$ times and the recorded
list is

$$r_0 = x_{\text{init}}, \qquad r_i = \Phi_{i-1}(r_{i-1}) \quad (1 \le i \le T-1),$$

where $x_{\text{init}}$ is the starting latent after the model's noise scaling and $\Phi_{i-1}$ the
Euler update of step $i-1$. Record $i$ is the input of step $i$ and the output of step $i-1$; the
output of the last step is not among the records.

For seed $s$, let $r_t^{\text{ref}}$ be record $t$ on the unmodified base and $r_t^{(l)}$ the same
record with layer $l$ alone replaced by its W8A8 operator:

$$\mathrm{relMSE}(a, b) = \frac{\sum (a - b)^2}{\sum b^2}, \qquad \mathrm{imp}(l; s) = \frac{1}{T}\sum_{t=0}^{T-1} \mathrm{relMSE}\!\left(r_t^{(l)},\, r_t^{\text{ref}}\right), \qquad I(l) = \frac{1}{|S|}\sum_{s\in S}\mathrm{imp}(l; s)$$

`rel_mse(a, b)` reshapes each tensor to `(batch, -1)`, sums $(a-b)^2$ over the flattened rows of
$a,b$ and divides by $\sum b^2$, returning a Python float; `imp` is the arithmetic mean over all
$T$ records; the stored `impacts[l]` is the mean over the seed list (one seed, `42`, by default).
Since both runs start from the same noise (`prepare_noise` depends only on the seed and the latent
shape), $r_0^{(l)} = r_0^{\text{ref}}$ and the $t=0$ term is exactly 0; the mean is the sum of the
$T-1$ nonzero terms divided by $T$.

**Note on the probe meaning.** The score is not $\lVert\Delta y_l\rVert$ of one layer; it is the
trajectory-level response to replacing that layer by its W8A8 operator, measured against the base
trajectory. Larger = the layer's quantization error breaks the trajectory more.

### 2.8 Aggregate statistics and the seed-rank correlation

For each layer key, over the per-seed values $\{v_1,\dots,v_n\}$ (`n = n_seeds = len(vals)`): the
mean $\mu$; the **population** standard deviation $\sqrt{\frac1n\sum(v_i-\mu)^2}$; `max`; and `p95`
= the element at sorted index $\operatorname{round}(0.95\,(n-1))$. `per_seed` stores the raw list.

A layer is *complete* when it has a value every seed in the list has. For complete layers,
`rank_per_seed[str(seed)]` is the layer's position (1 = lowest impact) among the complete layers in
the ascending sort of that seed's values.

With two or more seeds, `seed_rank_correlation` stores for each seed pair $(a,b)$ a Spearman $\rho$
over the complete layers: average ranks (ties share the average of their positions; `_rank_average`
returns 1-based ranks), the Pearson correlation of the two rank vectors, and `rho_min` / `rho_mean`.
$\rho$ near 1 means the ordering is stable across trajectories; it is a reported statistic, not a
gate. The v1.2 code and its aggregation are unchanged from v1.1 in this part.

### 2.9 The reverse selection and the exact-tensor restore

Selection is by **descending impact**: sort `impacts` by value, highest first, and take the first
`K` entries (`sorted(..., key=lambda kv: kv[1], reverse=True)`; the v1.2 converter sorts its own
converted-layer list the same way). A layer missing from the source pack as INT8 (`weight` not
`int8`), absent from the base checkpoint (`--fp16`), or already non-INT8 does not consume the
selection: `gen_reverse_int8.py` skips it and counts it; the converter restricts the pool to the
layers it just converted (`converted_module_keys`) and warns when fewer than `K` had an impact
entry.

The restore is **identity by reference**: `sd[wk] = base_tensor`, where the tensor is read from the
`--fp16` base through `safe_open.get_tensor` in its original dtype (`bfloat16` or `float16`) — exact
bytes, not a dequantized reconstruction. Then `.weight_scale` and `.comfy_quant` are deleted if
present, the layer's `_quantization_metadata.layers` entry is removed (the code pops all three key
spellings: prefixed base key, stripped name, raw name), and if the base carries `.bias` for the
layer the original bias replaces the one in the source pack. `bias_corr_pending.pop(mk, None)` in
the converter is the same idea for the one-pass form: a reverted layer receives no Card 1 delta.

After a run two identities must hold on the saved file: the number of `int8` `.weight` tensors
equals the number of stamps, of scales and of `_quantization_metadata.layers` entries, and that
number plus the number of reverted layers equals the candidate count. For `K ≤ 185` the pack carries
**185 − K** INT8 layers and `K` layers in their original dtype; the one-pass converter prints the
same two numbers as `Converted layers: 185 − K` and `keep_sensitive reverted to original dtype: K`.

### 2.10 What the impact score now captures, and what it does not capture

**Captured (all of this, exactly, for the probed layer):**

- the weight error term $z\varepsilon^\top$ with the pack's own INT8 codes and scales (no
  storage-dtype rounding of $W_q$);
- the activation quantization error $\delta R^\top$ through the runtime's own rotation +
  row-wise INT8 quantization;
- the cross term $\delta\varepsilon^\top$ and the inner product of the terms, because the output is
  the operator's output, not a sum of separately estimated pieces.

**Not captured (unchanged from v1.1 in kind):**

- **Marginal, single-layer.** One layer is perturbed at a time on the pristine base. The score is
  the trajectory response to that layer's finite W8A8 error with every other layer exact; the sum
  of layer scores is not the error of quantizing all layers together (the interaction of two
  layers' errors is measured by no single probe). The pipeline uses the ordering, not an
  additivity claim; the gate re-measures the assembled pack.
- **Pristine state at the probe.** The probe's input $x$ in the perturbed forward is the trajectory
  state of the unperturbed base; in the assembled pack the inputs themselves are those of the
  quantized network. The probe's activation term is $Q$ of the pristine activation, not of the
  drifted one.
- **A ranking, not a bound.** `imp` is a measured relative MSE on a trajectory with the default one
  seed `42`; it carries no confidence interval and is not comparable across different step counts
  or resolutions. `--seed` can average several seeds and `seed_rank_correlation` reports how
  stable the ordering is.
- **Mean score vs the gate's tail criterion.** The ranking orders by mean relative MSE over the
  records; the gate requires the mean final cosine ≥ 0.95 **and 0/n bifurcated**. A layer that is
  cheap on average but causes a rare bifurcation is not privileged by this score.
- **No image-quality claim.** The metric compares latents; identical noise pictures correlate at
  0.99. Picture judgement is by decoding and looking.

### 2.11 Why the activation term is included: the theoretical boundary

Stated as formally as the argument goes:

1. **Protection removes both terms.** Reverting layer $l$ to its exact source weight makes the layer
   an exact float layer: both $\varepsilon_l$ and $\delta_l$ vanish at that layer. Therefore the
   quantity of interest for "which layer to protect" is the layer's full W8A8 error response, not
   its weight-error part alone.
2. **The omitted term is non-negative in squared error and layer-dependent.** For the layer-local
   error, $\lVert\Delta y\rVert^2 = \lVert z\varepsilon^\top\rVert^2 + \lVert\delta R^\top\rVert^2 + \lVert\delta\varepsilon^\top\rVert^2 + 2\langle z\varepsilon^\top,\delta R^\top\rangle + \dots$;
   a weight-only score
   omits $\lVert\delta R^\top\rVert^2$ and the inner products with it: with only its own term
   omitted the squared layer error changes by that non-negative term (so the layer's error is
   understated), but the cross inner products $2\langle z\varepsilon^\top,\delta R^\top\rangle$
   and $2\langle\delta R^\top,\delta\varepsilon^\top\rangle$ may add or subtract, so the direction
   and size of the bias differ from layer to layer. Nothing makes this error constant across
   layers, so a weight-only ranking can order two layers differently from the complete error.
3. **The complete-error ranking is the closer surrogate, not a theorem.** Under a simplified assumption
   that the final quality loss is the sum over quantized layers of their single-layer error
   contributions (independence, no interaction), the best K-protection is the K largest
   contributions; the complete-error score estimates those contributions better than its
   weight-only part. Real multi-layer quantization includes interactions (error interaction,
   nonlinear amplification, cancellation) that no single-layer ranking captures.
4. **What was observed after the change.** v1.2 measured on the `OneObsession_BASE_v2` checkpoint
   reached the gate's mean threshold at a smaller K than v1.1 did on the same checkpoint (§10.2).
   That is one measured point, not a proof that the complete-error ranking is always closer; the
   gate remains the acceptance.

**Why the earlier approximate wording is refined here.** An earlier informal argument wrote the
total error as "roughly orthogonal sum" of the two terms. The exact identity has three terms plus
the inner product; the recorded synthetic rows give inner-product cosines of −0.05, −0.06, −0.003
(§2.3). The same synthetic rows also show both-term / single-term ratios that vary slightly with
$K$; no general constant-ratio or constant-correlation assumption is used anywhere in this
document.

---

## 3. Why the trajectory impact, and why reverse

### 3.1 Static weight error vs propagation through the sampling map

A per-weight scalar (histogram MSE, absolute error, singular values) measures the size of the
quantization error in the weight tensor; it does not measure what that error does to the sampled
trajectory. The impact tool runs the production sampler on the unmodified base and on the same base
with one layer replaced by its quantized operator, and scores the divergence of the recorded
per-step latents. The ordering is therefore a property of the model's dynamics under the sampler,
not a property of a weight histogram. (This design is inherited unchanged from v1.1; the v1.2
change is only that the perturbed layer is the full W8A8 layer instead of the weight-only
reconstruction.)

### 3.2 One layer at a time against the pristine base

Every probe trajectory starts from the base's own noise, base's own states and base's own weights
except for the single target layer. The drift measured is the response to that layer's operator
alone.

### 3.3 Ascending is safety, descending is protection

`impacts[l]` is a divergence; small = the layer tolerates its quantization; large = the layer
breaks the trajectory. Selection sorts descending: the largest impacts are the ones reverted to
their original dtype (the `keep_sensitive` path of the converter, and the k of the builder).
The per-seed `rank_per_seed` statistic in the json is ascending (1 = safest); it is a report, not
the selection order.

### 3.4 Why build from the all-INT8 pack ("reverse")

The reverse builder starts from the complete all-INT8 pack and replaces the K highest-impact
layers' tensors with the exact source tensors (§2.9). No layer is re-quantized after the fact; the
kept layers stay exactly as the all-INT8 pack produced them (their INT8 codes, scales and stamps
are copied unchanged). In the one-pass converter form the same reversion is applied to the
in-memory originals before saving (`--impact <json> --keep_sensitive K`).

### 3.5 What the v1.2 ranking replaces

The v1.1 pipeline ranks by the trajectory response to the weight-error-only injection (v1.1
guide §2.3, §5.5). v1.2 ranks by the trajectory response to the full W8A8 operator (§2.3 above).
All other parts of the pipeline — candidate surface, metric, seed statistics, reverse selection,
restore, layout, gate — are byte-for-byte the v1.1 ones (converter and diag changes are enumerated
in §1.1).

---

## 4. Architecture surface

The candidate surface is a property of the base checkpoint and is unchanged by the v1.2 probe.
The measured inventory of the reference checkpoint is recorded in the v1.1 guide §4; the summary
reproduced here:

- The MOSS-Image DiT is a 42-block transformer with four projections per block
  (`qkv`, `o`, `ffn_up_gate`, `ffn_down`), plus `shared_block_modulation`, `video_head_modulation`,
  `time_embedding.*`, `text_embedder.*`, `video_embedder`, `final_linear_video`.
- **Candidates: 185** two-dimensional ConvRot-eligible Linears, 0 four-dimensional (this family has
  no Conv2d candidates; the converter has a Conv2d path for other families but it is unused here).
- Candidates by `in_features` $K$ (measured on the reference geometry):

| $K$ | Candidates | Predicted group size | Tensors |
|---|---|---|---|
| 128 | 1 | 64 | `video_embedder` |
| 256 | 1 | 256 | `time_embedding.0` |
| 3072 | 138 | 256 | `layers.N.proj.{qkv,o,ffn_up_gate}` (126), `shared_block_modulation`, `video_head_modulation`, `text_embedder.blocks.{0,1}.{qkv,proj,ffn_up,ffn_gate}`, `time_embedding.2`, `final_linear_video` |
| 4096 | 1 | 256 | `text_embedder.proj` |
| 8192 | 44 | 256 | `layers.N.proj.ffn_down` (42), `text_embedder.blocks.{0,1}.ffn_down` (2) |
| **185** | | | |

- Group-size distribution on the reference pack: **152 layers at 256, 1 layer at 64** (the
  128-wide `video_embedder`).
- The v1.2 probe does not add or remove candidates; `diag_impact_v2.py` enumerates the same
  `mods` map as v1.1 (weight ndim == 2 and `convrot_group_size_for_features(in_features, groupsize)`
  returns a value).

---

## 5. The impact tool (`moss/diag_impact_v2.py`, 876 lines)

### 5.1 CLI surface

```
python moss/diag_impact_v2.py <base.safetensors> [impact_out.json] --clip_path <qwen3.5-9b> \
    [--comfy_path <ComfyUI-master>] [--steps 25] [--seed 42] [--width 1024] [--height 1024] \
    [--cfg 1.0] [--sampler euler] [--scheduler simple] [--act_dtype bf16] \
    [--perturbation w8a8|weight_only] [--artifact <pack>] [--limit N] \
    [--protect_list <json|txt>] [--progress-every 25] \
    [--prompt <text>] [--negative <text>] [--groupsize 256]
```

| Option | Default | Meaning |
|---|---|---|
| `base` (positional) | — | FP16/BF16 MOSS-Image DiT safetensors; the pristine trajectory base. |
| `out` (positional, optional) | `<repo>/impact/impact_<stem>.json` | Output json; a bare filename goes under `<repo>/impact/`, a path with a directory is used as given. |
| `--clip_path` | required | Qwen3.5-9B CLIP safetensors for the MOSS-Image text encoder (loaded to CPU, encoded, unloaded). |
| `--comfy_path` | `<repo>/ComfyUI-master` | ComfyUI root; must contain `comfy/ldm/moss_image/model.py`. |
| `--steps` | 25 | Trajectory denoising steps. |
| `--seed` | `42` | Comma-separated trajectory seeds; the stored impact is the mean across seeds. |
| `--width`, `--height` | 1024, 1024 | Latent geometry (H/16 × W/16, 128 channels). |
| `--prompt`, `--negative` | the gate's default prompt, negative `""` | Conditioning text. |
| `--cfg` | 1.0 | MOSS-Image default cfg. |
| `--sampler`, `--scheduler` | `euler`, `simple` | Production sampler names passed to `comfy.sample.sample`. |
| `--groupsize` | 256 | Preferred ConvRot Hadamard group size (power of 4). |
| `--artifact` | none | Optional ConvRot INT8 pack: narrow the candidate list to the layers it converted (`_quantization_metadata.layers`). |
| `--limit` | none | Debug limit on the number of measured targets. |
| `--protect_list` | none | JSON/txt names kept at full precision (excluded from measurement). |
| `--progress-every` | 25 | Print cadence of the per-target sweep. |
| `--act_dtype` | `bf16` | `bf16` / `fp16` / `float`: selects the **output dtype code** of the `int8_linear` call (`float32→0`, `float16→1`, `bfloat16→2`) and the input dtype used by the built-in equivalence check. The hook's input `x` arrives in the model's own dtype; after the op (cast to `out_dtype`) the hook result is cast back to `result.dtype` (`.to(result.dtype)`), so the layer's output dtype seen by the model is unchanged. |
| `--perturbation` | `w8a8` | `w8a8` (v1.2 default): the layer's forward is the W8A8 runtime operator. `weight_only`: the exact v1.1 weight-only injection (kept as a replica for comparison). |

### 5.2 Setup and load path

Unchanged from v1.1 in structure: `_clear_argv_for_comfy()` / `_restore_argv()` hide the script's
own args from Comfy's parser; `_install_torchaudio_stub()` and `_install_comfy_aimdo_stub()`
install optional-dependency stubs; `setup_comfy(comfy_path)` puts the specified ComfyUI root at the
front of `sys.path`; `import_comfy()` binds `comfy.sd`, `comfy.sample` and
`comfy.model_management`. `verify_moss_signature(base)` checks the MOSS-Image signature pair
(`shared_block_modulation.weight` + `layers.0.proj.ffn_up_gate.weight`) and is fatal if missing.
The base is loaded with `comfy.sd.load_diffusion_model(os.path.abspath(base), {})`; the text
encoder is loaded from `--clip_path` on CPU, encodes the positive/negative prompt, then unloads
(`load_moss_clip_and_encode`). `make_latent(model, width, height)` builds the zero latent
`[1, 128, H/16, W/16]` and fixes its channels via `comfy.sample.fix_empty_latent_channels`.

The v1.2 additions live after the model load: the probes import `comfy_kitchen`'s eager
quantization module and `comfy.quant_ops.QuantizedTensor` lazily in `_runtime_kernels()` (line 362).
The impact tool applies no `apply_comfy_quant_int8_patches` (it never imports that module).

### 5.3 Target enumeration

Identical to v1.1: after loading, the script walks `net.named_modules()`, keeps modules whose
`weight` is a tensor with `ndim == 2` and `convrot_group_size_for_features(int(weight.shape[1]),
args.groupsize)` not `None`, and stores `(module, group_size)` in `mods`. `--artifact` intersects
this map with the pack's `_quantization_metadata.layers` (reporting how many were excluded as
ineligible), `--protect_list` removes named layers, and `--limit` truncates the list. With no
narrowing option the targets are all candidates (185 on the reference geometry).

### 5.4 One trajectory: `run_trajectory`

`run_trajectory(patcher, positive, negative, latent0, *, seed, steps, cfg, sampler, scheduler)`
calls `comfy.sample.prepare_noise(latent0, seed, None)` and then `comfy.sample.sample(patcher,
noise, steps, cfg, sampler, scheduler, positive, negative, latent0, denoise=1.0, disable_noise=False,
…, callback=cb, disable_pbar=False, seed=seed)`. The callback appends `x.detach().float().cpu()`
to the list on every step; the returned list is the $T$ records of §2.7. The same routine is the
pristine run and the perturbed run in both v1.1 and v1.2.

### 5.5 The per-layer probe loop (v1.2)

For each seed in the list the script runs, in order:

1. **Pristine trajectory** — `x_ref = run_trajectory(...)` on the unmodified base (line 722–725).
2. **For each target `n` in `targets`** with module `m` and group size `gs` (lines 729–777):

```
if args.perturbation == "w8a8":
    qstate = build_w8a8_quant_state(m.weight.data, gs, m.weight.device)      # line 733
    if n not in verified_targets:
        verify_w8a8_probe_matches_runtime_linear(m, qstate, args.act_dtype)  # line 738
        verified_targets.add(n)
    x_t, n_calls = run_trajectory_w8a8_probe(patcher, positive, negative, latent0, m, qstate,
                                             seed=seed, steps=args.steps, cfg=args.cfg,
                                             sampler=args.sampler, scheduler=args.scheduler,
                                             act_dtype=args.act_dtype)       # lines 741–746
    if n_calls == 0: SKIP (0 forward calls); continue
    imp = sum(rel_mse(x_t[i], x_ref[i]) for i in range(len(x_ref))) / len(x_ref)
    call_counts[n] = n_calls
else:                                   # --perturbation weight_only: the v1.1 replica (lines 757–775)
    w0 = m.weight.data.clone(); qerr = convrot_int8_quant_error(w0, gs)
    m.weight.data.copy_(qerr.to(w0.dtype)); x_t = run_trajectory(...); m.weight.data.copy_(w0)
    imp = mean rel_mse(x_t, x_ref)
if math.isfinite(imp): per_seed.setdefault(_pack_key(n), []).append(float(imp))
```

**`build_w8a8_quant_state(w, gs, device)` (line 377).** 
`wf = w.detach().to(device=device, dtype=torch.float32)`;
`qdata, qscale = eq.quantize_int8_convrot_weight(wf, gs)`; then wraps the pair into a
`QuantizedTensor` with `TensorWiseINT8Layout.Params(scale=qscale, orig_dtype=w.dtype,
orig_shape=tuple(w.shape), is_weight=True, convrot=True, convrot_groupsize=int(gs))`. Returns
`{"qdata", "qscale", "gs", "qt_w"}`; `qdata` is `int8 [O, K]`, `qscale` `float32 [O, 1]`,
`qt_w` is used only by the equivalence check.

**`verify_w8a8_probe_matches_runtime_linear(mod, qstate, act_dtype)` (line 392).**
Builds `x = torch.randn(8, w.shape[1], device=w.device, dtype=out_dtype) * 0.5` (8×K, the
`--act_dtype` dtype), evaluates
`y_op = torch.ops.comfy_kitchen.int8_linear(x.contiguous(), qdata, qscale, b, code, True, gs)` and
`y_lin = F.linear(x.contiguous(), qstate["qt_w"], b)` (the loaded-pack path), and requires
`max|y_op − y_lin| == 0.0`; any difference raises `RuntimeError("W8A8 probe mismatch vs
QuantizedTensor Linear: max abs diff=…")`. Verification runs once per target per process
(`verified_targets` is a set outside the seed loop).

**`run_trajectory_w8a8_probe(...)` (line 410).** Registers a forward hook on `mod`:

```python
def hook(module, args, result):
    x = args[0]
    osh = x.shape
    x2 = x.reshape(-1, osh[-1]).contiguous()
    y = torch.ops.comfy_kitchen.int8_linear(x2, qdata, qscale, b, code, True, gs)
    return y.reshape(*osh[:-1], nout).to(dtype=result.dtype)
```

`b = mod.bias.reshape(-1)` if the module has a bias else `None`; `nout = qdata.shape[0]`;
`code` is `_dtype_code(out_dtype)` from `--act_dtype`. After `run_trajectory(...)` the hook is
removed in a `finally:` block; the call count `calls[0]` is returned. The function does not touch
`module.weight`; the base parameters stay intact.

**Guard rails.**

- If `build_w8a8_quant_state` raises, the layer is skipped with `ERR quant <name>: …` and is not
  recorded.
- If the hook was never called (`n_calls == 0`), the layer is skipped with
  `SKIP (0 forward calls): <name>` and not recorded (no zero is written for an unmeasured layer).
- An exception in the perturbed trajectory records `imp = nan`; `math.isfinite` excludes it from
  `per_seed` (line 776–777).
- In the `w8a8` branch the model is unmodified outside the hook's lifetime; in the `weight_only`
  branch the original weight is restored in `finally` (line 774).

**Measured apparatus checks (synthetic, this document).**

- `verify_w8a8_probe_matches_runtime_linear` passes with diff 0.0 on a CPU float32 `Linear(256→32,
  bias)` and on the bfloat16 16×256 case of §2.5.
- Hook-vs-direct-op: the value returned by the hook code equals a direct
  `torch.ops.comfy_kitchen.int8_linear(...)` call (max abs diff 0.0).
- Perturbation is non-zero and level-expected: on a synthetic float32 `Linear(256→32)` (weights
  `randn(32,256)×0.3`, seed 1; input `randn(2,4,256)`), the W8A8 hook changes the output with
  relative Frobenius difference **9.5518e-03** from the float output — the same order as the
  synthetic single-layer error in §2.3.

### 5.6 Aggregation and the json payload

After the seed loop, the same aggregation as v1.1 (`impact_stats` mean/std/max/p95/n_seeds/per_seed;
`rank_per_seed`; Spearman pairs `rho_min`/`rho_mean`) is computed from `per_seed`, and `impacts[k]
= mean of per_seed[k]`. The payload (line 851) is:

| Key | Meaning |
|---|---|
| `x_ref_norm` | $\lVert x_{\text{ref,last}}\rVert_F^2$ of the last pristine record of the last seed (denominator record). |
| `steps`, `cfg`, `sampler`, `scheduler`, `width`, `height`, `seeds` | The measurement settings (recorded as run). |
| `base` | `os.path.abspath(args.base)` — the checkpoint the ranking belongs to. |
| `impacts` | `{layer_key: mean impact}` — the ranking source; identical key format to v1.1 (`model.diffusion_model.…`). |
| `impact_stats` | Per layer: mean, std (population), max, p95, n_seeds, per_seed. |
| `impacts_per_seed` | `{layer_key: [per-seed values in the seed list's order]}`. |
| `seed_rank_correlation` | Per seed pair `{a, b, rho, n_layers}` plus `rho_min`, `rho_mean`. |
| `perturbation` | **new in v1.2** — `"w8a8"` or `"weight_only"` (the mode that produced the numbers). |
| `act_dtype` | **new in v1.2** — the `--act_dtype` used (`None` for `weight_only`). |
| `layer_forward_calls` | **new in v1.2** — `{module_name: hook call count}` from the **last seed only**, recorded for each layer measured successfully in that last seed (a layer that errored or was skipped on the last seed is absent from this map even if it has impact values from earlier seeds). |

The `impacts` map keeps the v1.1 key format, so `gen_reverse_int8.py` (§6) and the v1.2 converter
consume the json without modification.

### 5.7 Operational contract of the measurement

- **One measurement at a time on the GPU.** Each trajectory owns the model and the GPU; finish
  and release before the next job.
- **Cost.** Per seed: one pristine trajectory + one full trajectory per target (185 on the
  reference geometry); the default 25-step, 1024×1024 trajectory. The w8a8 branch adds one weight
  quantization (`quantize_int8_convrot_weight` on one layer, float32) per target per seed and a
  per-layer forward-hook call per step that runs the int8 op; it does not re-run different
  trajectories.
- **Seeds.** `--seed` is a comma list; `impacts` is the mean over the list; `seed_rank_correlation`
  reports stability when the list has ≥2 entries.
- **A `weight_only` json is not a v1.2 ranking.** The script allows `--perturbation weight_only`
  for a v1.1-compatible measurement; the payload is then marked `perturbation: "weight_only"` and
  the v1.2 converter (§7.3) prints a WARN if it is handed such a json (the node wrapper raises).
  Do not mix v1.2 arms with a `weight_only` json.

### 5.8 Synthetic checks of the v1.2 additions (summary of measured facts)

| Check | Result |
|---|---|
| `quantize_int8_convrot_weight` (probe) vs converter `rotate_weight`+`pack_channelwise` on random bf16 weights (seed 0; 64×256 ×2, 128×512, 256×256; gs 256) | int8 codes identical (`torch.equal` true ×4; max code diff 0); scale max rel diff 0.0 |
| `torch.ops.comfy_kitchen.int8_linear(x, qdata, qscale, None, 2, True, 256)` vs `F.linear(x, qt_w)` (bf16 16×256 weight, 7×256 input, seed 0) | max abs diff 0.0 |
| Same with float32 32×256 weight / code 0 | max abs diff 0.0 |
| dtype code map | code 0 → float32, 1 → float16, 2 → bfloat16 (read from returned dtype) |
| 32×256 float32 synthetic Linear, hook output vs float output (seed 1, weights ×0.3, input 2×4×256) | relative difference 9.5518e-03 (non-zero perturbation) |
| `verify_w8a8_probe_matches_runtime_linear` | passes (0.0 difference) in the above cases |

These are synthetic-tensor facts, not checkpoint measurements.

---

## 6. The reverse builder (`moss/gen_reverse_int8.py`, 174 lines)

The builder is unchanged from v1.1 (see the v1.1 guide §6 for the full description and the
synthetic exercise):

- **Input**: `<src>` all-INT8 ConvRot pack, `<impact.json>`, `--fp16 <base>`.
- **Selection**: `ranked = sorted(impacts map by value, reverse=True)`; the top `k` entries are
  reverted; an entry whose source `.weight` is not INT8 or whose base tensor is missing is skipped
  and counted.
- **Restore**: the base tensor is copied by value, `.weight_scale`/`.comfy_quant` deleted,
  metadata entry popped, bias replaced from base if present.
- **Output**: the same HSWQ ConvRot INT8 mixed layout as v1.1.

**v1.2 compatibility.** The builder reads only the `impacts` map (it does not inspect
`perturbation`). A `diag_impact_v2.py` json (with `perturbation: "w8a8"`) therefore works
unchanged. **Caution**: because the builder does not check `perturbation`, a v1.1 json would also
be accepted silently by this script; only the v1.2 converter and the node wrapper report the json's
mode. Use the v1.2 json for v1.2 results.

---

## 7. The v1.2 converter (`moss/hswq_convrot_int8_moss_v1.2.py`, 1356 lines)

### 7.1 What is shared with v1.1 and what changed

The conversion, quantization, Card 1 bias correction, protection reversion, stamp, metadata and
output layout are the v1.1 code. The diff from v1.1 is restricted to:

1. **Docstring/title text** — the header now names v1.2 / `moss/diag_impact_v2.py` / W8A8.
2. **Run banner** — prints `Mode … | v1.2 W8A8 impact reverse | device=… | FULL ConvRot INT8
   (MOSS-Image)` (line 870).
3. **Impact source report** (lines 1129–1140): after loading the json, reads
   `imp_source = str(imp_payload.get("perturbation", "weight_only"))` and `act_dtype`:
   - if `imp_source != "w8a8"` prints
     `[keep_sensitive] WARN: impact json perturbation=<…> (not W8A8; expected diag_impact_v2.py default --perturbation w8a8)`;
   - else prints `[keep_sensitive] impact source: perturbation=w8a8 (weight+activation INT8), act_dtype=<…>`;
   - the ranking banner now reads `[keep_sensitive] v1.2 W8A8 trajectory-impact ranking: pool=…
     ranked=… (no impact=…) | top-… highest-impact layers -> original dtype`.
   **The CLI prints a WARN only; it does not raise.** (The ComfyUI node wrapper of §7.8 raises
   `ValueError` for a non-w8a8 json before invoking this script.)
4. **Help strings** for `--keep_sensitive` / `--impact` now name `moss/diag_impact_v2.py`.

No quantizer, selection, restore or output code changed. Line numbers of the unchanged landmarks:
`convert_to_int8` starts at line 843, `main` at 1219, `_revert_to_original` at 1081, the
keep_sensitive block at 1101, the `keep_sensitive` guards at lines 891–899.

### 7.2 CLI surface (same flags as v1.1)

```
python moss/hswq_convrot_int8_moss_v1.2.py --model <base.safetensors> --output <pack.safetensors> \
    [--per_channel_int8] [--bias_correction] [--calib_file <txt>] [--clip_path <qwen3.5-9b>] \
    [--comfy_path <ComfyUI>] [--num_calib_samples 32] [--num_inference_steps 25] \
    [--no-convrot] [--group_size 256] [--keep_sensitive K] [--impact <impact.json>]
```

| Option | Default | Meaning |
|---|---|---|
| `--model` / `--input` | required | MOSS-Image input safetensors (base for the original tensors). |
| `--output` | required | Output safetensors path. |
| `--per_channel_int8` | off | Card 3 plain-branch per-channel; ConvRot layers always pack channelwise. |
| `--bias_correction` | off | Card 1 bias delta (needs `--calib_file` + `--clip_path`; DualMonitor). |
| `--calib_file` | none | Calibration prompts file (one prompt per line). |
| `--clip_path` | none | Qwen3.5-9B CLIP (CLIPType.MOSS_IMAGE) for calibration. |
| `--comfy_path` | none | ComfyUI root (must contain `comfy/ldm/moss_image/model.py`). |
| `--num_calib_samples` | 32 | DualMonitor calib samples. |
| `--num_inference_steps` | 25 | DualMonitor timestep sweeps per sample. |
| `--no-convrot` | off | Plain int8_tensorwise only. |
| `--group_size` | 256 | Preferred ConvRot Hadamard group size. |
| `--keep_sensitive` | 0 | Revert the top K highest-impact layers to their original dtype; requires `--impact` when >0; 0 = complete all-INT8 pack. |
| `--impact` | none | Impact json from `moss/diag_impact_v2.py`. |

### 7.3 The w8a8 source guard and a non-w8a8 json

When `--keep_sensitive K > 0`:

- `--impact` is mandatory: without it the converter raises
  `ValueError("v1.2 keep_sensitive requires --impact <impact json from moss/diag_impact_v2.py> …")`;
  a missing file raises `FileNotFoundError`.
- The json's `perturbation` is read; a value other than `w8a8` (including a legacy v1.1 json that
  has no such field, which reads as `"weight_only"`) produces the `WARN` printed above and the run
  **continues** using its `impacts` map. This is deliberate for CLI users who want to compare
  arms; the v1.2 results reported as v1.2 must come from a `perturbation: "w8a8"` json.
- `keep_sensitive` larger than the ranked pool clamps (prints `WARN: only N of K requested layers
  had an impact entry`). `--impact` given with `--keep_sensitive 0` prints `nothing is protected`.

### 7.4 The conversion loop and the Card 1 pending list

Unchanged from v1.1 (§7.4 of the v1.1 guide): the loop walks the input state dict; DiT weights
(`float16`/`bfloat16`, under the detected prefix, 2-D or 4-D) are quantized; the 2-D path with a
valid group size applies `build_hadamard(gs, float32)` → `rotate_weight` → `pack_channelwise`
and stamps `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":gs}`; the 4-D path is
the Conv2d variant; otherwise plain INT8 tensorwise/per-channel. Non-DiT weights and non-candidate
dtypes are copied unchanged. `weight_dq = q.float() * scale` feeds the Card 1
`compute_int8_bias_delta` when `--bias_correction` is on; `bias_corr_pending[mk] = -delta` is
consumed later and **popped** for every layer that is reverted.

### 7.5 The reverse protection step

Unchanged from v1.1 (§7.5 of that guide): `ranked` = converted layers with an `impacts` entry,
sorted by `impacts[short_name]` descending; `n_ks = min(keep_sensitive, len(ranked))`;
`for mk, val in ranked[:n_ks]: _revert_to_original(mk + ".weight", val, "keep_sensitive")`.
`_revert_to_original` (line 1081) assigns `new_state_dict[rk] = state_dict[rk]` (the original
in-memory source tensor), deletes `weight_scale` and `comfy_quant` if present, pops the metadata
entry in all key spellings, and drops `bias_corr_pending[mk]`. The printout for each reverted
layer is `  [keep_sensitive] <key>  impact=<value>  dtype=<dtype>`; the closing summary lines
include `keep_sensitive reverted to original dtype: <n>` and `Reverse protect keep_sensitive: <K>`.
The v1.2 source-report block of §7.3 is printed before these lines.

### 7.6 Output metadata and closing prints

The saved metadata is exactly

```json
{"_quantization_metadata": "{\"format_version\": \"1.0\", \"layers\": { ... }}"}
```

(`metadata = {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers":
quant_meta_layers})}`, line 1185). `layers` holds `quant_meta_layers` (short module key → quant
config) for the remaining INT8 layers only; reverted layers have no entry. `format_version` stays
`"1.0"` in v1.2 — it is the compatibility stamp of the on-disk layout, which is unchanged
(§8.1). No other metadata field is added by the converter in this pipeline (`source`, `counts`,
`preset`, `moss_recipe` and similar keys belong to a different tool's metadata and are **not**
written here).

Closing prints (lines 1196–1219):

```
Saving to: <output>
Converted layers: <converted_count>, Kept (other): <skipped_count>
BF16 keep (non-diffusion): <bf16_keep>
keep_sensitive reverted to original dtype: <sensitivity_reverted>      # only when > 0
Per-channel INT8 (Card 3 plain packs): <per_channel_int8>
Bias correction (Card 1): <bias_correction>
  Bias-corrected INT8 layers: <bias_corr_applied>                      # when bias_correction
Reverse protect keep_sensitive: <keep_sensitive>
  Ranking: W8A8 trajectory impact (moss/diag_impact_v2.py impacts json, descending = highest impact first)   # when use_keep_sensitive
ConvRot FULL (Linear+Conv2d): <enable_convrot>
  ConvRot Linear: <n>, ConvRot Conv2d: <n>, plain INT8 (no eligible group size): <n>
```

`Converted layers` is `converted_count` **after** the decrements of the reversion: a one-pass run
with 185 candidates and `--keep_sensitive K` prints `Converted layers: 185 − K`. `Kept (other)`
(`skipped_count`) counts the keys failing `is_dit_weight` (not under the prefix, not `.weight`, ndim
not in `{2,4}`, or dtype not `float16`/`bfloat16` — and float32 `.weight` under the prefix is counted
under `bf16_keep` instead, lines 985–994, not `skipped_count`); on the reference geometry this is
the 177 one-dimensional norms plus the 16 biases. `BF16 keep (non-diffusion)` (`bf16_keep`) counts the keys
matched by `_is_non_diffusion_key` plus any `float32` `.weight` of 2 or 4 dimensions under the
prefix. `ConvRot Linear` counts the layers stamped with a group size; `plain INT8` counts the
modules that fell to the plain branch.

### 7.7 Synthetic exercise

The v1.1 synthetic exercise of the one-pass form (v1.1 guide §7.7: a small synthetic checkpoint,
`--keep_sensitive 2 --impact <json>` reverts the two highest-impact layers, counts match, metadata
shrinks) applies verbatim to v1.2 because that code path is unchanged; the impact json's
`perturbation` field only decides whether the W8A8 source notice is printed. Not re-run in this
document.

### 7.8 The ComfyUI node wrapper

`comfyui_nodes/hswq_sd15_quantize.py`'s `HSWQQuantize` with `model_type = "MOSS-Image"` calls
`moss/hswq_convrot_int8_moss_v1.2.py` as a child process (`--model`, `--output`, `--group_size`,
`--keep_sensitive`, `--impact` when K>0). Before running it:

- reads the impact json and **raises** `ValueError` if `perturbation != "w8a8"` (this is the
  node-side guard that the CLI only warns about);
- if `run_benchmark` is true, requires the connected `clip` input to resolve to a CLIP checkpoint
  path (from the CLIP object's `patcher.cached_patcher_init`) and runs
  `benchmark/moss_int8_traj_compare.py … --fp16 <base> --int8 <out> --clip_path <resolved>
  --comfy_path <repo>/ComfyUI-master`;
- `k_layers` maps to `--keep_sensitive`; `moss_clip_path` does not exist — the CLIP path comes
  from the connected `clip` input.

`comfyui_nodes/hswq_sdxl_diag_impact.py`'s `HSWQDiagImpact` with `model_type = "MOSS-Image"` runs
`moss/diag_impact_v2.py` as a child process with `--clip_path` resolved from the connected `clip`
input, `--perturbation w8a8` fixed, and the node's steps/seed/width/height/cfg/sampler/scheduler/
prompt/negative/group_size passed through. SD1.5 and SDXL branches are untouched.

---

## 8. Compatibility, pack layout and the runtime load path

### 8.1 Pack layout produced by v1.2

Identical to v1.1 (the layout is not version-specific): for an INT8 layer key `K` (for example
`model.diffusion_model.layers.0.proj.qkv`):

| Tensor key | dtype | Content |
|---|---|---|
| `K.weight` | `int8` | The quantized weight: the rotated ConvRot Linear weight `q` (per-out-channel symmetric codes) for ConvRot layers, or the tensorwise codes for the plain branch. |
| `K.weight_scale` | `float32` | The per-out-channel scale, shape `[O, 1]` for a 2-D Linear (or `[O, 1, 1, 1]` for a 4-D Conv2d); plain tensorwise scale is a scalar tensor. |
| `K.comfy_quant` | `uint8` | The serialized quant stamp: the UTF-8 bytes of the compact JSON config (`separators=(",", ":")`), stored as a 1-D uint8 tensor by `_encode_comfy_quant`. |
| `K.bias` (if the layer has one) | original dtype (`bfloat16` or `float16`) | Bias (carrying a Card 1 delta if `--bias_correction` was on). |
| `K.weight` for a **reverted** layer | original dtype (`bfloat16`/`float16`) | The untouched source tensor; **no** `K.weight_scale`, **no** `K.comfy_quant`, **no** metadata entry. |

The ConvRot stamp JSON is exactly

```
{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}
```

(67 bytes for `256`; 66 bytes for `64`), and a plain non-ConvRot layer's stamp is
`{"format":"int8_tensorwise"}`. The file-level metadata is a single string entry

```json
{"_quantization_metadata": "{\"format_version\": \"1.0\", \"layers\": {\"layers.0.proj.qkv\": {\"format\": \"int8_tensorwise\", \"convrot\": true, \"convrot_groupsize\": 256}, ...}}"}
```

`format_version` is `"1.0"` in v1.2 (on-disk layout unchanged). The `layers` map's keys are short
module names (prefix and `.weight` removed, `_meta_base_key`); the values are the same config
dicts stamped into the tensors. v1.2 adds no tensor, field or format; v1.1 and v1.2 packs are
indistinguishable by layout — the difference is which layers the K selection moved back to
original dtype. **Metadata keys under the two build paths**: the **one-pass converter** writes only
`_quantization_metadata` (line 1185). `gen_reverse_int8.py` (unchanged) **copies all metadata keys of
its input pack** (`raw_meta`) and only rewrites `_quantization_metadata` — so if the input all-INT8
pack was written by the converter, the two paths produce the same single metadata key; if an input
pack written by another tool (with extra metadata keys) is used as `<src>`, those keys are carried
through by the builder.

### 8.2 What the runtime reads

(Unchanged from v1.1; the v1.1 guide §8.2 records the full reading of the reference runtime.)

- **Detection**: the pack's base is detected as the MOSS-Image family by the pair
  `shared_block_modulation.weight` + `layers.0.proj.ffn_up_gate.weight`; the geometry is read by
  `detect_moss_dit_config` and must equal the checkpoint's own shapes. The impact tool runs the
  same signature test first (§5.2).
- **INT8 layer load**: the loader pops `comfy_quant`, decodes the compact JSON, takes `format`
  (`int8_tensorwise`), requires `weight_scale` and, when `convrot: true`, records `convrot` and
  `convrot_groupsize` on the weight parameters. The `int8` weight and `float32` `weight_scale` are
  held as one `QuantizedTensor` (`TensorWiseINT8Layout`).
- **Forward is `int8_linear` with the ConvRot flag**: the linear forward passes `convrot` and
  `convrot_groupsize` to `comfy_kitchen`'s `int8_linear`. For a ConvRot layer that function
  rotates the activation group-wise ($x' = xH_g$), quantizes it row-wise to INT8, runs an int8 ×
  int8 GEMM against the stored codes and applies the row scales and the per-channel weight scale.
  **This is exactly the operator the v1.2 probe calls** (§2.4); the v1.2 probe is the runtime
  layer, not a float proxy.
- **A reverted layer is loaded as an ordinary weight**: no `comfy_quant` → plain float linear, no
  activation rotation. Reversion therefore removes weight, scale and stamp together.
- **Gate patch note (measured in code)**: `benchmark/moss_int8_traj_compare.py` calls its own
  `apply_int8_patches()` (lines 241–249) before loading a pack, which adds `benchmark/` to
  `sys.path`, imports `comfy.ops`, and **only imports** `apply_comfy_quant_int8_patches` from
  `benchmark/int8/comfy_quant_int8.py` (`from int8.comfy_quant_int8 import apply_comfy_quant_int8_patches`,
  plus `import int8.comfy_quant_int8 as _cq_int8`) **without calling it**. No ComfyUI-int8 patch
  function is applied by the gate script; the gate runs through ComfyUI's own handling of the
  pack's `int8_tensorwise` stamp (the same arrangement recorded in the v1.0 guide §9.5). The
  impact tool likewise applies no patch: it calls the installed `torch.ops.comfy_kitchen.int8_linear`
  directly. Whether the installed runtime itself carries any loader-side patches in a production
  ComfyUI process (loader add-ons) is an environment property; the v1.2 CLI tools run outside ComfyUI.
  Pack numbers must be reproduced through the gate script itself (§9).

### 8.3 Verification matrix for a freshly built v1.2 pack

Same as the v1.1 matrix (v1.1 guide §8.3): candidate count 185; `.weight` keys 362 = 185 2-D + 177
1-D; INT8 layers `185 − K`; `int8 weight` = `weight_scale` = `comfy_quant` =
`_quantization_metadata.layers` entry count; every stamp decodes to `format: int8_tensorwise` and
(for ConvRot) `convrot: true` with `convrot_groupsize` equal to the divisor rule; plain branch 0 on
this geometry; scale shape `[O, 1]` float32; reverted layer `.weight` equals the base tensor and
has no scale/stamp/metadata; `format_version: "1.0"`.

New in v1.2: the **impact json** that drove the selection must carry `"perturbation": "w8a8"` and
`"act_dtype"` to be a v1.2 ranking. A pack built from a `weight_only` json (CLI prints a WARN) is a
v1.1-equivalent arm, not a v1.2 arm.

---

## 9. The trajectory gate

### 9.1 What is compared

`benchmark/moss_int8_traj_compare.py` runs, for each seed, a trajectory on the FP16 base and one on
the candidate pack through the production sampler (`comfy.sample.sample`) on the same fixed latent
and the same noise, recording the latent of every step, and compares the two per-step sequences.
It is the same mechanism as the impact tool's `run_trajectory` (§5.4) — fixed `latent0`,
`prepare_noise(latent0, seed, None)`, the same callback, `euler` / `simple` — with the pack's
trajectory in place of the probe's. It also records the model's `denoised` prediction of each
step; the verdicts use only the latent.

Records are those of §2.7: with `--steps T` the callback fires $T$ times and record $t$
($0 \le t \le T-1$) is the latent entering step $t$. For a seed $s$:

$$\cos_t = \frac{\langle r_t^{\text{FP16}}, r_t^{\text{pack}}\rangle}{\lVert r_t^{\text{FP16}}\rVert\,\lVert r_t^{\text{pack}}\rVert}, \qquad
\mathrm{final\text{-}cos} = \cos_{T-1}, \qquad
\mathrm{final\text{-}mse} = \frac{\lVert r_{T-1}^{\text{FP16}} - r_{T-1}^{\text{pack}}\rVert^2}{\lVert r_{T-1}^{\text{FP16}}\rVert^2}$$

$$\mathrm{max\_step\_drop} = \max_{1 \le t \le T-1}\big(\cos_{t-1} - \cos_t\big)$$

The script's "final" latent is `xs[-1]`, the last record: the input of the last step, which is also
the output of step $T-2$; the sampler's returned tensor is not compared. `@step N` is the record
index ($t$) at which the largest step-to-step decrease ends, counted from 0 (a 25-step run's
`@step 24` is the decrease from record 23 to record 24). Record 0 is the common starting latent
(cos = 1).

### 9.2 Verdicts and the gate line

| Label | Rule |
|---|---|
| **same-image** | final cosine $\ge 0.98$ and no step crossed the drop threshold. |
| **bifurcated @step N** | one step's cosine drops by more than `0.05` at step N. |
| **drifted (different image)** | anything else. |
| **PASS** | `mean final cosine >= 0.95` **and** `0/25 bifurcated` (default 25-seed list). Printed line: `GATE: mean >= 0.95 AND 0/{n} bifurcated -> PASS` or `-> FAIL`. |

### 9.3 Default settings and the seed list

`--steps 25`, `--width 1024`, `--height 1024`, `--cfg 1.0`, `--sampler euler`, `--scheduler simple`,
`--prompt "masterpiece, best quality, 1girl, solo, standing, simple background"`, `--negative ""`,
and `--seeds` defaults to the canonical 25:

```
42,137,849,2024,7391,18429,53082,149206,382715,826401,1938502,4710928,
8391642,15820493,36192847,71058294,128491703,285039184,491730285,762019483,
938174026,1409285713,2683910547,3851729406,4195820371
```

A gate verdict is reported only together with the seed list it was measured on. The MOSS benchmark's
recorded list is a different 25-seed list (v1.1 guide §9.3; `benchmark result/score_moss_int8.txt`),
and the v1.2 arm must state which list it used.

### 9.4 What the gate does and does not establish

- It establishes whether the pack's sampler trajectory stays on the base's trajectory under the
  gate's own fixed seeds and settings. Deterministic latent comparison.
- **It is not a picture-quality measurement.** Identical noise pictures correlate at 0.99; a high
  cosine cannot certify an image. Picture judgement is by decoding and looking.
- The gate uses the **final** cosine for its mean/PASS rule and the per-step drop for the
  bifurcation verdict; the per-step average is the impact metric of §2.7.

---

## 10. Measured results

### 10.1 The recorded v1.1 arm and its baseline

The recorded v1.1 point is the arm **`OneObsession_BASE_v2 1off r100`** (K = 100) against
**native ConvRot INT8** (all-INT8, K = 0), as recorded in the v1.1 guide §10.1 (25-seed run on the
recorded list; the benchmark md §2.8 now records the v1.2 r80 arm of §10.2):

| Arm | mean final-cos | min final-cos (seed) | max final-cos (seed) | mean final-mse | same-image | drifted | bifurcated | GATE line | avg wall/seed |
|---|---|---|---|---|---|---|---|---|---|
| **HSWQ v1.1 r100** (K=100) | **0.95108** | **0.74043** (9999999) | **0.99605** (204858291) | **0.097951** | 5/25 | 19/25 | 1/25 (9999999 @step 24) | `GATE: mean >= 0.95 AND 0/25 bifurcated -> FAIL` | FP16 15.67 s → INT8 11.68 s (+25.4%) |
| **native ConvRot INT8** (K=0) | **0.90663** | **0.62502** (204858291) | **0.99278** (67391024) | **0.186134** | 4/25 | 17/25 | 4/25 (@step 24: 5928104, 7182818, 9999999, 204858291) | `GATE: mean >= 0.95 AND 0/25 bifurcated -> FAIL` | FP16 15.68 s → INT8 6.82 s (+56.5%) |

Both arms FAIL the gate as printed: r100's mean 0.95108 clears 0.95 by 0.00108 but seed 9999999
bifurcates (final 0.74043); native fails mean and has 4 bifurcated seeds. The r100 pack is
`OneObsession_BASE_v2_hswq_1off_r100.safetensors`, **7,835,645,062 B**, 85 INT8 + 100 reverted
(90 bf16 + 10 fp16); an all-INT8 pack of the same geometry is 5,088,552,570 B, so r100 is
2,747,092,492 B (54.0%) larger.

### 10.2 The recorded v1.2 arms

`benchmark result/benchmark_moss_int8.md` records two v1.2 arms — §2.8 `OneObsession_BASE_v2 1off
r80` and §2.9 `Dirty-MossV3 1off r30` — each a 25-seed run on the recorded seed list:

| Arm | K | mean final-cos | min final-cos (seed) | max final-cos (seed) | mean final-mse | same-image | drifted | bifurcated | GATE line | avg wall/seed |
|---|---|---|---|---|---|---|---|---|---|---|
| **HSWQ v1.2 r80** (OneObsession_BASE_v2) | 80 | **0.95377** | **0.73271** (9999999) | **0.99717** (204858291) | **0.092281** | 12/25 | 12/25 | 1/25 (9999999 @step 24) | `GATE: mean >= 0.95 AND 0/25 bifurcated -> FAIL` | FP16 15.65 s → INT8 10.43 s (+33.4%) |
| **HSWQ v1.2 r30** (Dirty-MossV3) | 30 | **0.96653** | **0.89580** (14285714) | **0.99881** (8888) | **0.067038** | 14/25 | 11/25 | 0/25 | `GATE: mean >= 0.95 AND 0/25 bifurcated -> PASS` | FP16 15.66 s → INT8 8.05 s (+48.6%) |
| native (OneObsession_BASE_v2) | 0 | 0.90663 | 0.62502 (204858291) | 0.99278 (67391024) | 0.186134 | 4/25 | 17/25 | 4/25 (@step 24: 5928104, 7182818, 9999999, 204858291) | `GATE: mean >= 0.95 AND 0/25 bifurcated -> FAIL` | FP16 15.65 s → INT8 6.82 s (+56.5%) |
| native (Dirty-MossV3) | 0 | 0.95725 | 0.79068 (83910294) | 0.99797 (45678) | 0.085162 | 12/25 | 13/25 | 0/25 | `GATE: mean >= 0.95 AND 0/25 bifurcated -> PASS` | FP16 15.66 s → INT8 6.73 s (+57.0%) |

- Per-seed winners: r80 is ahead on 20 of 25 seeds (native 5), r30 on 15 of 25 (native 10); no
  mixed seed in either pair.
- The v1.2 r80 arm clears the 0.95 mean line at K = 80 on `OneObsession_BASE_v2`, where the
  recorded v1.1 arm is K = 100 (§10.1); its printed gate line is FAIL because one seed (9999999)
  bifurcates (max-step-drop 0.0645 at step 24).
- The recorded v1.2 gate PASS is the `Dirty-MossV3` r30 arm (K = 30): mean 0.96653, 0/25
  bifurcated.
- Size consequence: relative to K = 100, each 1 fewer protected layer removes one §11.2 term from
  the file. On the r100 pack the measured protection cost is 2,747,127,252 B payload
  ($= 2{,}750{,}152{,}704 - 4\times 754{,}688 - 6{,}700$, §11.4 of the v1.1 guide) over 100 layers
  — an average of **27.47 MB per protected layer** on this checkpoint, so a K=80 pack is about
  20 protected layers (≈ 0.55 GB) smaller than r100. These are average-based estimates; no v1.2
  pack size is recorded (the score log names no pack file for these arms).

### 10.3 Synthetic-checkpoint mechanics tests

- Same as v1.1 for the conversion/protection/reversion code paths (v1.1 guide §10.3): those code
  paths are byte-identical in v1.2; only the json-source notice (WARN/info line) was added.
- The v1.2 apparatus checks of §5.8 (weight-quantizer parity, operator/QuantizedTensor equality,
  dtype codes, non-zero perturbation) are synthetic-tensor facts.

### 10.4 What is not recorded here

- **No multi-K scan curve for v1.2 is recorded.** §10.2 records one arm per checkpoint
  (`OneObsession_BASE_v2` r80, `Dirty-MossV3` r30), not a K curve.
- **No impact json for the recorded arms** is in the repository.
- **No v1.2 `weight_only` vs `w8a8` comparison table** is recorded here.
- **No pack size for a v1.2 arm** is recorded (the score log names no pack file for these arms).

---

## 11. Pack size arithmetic (measured; independent of the impact mode)

The pack layout is unchanged from v1.1, so the byte arithmetic of the v1.1 guide §11 applies
verbatim. Summary of the measured facts:

- Reference pack (153 INT8 + 32 protected), **5,657,523,266 B**, 684 tensors; header 100,912 B,
  prefix 8 B, payload 5,657,422,346 B; the component sums are exact (0 B difference).
- Per protected Linear layer: $\Delta(K_{\text{in}}, O) = O K_{\text{in}} - 4O - s_{\text{stamp}}$,
  with $s_{\text{stamp}} = 67$ B for group size 256 (66 B for 64). For example on the reference
  geometry: `qkv` 28,274,621 B, `o` 9,424,829 B, `ffn_up_gate` 50,266,045 B, `ffn_down` 25,153,469 B
  added per protected layer.
- All-INT8 (185 INT8): weights 5,081,923,584 B + scales 5,734,912 B + stamps 12,394 B + norms
  569,344 B + biases 200,704 B; all-INT8 file measured 5,088,552,570 B (difference from payload is
  the header/metadata).
- r100 (85 INT8 + 100 reverted, 548 tensors): **7,835,645,062 B**; payload 7,835,568,190 B (header
  76,864 B + prefix 8 B), columns sum with 0 B difference. Protection adds 2,747,127,252 B over
  the all-INT8 payload (2,747,092,492 B over the all-INT8 **file**; the difference is the header
  size difference).

For a v1.2 pack with K protected layers the same formula applies: `185 − K` INT8 layers, and the
file grows monotonically with K by the per-layer terms above. Fingerprint of any specific K pack
must be measured on that file.

---

## 12. Choosing K

### 12.1 What K means

K is the number of highest-impact layers taken out of INT8 by the reverse step: the saved pack has
`185 − K` INT8 layers (for `K ≤ 185`) and its size grows monotonically with K by the §11.2 terms.
In converter terms, `--keep_sensitive K` with `--impact <json>`; in the two-stage flow the
positional `k` of `gen_reverse_int8.py`. K is a property of the checkpoint and its measured
ranking — not a method constant.

### 12.2 The measured state and the boundary of what can be said

- The recorded v1.1 point is K = 100 on `OneObsession_BASE_v2 1off` — a FAIL (§10.1: mean 0.95108,
  one bifurcated seed). The recorded v1.2 arms are K = 80 on `OneObsession_BASE_v2` (mean 0.95377,
  one bifurcated seed, gate FAIL) and K = 30 on `Dirty-MossV3` (mean 0.96653, 0/25 bifurcated,
  gate PASS) (§10.2).
- A new K is chosen by measurement, bottom-up. Pack size grows with K, so the smallest K whose
  gate line reads PASS is the smallest passing pack. The procedure: from the same `impact.json`
  and the same all-INT8 pack, build K packs from small K to large, run the gate on each, take the
  smallest K whose printed `GATE: … -> PASS` line appears (mean final cosine ≥ 0.95 **and**
  0/n bifurcated); record the whole scanned curve (K, size, mean, min, MSE, bifurcated, gate
  line) rather than a single chosen point.
- The scan is cheap in the ranking dimension: the impact json is computed once (§5), the all-INT8
  pack once (§7), and each K is a `gen_reverse_int8.py` run over the same files. It is expensive
  in gate time (25 seeds × 25 steps per arm), which is the actual cost of the curve.
- Every checkpoint needs its own impact json and its own scan. Reusing a ranking measured on a
  different checkpoint — even one with the same architecture — is not a measurement of this
  checkpoint's sensitivity (§13).

### 12.3 The K arithmetic in the converter and the builder

- **Converter one-pass**: `n_ks = min(keep_sensitive, len(ranked))`, where `ranked` is the
  converted-layer pool intersected with `impacts`. `keep_sensitive` larger than the pool reverts
  the whole pool and prints `WARN: only {n_ks} of {keep_sensitive} requested layers had an impact
  entry`. `--keep_sensitive 0` never reads the ranking (an `--impact` given with 0 prints
  `nothing is protected` and the pack is all-INT8).
- **Reverse builder**: `ranked[:k]` iterates the json's descending `impacts` (not the converter's
  pool); entries whose source `weight` is not `int8` or whose base weight cannot be found are
  skipped and counted; `k = 0` refuses to save; `k` above the ranked count reverts all.
- **`K ≤ 185`** is the meaningful range on this geometry: beyond 185 the pool is exhausted.

---

## 13. Forbidden mistakes and operational contracts

The v1.1 list (§13 of the v1.1 guide) applies in full; the v1.2-specific additions and changes are:

1. **Never feed the v1.2 converter or node a `weight_only` impact json and call the result v1.2.**
   The json's `perturbation` says which operator produced the ranking; v1.2 numbers require
   `perturbation: "w8a8"`. The CLI prints a WARN for a non-w8a8 json; the node wrapper raises. A
   `weight_only` json is a v1.1 replica arm.
2. **Never write an `rN` result from a ranking other than the `rN` definition's.** The benchmark
   md `rN` label is the HSWQ trajectory-impact reverse with K = N: the `moss/diag_impact_v2.py`
   (W8A8) ranking reverted by `moss/gen_reverse_int8.py` / the
   `moss/hswq_convrot_int8_moss_v1.2.py` converter. A `weight_only` json's ranking is a v1.1
   replica arm, not an `rN` result.
3. **Never compare v1.2 impact values with v1.1 impact values on the same layer as if they were
   the same quantity.** The v1.2 perturbation includes $\delta R^\top$ and $\delta\varepsilon^\top$
   (§2.3); the numbers are not interchangeable; only each ranking's order is the selection.
4. **Never reuse an impact json across checkpoints.** §12.2 (also v1.1 §13.1).
5. **Never present the v1.2 `layer_forward_calls` count as a quality measure.** It is a guard: a
   zero means the hook never fired and the layer was skipped.
6. **Never claim a v1.2 gate PASS without the printed `GATE:` line, the seed list, and the per-seed
   table.** §10.2 records the two v1.2 arms with their printed gate lines (r80 FAIL, r30 PASS).
7. **Never alter `_runtime_kernels`/`build_w8a8_quant_state` to substitute a re-implemented
   quantizer for `comfy_kitchen`'s.** The equality of §2.5 is measured for the runtime functions;
   a re-implementation is a different probe.
8. **Never compare v1.2 with a weight-only `--perturbation` arm without saying so.** The switch
   exists to reproduce v1.1; a mixed comparison must label the mode.
9. **Never round or cast the W8A8 operator's weight to the storage dtype before the op** — that is
   the v1.1 injection's rounding (§2.6). The op takes int8 `qdata` and `float32` `qscale`.
10. **Never call the v1.2 probe "approximate" in the way v1.1 was.** The *operator* is exact for the
    probed layer; the approximations are single-layer probing, pristine states, mean-vs-tail and
    sampling (§2.10).
11. **Never treat the probe's activation quantization as an extra option.** In `w8a8` mode the
    activation is rotated and quantized inside the op; there is no separate switch for it.
12. **Never use `--act_dtype` to change the model's activations.** It selects the op's
    output-dtype code (and the verification input dtype); on this family it must stay `bf16` for a
    measurement comparable with the gate.

(The general contracts are not repeated: no reuse across checkpoints, no ascending selection, no
orphan scale/stamp, no edited runtime, one job at a time, no picture claim from cosines, etc. —
v1.1 guide §13 items 1–21 remain in force.)

---

## 14. Key formulas and function map

### 14.1 Formula-to-code table

| Formula | Expression | Code |
|---|---|---|
| Hadamard | $H_{4^k}=h_4^{\otimes k}$, $H \leftarrow H/\sqrt{n}$ | `build_hadamard` — `diag_impact_v2.py:279`; `hswq_convrot_int8_moss_v1.2.py:196` |
| Group size | first of preferred, preferred/4, … ≥ 4 that is a power of 4 and divides $n$ | `convrot_group_size_for_features` — `diag_impact_v2.py:267`; `v1.2.py:229` |
| Weight rotation | $R = W H_g^\top$ group-wise | `rotate_weight` — `diag_impact_v2.py:301`; `v1.2.py:243` (Conv2d `:259`) |
| Activation rotation (runtime) | $z = xH_g$ | `comfy_kitchen` `_rotate_activation` inside `int8_linear` (called by the probe, not re-implemented) |
| Activation quantizer (runtime) | $s_x=\max(\max_k\lvert z\rvert,10^{-30})/127$, $q=\operatorname{round}(z/s_x)$ clamped to int8 | `comfy_kitchen` `quantize_int8_rowwise` inside `int8_linear` |
| Weight quantizer (probe) | rotate $W$ ($W H_g^\top$), per-output-channel INT8 | `quantize_int8_convrot_weight` — called at `diag_impact_v2.py:381` |
| Probe weight state | `qdata` int8 $[O,K]$, `qscale` fp32 $[O,1]$, `qt_w` QuantizedTensor | `build_w8a8_quant_state` — `diag_impact_v2.py:377` |
| Probe operator | `torch.ops.comfy_kitchen.int8_linear(x2, qdata, qscale, b, code, True, gs)` | `diag_impact_v2.py:425` (hook), `:400–403` (verify) |
| Probe-vs-loader equivalence | maximum absolute difference between the `int8_linear` call and `F.linear(x, qt_w, b)` is 0.0; otherwise raise | `verify_w8a8_probe_matches_runtime_linear` — `diag_impact_v2.py:392` |
| Dtype code | float32→0, float16→1, bfloat16→2 | `_dtype_code` — `diag_impact_v2.py:373` |
| Perturbed layer call | hook: reshape input to 2-D, op, reshape back, cast to `result.dtype` | `run_trajectory_w8a8_probe` — `diag_impact_v2.py:410`, hook `:420–426` |
| v1.1 replica | `convrot_int8_quant_error` weight swap | `--perturbation weight_only` — `diag_impact_v2.py:757–775`; function `:321` |
| Relative MSE | $\mathrm{relMSE}(a,b)=\sum(a-b)^2/\sum b^2$ | `rel_mse` — `diag_impact_v2.py:526` |
| Per-layer impact | mean over $T$ records and over seeds of relMSE | `diag_impact_v2.py:750` (mean); `:776–777` (store) |
| Aggregate stats | population std, max, p95 index round(0.95(n−1)) | `diag_impact_v2.py:810–822`; `_p95` `:805–807` |
| Rank per seed | ascending position (1 = safest) for complete layers | `diag_impact_v2.py:824–828` |
| Spearman | Pearson of average ranks | `_rank_average` `:780–792`; `_spearman` `:794–803`; pairs `:830–845` |
| Reverse selection | descending impact, first K | `v1.2.py:1126` (sort); `gen_reverse_int8.py:85–89`, `:113` |
| Revert (one-pass) | `new_state_dict[rk] = state_dict[rk]`, delete scale/stamp, pop metadata, drop pending delta | `v1.2.py:1081–1097` |
| Revert (builder) | `sd[wk] = base.get_tensor(wk_base)`, delete scale/stamp, pop metadata, restore bias | `gen_reverse_int8.py:131–145` |
| W8A8 source report | `perturbation` read from the json; WARN if not `w8a8` | `v1.2.py:1129–1140` |
| Metadata | `{"format_version": "1.0", "layers": quant_meta_layers}` | `v1.2.py:1185–1189` |
| Gate | mean final cos ≥ 0.95 and 0/n bifurcated | `benchmark/moss_int8_traj_compare.py:502–546` |

### 14.2 Function map — `moss/diag_impact_v2.py` (876 lines)

| Line | Symbol | Role |
|---|---|---|
| 39 | `_vram` | Optional CUDA memory line (`_vram` printed after load/pristine/measurement when available). |
| 54 | `_resolve_impact_out` | Default output path rule (`<repo>/impact/impact_<stem>.json` / bare name / path). |
| 68, 74 | `_clear_argv_for_comfy`, `_restore_argv` | Hide this script's argv from Comfy's arg parser. |
| 78, 126 | `_install_torchaudio_stub`, `_install_comfy_aimdo_stub` | Optional-dependency stubs for importing Comfy. |
| 215, 256 | `setup_comfy`, `import_comfy` | Put the Comfy root on `sys.path`, import Comfy modules. |
| 267 | `convrot_group_size_for_features` | Divisor rule (§2.4 of the v1.1 guide). |
| 279 | `build_hadamard` | Order-4 Kronecker matrix, normalized, recomputed per call. |
| 301 | `rotate_weight` | $W H^\top$ per group, `float32` matrix on `w.device`. |
| 311 | `quantize_int8_channelwise` | Per-out-channel INT8 quantizer used by the `weight_only` path. |
| 321 | `convrot_int8_quant_error` | $W_q = dq_{\text{rot}} H_g$ for the `weight_only` path (`None` if no group / not 2-D). |
| 345 | `_unrotate` | $dq_{\text{rot}} H_g$ per group. |
| 362 | `_runtime_kernels` | Lazy import of `comfy_kitchen.backends.eager.quantization`, `TensorWiseINT8Layout`, `comfy.quant_ops.QuantizedTensor`. |
| 373 | `_dtype_code` | `float32→0, float16→1, bfloat16→2`. |
| 377 | `build_w8a8_quant_state` | Weight state via `eq.quantize_int8_convrot_weight(w.float(), gs)`; returns `qdata, qscale, gs, qt_w`. |
| 392 | `verify_w8a8_probe_matches_runtime_linear` | Op vs `QuantizedTensor` `F.linear`: must be 0.0 or raise. |
| 410 | `run_trajectory_w8a8_probe` | Forward hook on one module → `int8_linear`; returns (records, calls). |
| 439 | `load_moss_clip_and_encode` | Qwen3.5-9B CLIP on CPU, encode, unload. |
| 484 | `make_latent` | Zero latent `[1,128,H/16,W/16]` + fix channels. |
| 496 | `run_trajectory` | `comfy.sample.sample` with per-step callback records. |
| 517 | `_pack_key` | `model.diffusion_model.` key normalization for the json. |
| 526 | `rel_mse` | $\sum(a-b)^2/\sum b^2$ over `(batch,-1)`. |
| 536 | `verify_moss_signature` | Family signature test (fatal if missing). |
| 564 | `parse_args` | CLI incl. `--act_dtype` (`:589`) and `--perturbation` (`:591`). |
| 596 | `main` | Setup/load, target map, seed loop, probes, aggregation, json write. |

### 14.3 Function map — `moss/hswq_convrot_int8_moss_v1.2.py` (1356 lines)

| Line | Symbol | Role |
|---|---|---|
| 101 | `DualMonitor` | Per-layer activation moments (Card 1 calibration). |
| 176 | `compute_int8_bias_delta` | Card 1 bias delta $(W_q-W)\mu_x$. |
| 196 | `build_hadamard` | Local Hadamard (same construction). |
| 229 | `convrot_group_size_for_features` | Divisor rule. |
| 243, 259 | `rotate_weight`, `rotate_weight_conv2d` | Weight rotation (2-D / 4-D). |
| 278 | `_encode_comfy_quant` | Compact JSON bytes → uint8 tensor stamp. |
| 315, 324 | `pack_tensorwise`, `pack_channelwise` | INT8 packers (plain / per-out-channel). |
| 491 | `detect_moss_dit_config` | MOSS-Image geometry from tensor shapes. |
| 615 | `load_moss_from_safetensors` | Load the DiT with the family's Comfy modules. |
| 689 | `run_card1_calib` | DualMonitor calibration. |
| 843 | `convert_to_int8` | The conversion loop (843–1218), incl. keep_sensitive block (1101–1160). |
| 1081 | `_revert_to_original` (nested) | Restore source tensor; delete scale/stamp; pop metadata; drop pending delta. |
| 1129–1140 | W8A8 source report | Reads `perturbation`, `act_dtype`; WARN if not `w8a8`. |
| 1185 | metadata | `{"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": quant_meta_layers})}`. |
| 1219 | `main` | CLI parser and call into `convert_to_int8`. |
| 1219–1356 | CLI | `--model/--input`, `--output`, `--keep_sensitive`, `--impact`, etc. |

### 14.4 Unchanged v1.1 components referenced

| Component | Location |
|---|---|
| Gate | `benchmark/moss_int8_traj_compare.py` (same as v1.1; §9) |
| Reverse builder | `moss/gen_reverse_int8.py` (174 lines; §6) |
| Node wrapper (quantize) | `comfyui_nodes/hswq_sd15_quantize.py` — `HSWQQuantize` MOSS-Image branch (`_quantize_moss_image`) |
| Node wrapper (diag) | `comfyui_nodes/hswq_sdxl_diag_impact.py` — `HSWQDiagImpact` MOSS-Image branch (`_measure_moss_image`) |

---

## 15. Reproduction checklist

1. **Base & CLIP.** `BASE` = the FP16/BF16 MOSS-Image DiT safetensors; `CLIP` = Qwen3.5-9B
   (CLIPType.MOSS_IMAGE) safetensors; `COMFY` = a ComfyUI root (default `<repo>/ComfyUI-master`).
2. **Measure the W8A8 impact.**
   ```
   python moss/diag_impact_v2.py "$BASE" "$IMPACT" --clip_path "$CLIP" --comfy_path "$COMFY" \
       --steps 25 --seed 42 --width 1024 --height 1024 --cfg 1.0 \
       --sampler euler --scheduler simple --groupsize 256 --perturbation w8a8
   ```
   Confirm the log lines: target count, per-target progress, `saved <IMPACT>`, `DONE`. Confirm
   the json has `"perturbation": "w8a8"`, `"act_dtype": "bf16"`, and a non-empty `"impacts"`.
3. **Build the all-INT8 pack** (if using the builder flow):
   ```
   python moss/hswq_convrot_int8_moss_v1.2.py --model "$BASE" --output "$ALL_INT8" --keep_sensitive 0
   ```
   Or build the protected pack from the json in one pass:
   ```
   python moss/hswq_convrot_int8_moss_v1.2.py --model "$BASE" --output "$OUT" \
       --group_size 256 --keep_sensitive "$K" --impact "$IMPACT"
   ```
   Confirm `impact source: perturbation=w8a8 (weight+activation INT8), act_dtype=bf16`,
   `Converted layers: 185 − K`, `keep_sensitive reverted to original dtype: K`.
4. **Reverse builder alternative**: `gen_reverse_int8.py K out.safetensors all_int8.safetensors
   impact.json --fp16 BASE` (only the `impacts` map is read; the `perturbation` field is not
   checked there — a v1.2 json works unchanged).
5. **Gate.**
   ```
   python benchmark/moss_int8_traj_compare.py --fp16 "$BASE" --int8 "$OUT" \
       --clip_path "$CLIP" --comfy_path "$COMFY"
   ```
   Read the `GATE:` line with the seed list (default: canonical 25). Record the per-seed table.
6. **Artifact checks** per §8.3 (counts, stamps, scales, metadata; reverted layers equal base
   tensors; `format_version: "1.0"`).
7. **Decode and look** at an image from the pack before calling it good; a gate cosine is not a
   picture check.
