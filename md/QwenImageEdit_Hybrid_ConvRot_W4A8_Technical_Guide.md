# Reverse-Method Hybrid ConvRot W4A8 (Qwen Image Edit) — Technical Guide

**Document version:** 1.1
**Date:** 2026-12-06
**Scope:** the Qwen Image Edit hybrid ConvRot W4A8 pipeline, as implemented by:

| Stage | Script / Module | Output |
|---|---|---|
| Complete ConvRot INT8 pack | `Qwen_Image/native_convert_int8_convrot_qwen.py` | every eligible Linear rotated and packed INT8, rotation stamped per layer |
| Per-layer trajectory impact | `Qwen_Image/diag_impact.py` | `impact/impact_<stem>.json` |
| Reverse hybrid pack builder | `Qwen_Image/gen_reverse_w4a8.py` | `<model>_hybrid_w<k>_convrot_w4a8.safetensors` |
| Direct W4A8 pack builder | `Qwen_Image/hswq_convrot_w4a8_qwen_v1.0.py` | every eligible Linear packed W4A8 under the fixed structure blacklist |
| Acceptance gate | `benchmark/qwen_image_edit_w4a8_traj_compare.py` | per-seed cosines, verdicts |
| Runtime | ComfyUI core | ComfyUI load of the pack |

This document is **Qwen Image Edit-specific**. The Flux1 counterpart is
[Reverse-Method Hybrid ConvRot W4A8 (Flux1) — Technical Guide](Flux1_Hybrid_ConvRot_W4A8_Technical_Guide.md),
the Z-Image reverse-method NVFP4 counterpart is
[Reverse-Method Hybrid ConvRot NVFP4 (Z Image) — Technical Guide](ZImage_Hybrid_ConvRot_NVFP4_Technical_Guide.md),
the SD1.5 forward top-$K$ counterpart is
[Diag Impact → Forward Top-K Hybrid Quantization (SD1.5, v1.1) — Technical Guide](Diag_Impact_SD1.5_v1.1_Technical_Guide.md),
the SDXL reverse hybrid counterpart is
[Diag → Reverse Hybrid Quantization (SDXL, v1.1) — Technical Guide](Diag_Reverse_SDXL_v1.1_Technical_Guide.md),
and the operating procedure is
[How to quantize Qwen Image Edit - Hybrid ConvRot W4A8](How%20to%20quantize%20Qwen%20Image%20Edit%20-%20Hybrid%20ConvRot%20W4A8.md).

**What this document contains and what it does not.** Every structural number below
(tensor counts, layer counts, shapes, sizes, calibration counts, key deltas) was measured on the
reference checkpoint in this repository's working environment and is stated as such. Every
formula in §2, §5, §6 and §7 is taken line by line from the scripts named in the table above —
the code is the definition, and this document derives what the code computes. **A 25-seed gate
result exists for this pipeline**: the `r600` hybrid (`Qwn-Image-Edit-abliterated`, bias correction
OFF) measured mean final cosine 0.98122 with 0/25 bifurcated against the native all-W4A8 pack's
0.90523 with 3/25, and §10 tabulates it.

---

## 1. What this pipeline is (one paragraph)

This pipeline builds a **4-bit hybrid** Qwen Image Edit DiT from a pack that is already
quantized: the input is the **ConvRot INT8 pack** (every converted layer rotated and packed INT8,
error near zero), and the builder moves the **r** lowest-impact layers to ConvRot W4A8 in ascending
order of measured trajectory impact**. The ordering comes from `diag_impact.py`, which replaces
one layer at a time with its **true ConvRot INT8 reconstruction in the original basis** and
records the per-step latent divergence of a full sampling trajectory; the score is the mean
relative MSE over the recorded steps. Every measurement substitutes one layer into the
**unquantized bfloat16 base** and leaves the other layers exact, so the recorded number is that
layer's own error contribution. The output mixes two formats in one file — `asym_w4a8_int8`
for the converted layers, `int8_tensorwise` with the ConvRot stamp for the rest — plus the
boundary layers in the source dtype. ComfyUI core reads the `asym_w4a8_int8` layout from the
pack sidecars, so the file loads in **Load Diffusion Model** / **UNetLoader**. Measured on the
reference checkpoint: the bfloat16 DiT is **40,861,031,560 bytes (38.05 GiB)** with **1,934
tensors**; the INT8 pack is **20,458,757,737 bytes** with **846 ConvRot layers** (845 at
`convrot_groupsize` 256, `img_in` at 64 because its $K$ is 64); **840** of them are W4A8
eligible; a one-layer conversion (k = 1) produced a pack of **20.454629273 GB (decimal)** whose
metadata still lists all 846 layers with exactly one re-stamped as `asym_w4a8_int8`.

---

## 2. Mathematical foundations

This section fixes the notation and derives every object the pipeline computes. All matrices act
on one row of the weight at a time; the formulas are per layer and the layer index is dropped.

### 2.1 Notation

| Symbol | Meaning |
|---|---|
| $W \in \mathbb{R}^{N\times K}$ | one Linear's base weight (out-features $N$, in-features $K$) |
| $x \in \mathbb{R}^{K}$ | that layer's input activation for one token |
| $g$ | ConvRot group size, a power of 4 with $g \mid K$ (the pipeline's preferred value is 256) |
| $n_g = K/g$ | number of groups along the input axis |
| $H_g \in \mathbb{R}^{g\times g}$ | the normalised regular Hadamard of order $g$ (§2.2) |
| $G$ | W4A8 quant group size (16) |
| $n_G = K/G$ | number of W4A8 groups along the input axis |
| $W_q,\ \hat W$ | the INT8 reconstruction and the W4A8 reconstruction of $W$ |
| $\varepsilon_I = W_q - W$, $\varepsilon_4 = \hat W - W$ | the two quantization errors |
| $\mu = E[x]$ | per-input-channel activation mean (Card 1) |

### 2.2 The Hadamard matrix and its three properties

`build_hadamard` constructs the regular Hadamard of order $g = 4^m$ as the $m$-fold Kronecker
power of the $4\times4$ seed, divided by $\sqrt{g}$:

$$
H_4=\begin{pmatrix}
 1& 1& 1&-1\\
 1& 1&-1& 1\\
 1&-1& 1& 1\\
-1& 1& 1& 1
\end{pmatrix},
\qquad
H_g=\frac{1}{\sqrt g}\,\underbrace{H_4\otimes H_4\otimes\cdots\otimes H_4}_{m=\log_4 g}.
$$

Three properties follow from the construction and are what the whole pipeline rests on:

1. **Symmetry.** $H_4^{\top}=H_4$, and the Kronecker product of symmetric matrices is symmetric,
   so $H_g^{\top}=H_g$.
2. **Orthogonality.** $H_4H_4^{\top}=4I$ (each row has four $\pm1$ entries and any two distinct
   rows agree in two positions and disagree in two, so their dot product is $0$). The Kronecker
   product multiplies: $H_gH_g^{\top}=\frac{1}{g}\,(H_4H_4^{\top})^{\otimes m}=\frac{1}{g}(4I)^{\otimes m}=I$.
3. **Involution.** From (1) and (2), $H_g^{-1}=H_g^{\top}=H_g$, so applying $H_g$ twice is the
   identity. This is why the builder can un-rotate with the **same** matrix that rotated
   (`_unrotate` calls `_hadamard(group_size)` and multiplies on the right; the docstring states
   `H symmetric normalized -> H^-1 = H`).

Because the entries are $\pm 1/\sqrt g$, the map $v\mapsto vH_g$ preserves the Euclidean norm:
$\lVert vH_g\rVert_2=\lVert v\rVert_2$. That is the entire reason ConvRot is "free" in energy:
the rotation moves outliers across channels without changing the vector's length.

### 2.3 The group-wise rotation and its block-diagonal form

`rotate_weight` reshapes $W$ to $[N, n_g, g]$ and multiplies each $g$-block on the right by
$H_g^{\top}$:

$$
W_{\text{rot}}[n,\,(j,k)] \;=\; \sum_{k'=0}^{g-1} W[n,\,(j,k')]\,H_g[k',k],
\qquad j=0..n_g{-}1,\ k=0..g{-}1.
$$

Equivalently, with the block-diagonal matrix $\mathcal H=\operatorname{diag}(H_g,\dots,H_g)\in\mathbb{R}^{K\times K}$,

$$
\boxed{\;W_{\text{rot}}=W\,\mathcal H^{\top}=W\,\mathcal H\;}
$$

(the last equality is symmetry). $\mathcal H$ is orthogonal because each block is, so
$W_{\text{rot}}W_{\text{rot}}^{\top}=W\mathcal H\mathcal H^{\top}W^{\top}=WW^{\top}$: the rotation
preserves the Gram matrix of the outputs, i.e. it is an isometry on the row space.

**Runtime contract.** The layer computes $y = x\,W^{\top}$. With the weight stored rotated the
kernel rotates the activation with the same $\mathcal H$ before the multiply:

$$
(x\mathcal H)\,W_{\text{rot}}^{\top} \;=\; (x\mathcal H)\,(W\mathcal H)^{\top} \;=\; x\,\mathcal H\,\mathcal H^{\top}\,W^{\top} \;=\; x\,W^{\top}.
$$

The two rotations cancel **exactly in exact arithmetic** — the pair (rotate weight, rotate
activation) computes the same linear map as the original layer. Every approximation in the
pipeline is a quantization inside this identity, never the identity itself. This is also why
storing the weight without its matching activation rotation is not "a worse approximation": it
computes $x\,W_{\text{rot}}^{\top}=x\,\mathcal H\,W^{\top}$, a different function of the input
(§3.2).

### 2.4 What the rotation does to the weight distribution

For a row $w\in\mathbb{R}^{g}$ of one block, the rotated row is $wH_g$ with components
$\tilde w_k=\frac{1}{\sqrt g}\sum_{k'} w_{k'}H_g[k',k]$. Each $\tilde w_k$ is a sum of $g$
signed entries scaled by $1/\sqrt g$, so by the central-limit argument its distribution is closer
to Gaussian than $w$'s: heavy tails (outlier channels) are spread across the block while the
energy is unchanged (§2.2). Symmetric INT8 with a per-output-channel scale has step
$\Delta=\text{amax}_n/127$; the error per entry is bounded by $\Delta/2$, so the **relative**
error is governed by $\text{amax}_n/\lVert w_n\rVert_2$. Flattening the tail lowers the ratio
between the maximum and the RMS of a row, which is exactly the quantity that decides how many of
the 127 levels carry signal. That is the whole content of "outlier elimination": not a smaller
error bound, but a bound that applies to a distribution that fills the range.

### 2.5 Symmetric INT8 with a per-output-channel scale

`pack_channelwise` (and the diag's `quantize_int8_channelwise`) compute, per output row $n$:

$$
\text{amax}_n=\max_k\lvert W_{\text{rot}}[n,k]\rvert,\qquad
s_n=\frac{\text{amax}_n}{127},\qquad
q[n,k]=\operatorname{clip}\!\left(\operatorname{round}\!\frac{W_{\text{rot}}[n,k]}{s_n},-127,127\right),
$$

with the floor $\text{amax}_n\ge 10^{-6}$ (`torch.clamp(..., min=1e-6)`), so a zero row gets
$s_n=10^{-6}/127$ instead of a division by zero. `pack_channelwise` additionally clamps the value
to $\pm\text{amax}_n$ before dividing; `quantize_int8_channelwise` relies on the outer
`clamp(-127,127)` for the same effect. The dequantization is the product:

$$
W_q \;=\; Q\,\operatorname{diag}(s),\qquad Q\in\{-127,\dots,127\}^{N\times K},\ s\in\mathbb{R}^{N}_{>0}.
$$

The error is $\varepsilon[n,k]=s_n\,(q[n,k]-W_{\text{rot}}[n,k]/s_n)$, so
$\lvert\varepsilon[n,k]\rvert\le s_n/2$ per entry and the per-row error energy is at most
$K\,s_n^2/4$. The scale is **per output channel**, which matters for the next two steps: the
sidecar is `.weight_scale` of shape `[N, 1]`, and the builder reads exactly that pair
$(Q, s)$.

`pack_tensorwise` is the same with one scalar $s=\text{amax}(W)/127$ over the whole matrix; the
hybrid does not use it for ConvRot layers (every ConvRot layer is channelwise), but it is the
fallback for a layer with no eligible group.

### 2.6 The INT8 reconstruction in the original basis

The diag injects `convrot_int8_quant_error`, which rotates, quantizes with §2.5, dequantizes in
float32 and un-rotates:

$$
W_q \;=\; \bigl(Q\,\operatorname{diag}(s)\bigr)\,\mathcal H .
$$

Because $\mathcal H^{-1}=\mathcal H$ (§2.2), this is the exact inverse of the rotation applied to
the shipped reconstruction: the runtime would compute $x\mathcal H\,(\,Q\operatorname{diag}(s)\,)^{\top}$,
and substituting $W_q$ into an **unrotated** layer computes $x\,W_q^{\top}=x\,\mathcal H^{\top}(Q\operatorname{diag}(s))^{\top}
=x\,\mathcal H\,(Q\operatorname{diag}(s))^{\top}$ — the same map. So the injected layer reproduces
the shipped layer's function up to nothing, and $\varepsilon_I=W_q-W$ is the true ConvRot INT8
error of that layer, measured in the original basis.

### 2.7 W4A8: what the four bits encode

`ck.quantize_w4a8_int8_weight` is called with `group_size=16`, `convrot_groupsize=256`,
`symmetric=True`, `scale_dtype=float8_e4m3fn`, `codebook=True`, `bits=4`. It takes the
**un-rotated** float weight, rotates it internally for group 256 (the same $\mathcal H$ as
§2.3), and encodes the rotated weight in three nested parts along the input axis:

$$
\hat W_{\text{rot}}[n,k]\;=\;s^{\text{ch}}_n\;\cdot\;s^{\text{rel}}_{n,\,\lfloor k/G\rfloor}\;\cdot\;c\bigl[\,\mathrm{code}_{n,k}\,\bigr],
\qquad G=16,\ \mathrm{code}\in\{0,\dots,15\},
$$

where $c[\cdot]$ is the 16-entry Lloyd-Max codebook (`.weight_codebook`, float32 `[16]`),
$s^{\text{rel}}$ the per-group relative scale (`.weight_s_rel`, fp8_e4m3, shape `[N, K/16]`) and
$s^{\text{ch}}_n$ the per-output-channel scale (`.weight_s_channel`, float32 `[N]`). The codes are
nibble-packed into `.weight` of dtype int8 and shape `[N, K/2]`. The runtime decodes this with
`AsymW4A8Int8Layout` and multiplies by **INT8 activations** — hence W4A8: 4-bit weights, 8-bit
activations, no activation-scale calibration (§8).

The hybrid's two formats therefore differ in **where the nonlinearity sits**: INT8 stores one
uniform grid per output row; W4A8 stores a per-group scale and a **non-uniform** 16-level table
per row, which is the only way 16 levels can cover a heavy-tailed row without wasting levels on
the tail.

### 2.8 The size identity

For a layer of shape $N\times K$ the INT8 sidecars are $NK$ bytes of `int8` plus $4N$ bytes of
float32 scale. The W4A8 sidecars are $NK/2$ bytes of nibbles, $NK/16$ bytes of fp8 group scales,
$4N$ bytes of channel scale and $16\times4=64$ bytes of codebook. The saving of one converted
layer is therefore

$$
\boxed{\;\text{saving}(N,K)=(NK+4N)-\left(\tfrac{NK}{2}+\tfrac{NK}{16}+4N+64\right)
=\tfrac{7}{16}NK-64\;}
$$

when the codebook is present, and $\tfrac{7}{16}NK$ when the Lloyd-Max table is not written
(`if codebook is not None`). For $K=3072$, $N=3072$ (the attention projections on the reference
checkpoint) that is $\tfrac{7}{16}\cdot 9{,}437{,}184-64=4{,}128{,}640$ bytes per layer — the
per-layer saving is fixed by the shape, so a k sweep's size axis is a sum over whichever
layers the ranking selects and is not linear in k.

---

## 3. Why the reverse direction

### 3.1 Additivity requires a low-error anchor

Quantization error does not compose linearly in general: two layers perturbed together do not
produce the sum of their individual errors once the intermediate state leaves the neighbourhood
where the map is approximately linear. The reverse method buys additivity by measuring against
an **exact anchor**: the measurement substitutes one ConvRot INT8 layer into the base model and
leaves every other layer exact, so the recorded number is that layer's own contribution with no
other error term present. Under that condition $\text{impact}(l)$ behaves as a marginal cost,
and sorting is meaningful.

Forward top-$K$ (SD1.5) uses the same additivity argument from the other side: it starts at the
base precision and asks which layers must stay pristine, one at a time. Both are single-layer
measurements; they differ in which end of the precision ladder is held fixed. What neither can do
is measure a **set**: the interaction term is not observed. The pipeline is designed so that the
interaction term stays small enough not to reorder the ranking, and the gate (§9) is what verifies
it after the fact.

### 3.2 Why the base precision cannot be the base for a 4-bit reverse build

A 4-bit target needs the intermediate dequantized float to be as close as possible to the value
the runtime will reconstruct. The INT8 pack already carries the rotation in its stamps
(`convrot`, `convrot_groupsize`), so the builder can dequantize in the rotated domain, un-rotate
once to the physical basis (§2.3), and hand that float to the W4A8 quantizer, which stores it
rotated again with `convrot_groupsize: 256` for the same group size. Starting from the bfloat16
base instead would require re-deriving the rotation for every layer and re-validating the group
size — the same arithmetic, but with one more place for the rotation domain to disagree with the
runtime. A domain mismatch is not a degraded approximation — it is a **different operation**: the
weight is stored rotated and the runtime rotates the activation for the same group size, so the
GEMM assumes both sides are in the rotated basis. Feed it a weight outside that basis and the
multiply computes $x\,\mathcal H\,W^{\top}$ instead of $x\,W^{\top}$ (§2.3); the trajectory
numbers then describe another model, not a quantization error.

### 3.3 Why not "protect the important layers"

A conventional selector ranks layers by static weight statistics (histogram MSE, kurtosis,
outlier ratio, weight-space SVD). Those statistics describe the weight, not the **effect of the
weight's error on the output**, and they are blind to the amplification the sampler performs:
the same relative weight error can leave the terminal latent almost unchanged or destroy it,
depending on where the layer sits in the denoising chain. The reverse pipeline ranks by the
latent states that the sampler actually produces, so the ordering already contains the
amplification.

A second reason is specific to this pipeline: the layers that move to W4A8 leave a pack whose
error already includes the INT8 transition. Ranking from static statistics would ask "which
weight looks compressible", while the question that decides the pack is "which layer can lose
the next four bits without moving the trajectory".

---

## 4. Architecture surface: what is a candidate, and what is protected

Qwen Image Edit is a single-stream DiT made of 2-D Linears (`transformer_blocks.N.*` plus the
input/output heads), and it carries **no Conv2d layer at all** — the routing table of the direct
W4A8 converter records `Conv2d 4D (absent in Qwen Image Edit; kept for completeness)`. Four
properties shape this pipeline:

1. **The candidate set is the artifact's layer list when a pack is given.** `diag_impact.py`
   accepts `--artifact` and reads `_quantization_metadata.layers` from that pack with
   `safetensors.safe_open`, narrowing the measurement to exactly the keys the pack converted.
   Without `--artifact` every ConvRot-eligible Linear of the base that is not a boundary module
   is a candidate. A layer that the INT8 conversion did not convert is not a W4A8 candidate
   either — the two formats are produced by the same eligibility rule, so the hybrid never
   contains a layer that has no measured ε at the other precision.
2. **Boundary modules are excluded by name, not by rank — and the two scripts apply their own
   lists.** `diag_impact.py` excludes a module whose stripped name starts with `img_in`,
   `txt_in`, `time_text_embed`, `norm_out`, `proj_out` or `txt_norm`, or that contains `.norm`
   or `norm` (`_BOUNDARY_PREFIX` / `_BOUNDARY_SUBSTR`). `gen_reverse_w4a8.py` skips a key that
   contains `img_in.`, `txt_in.`, `time_text_embed.`, `norm_out.`, `proj_out.`, `txt_norm.` or
   `norm` (`_BOUNDARY_MARKERS`). The two lists overlap; `img_in` without the trailing dot is
   excluded by the measurer only, and the builder's list is keyed on the substring so it also
   catches a module whose name contains the marker mid-string. That asymmetry does not leak into
   the pack, because the builder works from the ranking the measurer produced — a layer the
   measurer excluded can never reach the builder. These modules sit at the interface between the
   latent, the timestep embedding and the text conditioning; converting them changes the scale of
   the model's inputs and outputs rather than the computation inside it.
3. **The boundary modules are INT8 in the pack, not base dtype.** This is what the measured
   artifact shows: in the reference INT8 pack `img_in` is `int8_tensorwise` with
   `convrot_groupsize` 64, and `norm_out.linear`, `proj_out`, `time_text_embed.*` and `txt_in`
   are `int8_tensorwise` with `convrot_groupsize` 256. The INT8 conversion that produced the
   input pack already quantized them, so the exclusion that matters for this pipeline is the
   exclusion from the **W4A8** re-encoding: a boundary module is never turned into 4-bit codes,
   and it keeps the full width the Qwen-Image detector reads. The nibble packing would halve that
   width, which is why the six tensors in §4.5 are kept out of the 4-bit path.
4. **The group size decides eligibility, and W4A8 needs 256.** The ConvRot group size is the
   largest power-of-4 divisor of `in_features` that is at most 256; a layer with no such divisor
   is not a ConvRot candidate at all. The reverse converter additionally requires the base
   stamp to be ConvRot INT8 with `convrot_groupsize == 256`, because the `comfy_kitchen` W4A8
   CUDA requant path supports that group size only. On the reference pack that rule leaves exactly
   one layer behind: `img_in` is stamped with group 64 (its $K$ is 64) and therefore stays ConvRot
   INT8 in the hybrid.

### 4.5 The measured boundary set and the eligible pool

Measured on the reference checkpoint (`40,861,031,560` bytes, `1,934` tensors):

| Quantity | Value |
|---|---|
| ConvRot layers in the INT8 base pack | **846** (845 at group 256, `img_in` at group 64) |
| Keys in the INT8 base pack | **3,626** |
| W4A8-eligible 2-D Linears (K % 256 == 0, not boundary, not non-diffusion) | **840** |
| 2-D boundary tensors kept in the base dtype by the direct W4A8 converter | **6** |

The six kept tensors, with the shapes read from the checkpoint header:

| Kept tensor | Shape | Why it is kept |
|---|---|---|
| `img_in` | `[3072, 64]` | patch width (64) the Qwen-Image detector reads |
| `proj_out` | `[64, 3072]` | the same patch width on the output side |
| `txt_in` | `[3072, 3584]` | text-encoder width (3584) on the conditioning side |
| `time_text_embed.timestep_embedder.linear_1` | `[3072, 256]` | timestep boundary |
| `time_text_embed.timestep_embedder.linear_2` | `[3072, 3072]` | timestep boundary |
| `norm_out.linear` | `[6144, 3072]` | output boundary |

The `840` figure is produced twice by independent code paths and agrees: the direct W4A8
converter's routing rule counts 840 W4A8 layers on the checkpoint, and `diag_impact.py` prints
`[target] modules eligible for ConvRot INT8: 840` on the same file.

Prefix handling matters for the same reason: a repack may arrive with `model.diffusion_model.`,
`diffusion_model.` or no prefix at all, so the builder detects the prefix once
(`_find_qwen_key_prefix`) from the checkpoint's own signature — `img_in.weight` must be present,
and `transformer_blocks.0.attn.to_q.weight` must be present under the same prefix — and writes
keys with the prefix it found. Measured: the reference DiT and the reference INT8 pack both carry
**no prefix** (`prefix = ''`), and the signature check passed on both. A boundary check against a
hard-coded prefix would silently miss every module in a differently prefixed checkpoint.

---

## 5. The measurement machinery (`Qwen_Image/diag_impact.py`)

### 5.1 The right quantizer: true ConvRot INT8, not a proxy

```python
def convrot_int8_quant_error(w: torch.Tensor, group_size: int = 256) -> torch.Tensor | None:
    """The value injected for one layer, in the ORIGINAL basis: W_q = dequant(INT8(W H^T)) H."""
    n_in = w.shape[1]
    gs = convrot_group_size_for_features(n_in, group_size)
    h = build_hadamard(gs, device=w.device, dtype=torch.float32)
    if w.ndim != 2:
        return None
    w_rot = rotate_weight(w.float(), h, gs)
    q, s = quantize_int8_channelwise(w_rot)
    dq_rot = q.float() * s.float()
    return _unrotate(dq_rot, gs)
```

This is §2.3 → §2.5 → §2.6 in five lines: rotate with $H_g$, quantize per output channel,
dequantize in float32 (`q.float() * s.float()`), un-rotate with the same $H_g$. The float32
dequantization is part of the definition: dequantizing in bfloat16 would add a rounding error
that belongs to neither the INT8 nor the W4A8 step, and the measured ranking would carry it.

The measurement must inject the layer the pack actually ships. The deployed pack stores the
weight rotated and the kernel rotates the activation online, so the layer's effective weight is
$W_q$ of §2.6, which is $W$ up to the INT8 reconstruction error. Injecting that equivalent weight
into the plain base module reproduces exactly the layer the pack ships, and
$\varepsilon_I = W_q − W$ is the true ConvRot INT8 error of that layer. The same argument is
measured on a synthetic weight in the Flux1 counterpart of this guide (`cos(W_q, W) = 0.999973`
with the un-rotation and `0.072427` without it); injecting the rotated tensor measures a **basis
mismatch**, not the quantization, and the ranking it produces is not a ranking of quantization
error.

### 5.2 Trajectory loop and the per-step metric

The loop runs the **production sampler** rather than a hand-rolled schedule, so the measured
ranking follows exactly the trajectory the gate measures:

```python
def run_trajectory(patcher, positive, negative, latent0, *, seed, steps, cfg, sampler, scheduler):
    """Production sampler (comfy.sample.sample) with per-step latent capture."""
    import comfy.sample as comfy_sample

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

- **Same seed, same noise.** `prepare_noise` is seeded per run, so two runs that use the same
  seed start from identical $x_0$ bit-for-bit, which is what makes a per-layer difference
  meaningful.
- **Real conditioning, not a synthetic tensor.** Qwen Image Edit needs **one** text encoder, and
  the pipeline loads it with the auto-detected CLIP type on **CPU** (`load_device`, `offload_device`,
  `initial_device` all CPU), encodes the positive and negative conditioning, moves the conditioning
  tensors to CPU, and unloads the encoder before the DiT runs, so the whole GPU belongs to the
  diffusion model. Measured: a short prompt encodes to `(1, 19, 3584)` on the reference encoder,
  and the pipeline prints `[Offload] CLIP (Qwen2.5-VL) unloaded.` The fixed prompt and negative are
  arguments, so a measurement is reproducible from the command line.
- **The metric is the mean over the recorded steps**, not the terminal state alone:

$$\text{impact}(l) = \frac{1}{T}\sum_{t=1}^{T}\frac{\lVert x_t(l) - x_{\text{ref},t}\rVert_F^2}{\lVert x_{\text{ref},t}\rVert_F^2}$$

```python
def rel_mse(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(a.shape[0], -1)
    b = b.float().reshape(b.shape[0], -1)
    return float(((a - b) ** 2).sum() / (b ** 2).sum())
```

- **Defaults:** `--steps 25`, `--seed 42`, `--width 1024`, `--height 1024`, `--cfg 2.5`,
  `--sampler euler`, `--scheduler simple`, `--groupsize 256`. `--cfg 2.5` is the family
  convention shared with `benchmark/qwen_image_edit_traj_compare.py`; the W4A8 comparator's own
  default is `1.0` (§9.1), so the gate command passes `--cfg 2.5` explicitly.
- **Injection is restored in `finally`.** `m.weight.data.copy_(qerr)` … `m.weight.data.copy_(w0)`
  so one failed trajectory cannot leak into the next layer's measurement.

**What the measurement does and does not cover.** The substituted weight is the base weight
round-tripped through ConvRot INT8. The shipped pack instead carries that INT8 reconstruction
round-tripped through W4A8, so the pack additionally carries the W4A8 transition of the converted
layers, which this measurement does not include. The ranking therefore measures the **INT8**
transition, while the hybrid's total error is that transition plus the W4A8 transition; the gate
(§9) measures the total. Keep the two apart when reading a number: `diag_impact.py` answers
"which layer can lose the next four bits", the gate answers "how good is the finished pack".

### 5.3 Cost

One pristine run plus one trajectory per candidate: the run is **linear in the candidate count**
and the per-layer cost is the full `steps`-step loop. On the reference checkpoint the pool is
**840** layers, so a 25-step ranking is **841** full sampling runs. Measured on this machine with
ComfyUI offload (the DiT is 38.05 GiB): a 1024x1024 two-step pristine trajectory ran at
**183 s per step** with **peak 13.53 GiB** allocated/reserved, and a 32x32 calibration sweep ran
at **8.0 s per step**. A full ranking is therefore a multi-hour run; `--limit N` exists for smoke
tests and must not be used for a ranking.

### 5.4 JSON contract

Measured on the JSON a one-layer run wrote (`--limit 1 --steps 2`):

```json
{
 "x_ref_norm": 123456.75,
 "steps": 2,
 "seeds": [42],
 "impact_stats": { "...": {"rank_per_seed": {"42": 1}} },
 "impacts_per_seed": { "model.diffusion_model.<block>.<module>": [5.464045898406766e-06] },
 "seed_rank_correlation": { "...": "..." },
 "cfg": 2.5,
 "sampler": "euler",
 "scheduler": "simple",
 "width": 1024,
 "height": 1024,
 "base": "<path of the base checkpoint>",
 "impacts": { "model.diffusion_model.transformer_blocks.0.attn.add_k_proj": 5.464045898406766e-06 }
}
```

- Keys are the **pack's** namespace: `_pack_key` always writes `model.diffusion_model.` + the
  module name, so a builder that strips the prefix finds the same entries either way. The
  reference run wrote `model.diffusion_model.transformer_blocks.0.attn.add_k_proj` while the
  checkpoint itself carries no prefix — the builder's strip is therefore mandatory, not optional.
- `impacts` is what the builder reads; `impacts_per_seed`, `impact_stats` and
  `seed_rank_correlation` carry the per-seed detail for a multi-seed measurement.
- The header records the trajectory configuration, so a JSON carries the conditions it was
  measured under instead of relying on a remembered default.
- Layers that failed to run are stored as `nan` rather than dropped (the `except` branch sets
  `imp = float("nan")`), so the key stays visible for inspection. **`nan` has no defined sort
  position**: `sorted()` over a list containing `nan` does not order it deterministically, so a
  failed measurement can land inside the first k. Any candidate whose impact is not a finite
  number must be excluded from the conversion set before the build.
- The JSON is **checkpoint-specific**. It is never copied between models: the ranking is a
  property of the weights, the architecture and the trajectory, and only the first survives a
  copy.

---

## 6. The pack builder (`Qwen_Image/gen_reverse_w4a8.py`)

### 6.1 Selection

```python
imp = json.load(open(a.impact, encoding="utf-8"))["impacts"]
ranked = [k[: -len(".weight")] if k.endswith(".weight") else k
          for k, _ in sorted(imp.items(), key=lambda kv: kv[1])]
...
for L in ranked[: a.k]:
```

Ascending sort, take the first k. No weighting, no threshold, no per-block quota: one scalar
per layer, one cut. The k argument is the whole control surface, which is what makes the search
a one-dimensional sweep. Three filters apply inside the loop, and each is counted and printed:
boundary layers (`n_skip_boundary`), layers without the ConvRot INT8 group-256 stamp
(`n_skip_not_256`), and keys the pack does not carry. Measured on the reference pack with
k = 1: `ranked layers available: 1`, `converted 1 layers to W4A8 (skipped boundary=0,
non-256-group=0)`.

### 6.2 Conversion of one layer, step by step

```python
q = sd[wk]            # I8 rotated
s = sd[sk]            # F32 [out,1] (or scalar)
dq_rot = q.float() * s  # W_rot approx in fp32
w_fp32 = _unrotate(dq_rot, _CONVROT_GROUPSIZE)

qdata, s_rel, s_channel, _correction, codebook = ck.quantize_w4a8_int8_weight(
    w_fp32,
    group_size=_QUANT_GROUP_SIZE,
    convrot_groupsize=_CONVROT_GROUPSIZE,
    symmetric=True,
    scale_dtype=torch.float8_e4m3fn,
    codebook=True,
    bits=4,
)
```

The arithmetic, in the order the code performs it:

1. **Dequantize in the rotated domain, float32.** $W_{\text{rot}}\approx q\cdot s$ with $q$ the
   int8 codes and $s$ the `[N,1]` channel scale (§2.5). The product is computed in float32
   (`q.float() * s`) so the W4A8 quantizer sees the full-precision reconstruction.
2. **Un-rotate.** `_unrotate(dq_rot, 256)` multiplies each 256-block on the right by $H_{256}$
   (§2.3), giving the physical weight $W\approx W_{\text{rot}}\,\mathcal H$ in float32.
3. **Re-quantize with the ConvRot-aware entry point.** `quantize_w4a8_int8_weight` rotates the
   input internally for `convrot_groupsize=256` (the same $\mathcal H$), then encodes the rotated
   weight as $s^{\text{ch}}_n\,s^{\text{rel}}_{n,j}\,c[\mathrm{code}]$ with group 16 and a
   16-entry Lloyd-Max table (§2.7). The constants are fixed in the module header:
   `_QUANT_GROUP_SIZE = 16`, `_CONVROT_GROUPSIZE = 256`.
4. **Write the sidecars.** `.weight` = `qdata.to(int8)` (nibbles, `[N, K/2]`),
   `.weight_s_rel` = fp8_e4m3 `[N, K/16]`, `.weight_s_channel` = float32 `[N]`,
   `.weight_codebook` = float32 `[16]` when the table is used.

Why step 2 is not optional: the W4A8 packer rotates **inside**, so handing it $W_{\text{rot}}$
would store $W\,\mathcal H\,\mathcal H^{\top}\,\mathcal H\!\!=\!W\mathcal H$ — a weight that, at
runtime, is multiplied by an activation that was rotated once more, i.e. $x\,\mathcal H\,W^{\top}$
instead of $x\,W^{\top}$. The docstring states the failure mode in one line: a double rotation
yields noise, not a small error.

`quantize_w4a8_int8_weight` is used rather than a hand-built layout, so the packed nibbles, the
group scales, the channel scales and the codebook all come from the same class the runtime
reads.

### 6.3 The layer stamp and the measured key delta

```python
conf = {
    "format": "asym_w4a8_int8",
    "group_size": _QUANT_GROUP_SIZE,
    "convrot_groupsize": _CONVROT_GROUPSIZE,
}
...
meta["layers"][base_k] = conf
meta["layers"][L_stripped] = conf
```

`orig_shape` is not written in this stamp because the module owns it:
`MixedPrecisionOps.Linear.__init__` sets `_orig_shape = (out_features, in_features)`, and the
grouped-int8 load path verifies `weight.shape[1] * 8 == _orig_shape[1] * bits` (4 bits for
`asym_w4a8_int8`), raising with the layer name, the packed width and K when they disagree. A pack
whose packed width does not match its declared K therefore fails at load instead of running with
a mis-sized weight; the group count follows from `K / 16` and needs no stamp field either.

**Measured key delta of a one-layer conversion** (reference pack, k = 1, layer
`transformer_blocks.0.attn.add_k_proj`, shape `[3072, 3072]`):

| Key | Before | After |
|---|---|---|
| `<layer>.weight` | `int8` rotated | `int8` nibble-packed |
| `<layer>.weight_scale` | present | **removed** |
| `<layer>.weight_s_rel` | — | **added** |
| `<layer>.weight_s_channel` | — | **added** |
| `<layer>.weight_codebook` | — | **added** |
| `_quantization_metadata.layers` | 846 entries | 846 entries, one re-stamped |

The re-stamped entry reads exactly
`{"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256}`.

The same dict is recorded twice — under the prefixed key and under the stripped key in
`_quantization_metadata`. The metadata block is what `diag_impact.py` reads to enumerate
candidates for a **later** build, so a hybrid pack can itself be used as the layer-list source;
the per-tensor stamp is what the runtime reads.

### 6.4 What is not touched

Layers outside the first k, boundary modules, layers without the group-256 stamp, and every key
the builder does not recognize are copied through unchanged (`sd` is loaded from the source and
only modified keys are replaced). A hybrid pack is therefore the INT8 pack with a subset of layers
re-encoded — not a rebuild from scratch. The measured key counts confirm it: the reference pack
carries 3,626 keys and the one-layer hybrid carries 3,628, the difference being exactly the three
added W4A8 sidecars minus the removed `weight_scale`. This is also why the INT8 pack's own
`_quantization_metadata` survives: the hybrid carries the union of both layer kinds, which is
what makes a second build from the hybrid possible.

---

## 7. Card 1 bias correction (`Qwen_Image/gen_reverse_w4a8.py --bias_correction`)

### 7.1 Why a 4-bit weight produces a bias, and what the correction removes

A linear layer computes $y = Wx + b$. With the quantized weight $\hat W = W + \varepsilon_4$ the
layer computes

$$
\hat y = \hat W x + b = Wx + b + \varepsilon_4\,x = y + \varepsilon_4\,x .
$$

The error term $\varepsilon_4 x$ depends on the token. Its **expectation** over the activation
distribution is $\varepsilon_4\,\mu$ with $\mu = E[x]$, a constant vector that does not depend on
the token — i.e. exactly a bias. Subtracting it from the layer's bias removes the systematic part
of the error for every token, and leaves only the zero-mean fluctuation
$\varepsilon_4\,(x - \mu)$. That is the whole content of Card 1:

$$
\boxed{\;\Delta b = \varepsilon_4\,\mu = (\hat W - W)\,E[x],\qquad b\leftarrow b-\Delta b.\;}
$$

`compute_int8_bias_delta` is this formula verbatim: `err = weight_dq.float() - weight_fp.float()`,
`mu = act_mean`, `return err @ mu`. Two guards keep it honest: `act_mean is None` returns `None`
(no measured mean, no correction), and a shape mismatch between $\mu$ and $W$'s input width
returns `None` (the caller counts it as `bad_shape` rather than silently broadcasting).

### 7.2 The reference weight must be the base weight, not the INT8 dequant

$\varepsilon_4$ in §7.1 is the error of the **W4A8** weight against the weight the model actually
had. The reverse builder starts from the INT8 pack, so the weight it has in hand is $W_q$
(§2.6), and measuring against it gives

$$
\hat W - W_q = (\hat W - W) - (W_q - W) = \varepsilon_4 - \varepsilon_I ,
$$

i.e. the **difference** of the two errors, which is the INT8 → W4A8 step alone. Correcting with
that quantity removes $\varepsilon_4-\varepsilon_I$ and leaves $\varepsilon_I$ in the output —
the INT8 error of the converted layers, which the pack was supposed to have moved past. Passing
`--fp16` makes the builder read the base weight and bias from the base file (`w_ref =
fp16_ref.get_tensor(...)`) so the measured error is $\hat W - W = \varepsilon_4$ itself. **No
Qwen measurement of ON versus OFF exists yet**; the option is opt-in and a comparison must be run
on the target checkpoint before it is adopted (§15).

### 7.3 The activation mean and how the DualMonitor accumulates it

$\mu$ is measured per layer by a forward hook on the layer's **input**. `DualMonitor.update`
computes, over every axis except the last,

$$
\bar x_{\text{cur}} = \frac{1}{\prod_{d<D} n_d}\sum_{\text{all leading indices}} x,
$$

and folds it into a **weighted running mean** with the timestep weight $w_t = 1 - t$:

$$
\mu \;\leftarrow\; \frac{\mu\,C + \bar x_{\text{cur}}\,w_t}{C + w_t},\qquad C\leftarrow C + w_t .
$$

The same recurrence is applied to $E[x^2]$ and to $E[\lvert x\rvert]$ (`channel_act_sq_mean`,
`channel_importance`), which the direct converter's composite ranking uses; Card 1 itself reads
only `channel_act_mean`. Because $w_t = 1-t$, early (high-noise) timesteps weigh more than late
ones: the correction is fitted to the distribution the sampler spends most of its error budget
on. The output-side scalars (`output_sum`, `output_sq_sum`) are clamped to the float16 range
($\pm 65504$) and skipped when non-finite, so one divergent forward cannot poison the statistics.

**The calibration latent is five-dimensional.** `QwenImageTransformer2DModel.process_img` unpacks
`bs, c, t, h, w = x.shape`, so the sweep builds `x` as `[1, 16, 1, latent_size, latent_size]`. A
four-dimensional latent fails on the first forward with
`ValueError: not enough values to unpack (expected 5, got 4)`; that is the failure mode this
pipeline's first calibration hit, and the fix is the 5-D shape, not a different `latent_size`.

### 7.4 The hook filter, and the two measured counts

The hooks match on **layer shape attributes**, not on the PyTorch class:

```python
if hasattr(module, "in_features") or hasattr(module, "in_channels"):
```

`MixedPrecisionOps.Linear` subclasses `torch.nn.Module`, has **no `weight` attribute at
construction**, and its quantized weight is not a plain Tensor, so `isinstance(module,
torch.nn.Linear)` matches nothing on an INT8 pack and the DualMonitor collects zero activations.
Measured on this pipeline, the two filters differ by exactly the pack it is run on:

| Calibration input | Hook filter | Layers with a measured $E[x]$ | Identity map entries |
|---|---|---|---|
| bfloat16 base (direct W4A8 converter, `isinstance` filter) | `torch.nn.Conv2d / torch.nn.Linear` | **846** | 846 |
| bfloat16 base (reverse builder, shape-attribute filter) | `in_features` / `in_channels` | **847** | 846 |
| **INT8 pack** (reverse builder, shape-attribute filter) | `in_features` / `in_channels` | **847** | 846 |

The reverse builder's calibration runs on the **INT8 pack**, so the shape-attribute filter is the
one that makes the correction reach the quantized layers at all.

### 7.5 Calibration set

`--num_calib_samples` defaults to **32** and `--num_inference_steps` to **25**, with
`--latent_size 32`; the run prints a warning when the arguments differ from that recipe, so a
number is never attributed to the standard recipe by assumption. Each sample encodes its prompt
with the Qwen text encoder, draws a bf16 latent and sweeps the DiT over `num_inference_steps`
timesteps with the seed `42 + i`. With 32 samples × 25 steps every layer's $\mu$ is the weighted
mean over 800 forwards.

### 7.6 What the correction writes, and the input contract

Only the layers **this run lifts to W4A8** are touched. Layers that stay ConvRot INT8 keep their
bias byte for byte, and boundary layers are never in the candidate set to begin with. The update
is `base_bias.float() - delta` cast back to the bias dtype, so a hybrid created from a hybrid
does not accumulate two corrections by accident. The run **aborts instead of saving** when zero
layers were corrected:

```python
if bias_applied == 0:
    raise SystemExit(
        "Error: --bias_correction produced 0 corrected layers; refusing to "
        "save a pack labelled bias-corrected"
    )
```

The counters printed at the end (`applied`, `no_act_mean`, `bad_shape`) are part of the record: a
layer with no measured activation mean, or a delta whose shape does not match the bias, is
reported rather than silently skipped.

The input contract is the other half: **the INT8 pack must stay un-corrected.** The Stage 1
converter writes no bias correction, so its pack is the right input; feeding a bias-corrected pack
into the reverse converter would subtract a second delta from layers that already carry one.

---

## 8. Execution paths and how they are selected

| Mode | Computation |
|---|---|
| Core grouped-int8 GEMM (`asym_w4a8_int8`) | `comfy/ops.py` reads the pack sidecars (`.weight_s_rel` / `.weight_s_channel` / `.weight_codebook`), checks the packed width against the layer's declared K and builds `AsymW4A8Int8Layout`; the GEMM multiplies 4-bit weights by INT8 activations. |
| INT8 protect layers (`int8_tensorwise` + `convrot`) | The ConvRot INT8 stack arms each layer from its own stamp; the activation is rotated online for the layer's group size. |
| LoRA | A 4-bit weight has 16 code levels; a LoRA delta of roughly 0.1–0.8 % of amax is below half a code step, so baking the delta into the packed weight rounds it away. Apply LoRA at base precision and quantize the result. |

- The **pack itself needs no dedicated loader**: core declares and decodes `asym_w4a8_int8`, so
  **Load Diffusion Model** / **UNetLoader** loads the file, and the text encoder and VAE stay
  separate files as usual.
- **What the storage costs.** Per converted layer the saving is §2.8's
  $\tfrac{7}{16}NK - 64$ bytes. Measured end to end on the reference pack: 20,458,757,737 bytes
  (INT8) against 20,454,629,273 bytes for a one-layer hybrid — the file-level change of one
  converted layer is small because the 845 remaining INT8 layers dominate.
- **Three tensors must never be packed.** ComfyUI's Qwen-Image detector reads the patch width
  from `img_in` and `proj_out` (64) and the text width from `txt_in` (3584); packing any of them
  halves the K the detector reads.
- **There is no activation-scale calibration and no Tensor-Core mode here.** NVFP4 needs
  `input_scale` because it multiplies 4-bit activations; W4A8 multiplies **INT8** activations, so
  the path is the grouped-int8 GEMM and there is nothing to calibrate for the GEMM itself. The
  only calibration in this pipeline is Card 1's activation mean, used for the bias correction.

---

## 9. The deterministic 25-seed gate (`benchmark/qwen_image_edit_w4a8_traj_compare.py`)

### 9.1 Fixed configuration

| Item | Value |
|---|---|
| Seeds | `42, 137, 849, 2024, 7391, 18429, 53082, 149206, 382715, 826401, 1938502, 4710928, 8391642, 15820493, 36192847, 71058294, 128491703, 285039184, 491730285, 762019483, 938174026, 1409285713, 2683910547, 3851729406, 4195820371` — the script's default `--seeds` value, so a run without `--seeds` is already the gate set |
| Steps | 25 (`--steps` default) |
| Resolution | 1024 × 1024 (script default) |
| CFG / sampler / scheduler | **1.0** / euler / simple as the script's own defaults. The INT8 comparator and the impact measurement use cfg 2.5, so a gate run passes `--cfg 2.5` explicitly to keep the ranking and the gate on the same sampling contract |
| Quantized-side argument | `--w4a8` (alias `--quant`) |
| Attention | `--attention sdpa` (default) leaves both arms on ComfyUI attention; `--attention sage2` patches the **W4A8 arm** to SageAttention2 (INT8 QK + FP8 PV) and keeps the FP16 arm on ComfyUI attention |
| GATE line | **not printed** by this comparator — the acceptance decision is read from the summary block, not from a PASS/FAIL footer |

A seed is the only source of variation: both models start from the noise that seed produces, so
the comparison is paired seed by seed. The seed set, the step count, the resolution and the cfg
are all **explicit arguments** in a gate run, because each of them changes the numbers.

### 9.2 Verdicts

| Verdict | Rule |
|---|---|
| `same-image` | final cosine $\ge$ 0.98 (`SAME_IMG_COS = 0.98`) and no step exceeded the bifurcation threshold |
| `drifted (different image)` | final cosine < 0.98 with no step exceeding the bifurcation threshold — a coherent picture that is not identical |
| `bifurcated @step N` | one step's cosine drops by more than 0.05 (`BIFURC_DROP = 0.05`): the trajectory jumps into another attractor, which is a different picture, not a degraded one |

The order of the tests matters: the bifurcation test runs first, so a seed whose final cosine is
above 0.98 but which crossed a discontinuity is reported as `bifurcated @step N`, not as
`same-image`.

Bifurcation is the failure that matters. A run whose final cosine is 0.95 but which crossed a
discontinuity is a failed run; a run whose final cosine is 0.94 without a discontinuity is a
drifted image and may be acceptable. Averages hide this, so the count is reported and gated
separately.

### 9.3 Gate

**PASS = mean final cosine ≥ 0.95 AND 0/25 bifurcated.** Both conditions are required; either one
alone admits configurations that fail in the other. For the hybrid, add the pipeline's own
condition: the hybrid must not fall below the INT8 base measured on the same checkpoint with the
same command.

---

## 10. Measured results

**The `r600` hybrid has been gated over 25 seeds.** `Qwn-Image-Edit-abliterated`, bias correction
OFF, 600 of the 840 W4A8-eligible layers moved to `asym_w4a8_int8`; the remaining 240 stay ConvRot
INT8. Measured against the native all-W4A8 pack on the same seed set:

| Metric | HSWQ `r600` hybrid | Native all-W4A8 |
|---|---|---|
| Mean final cosine | **0.98122** | 0.90523 |
| Min final cosine | **0.92915** | 0.73123 |
| Max final cosine | **0.99841** | 0.97081 |
| Mean final latent MSE | **0.0397** | 0.1904 |
| Same-image seeds | **17/25** | 0/25 |
| Bifurcated seeds | **0/25** | 3/25 |

The per-seed table and the score log are in
[Qwen Image Edit ConvRot W4A8 Benchmark Test Results](../benchmark%20result/benchmark_qwen_image_w4a8.md)
and `benchmark result/qwen-image-w4a8.txt`.

What **is** measured, all on the reference checkpoint:

| Measurement | Value |
|---|---|
| Base DiT | 40,861,031,560 B (38.05 GiB), 1,934 tensors, no key prefix |
| INT8 base pack | 20,458,757,737 B, 3,626 keys, 846 ConvRot layers (845 × group 256, `img_in` group 64) |
| W4A8-eligible 2-D Linears | 840 (routing rule and `diag_impact.py` agree) |
| Boundary tensors kept in base dtype | 6 (shapes in §4.5) |
| One-layer hybrid (k = 1) | 20,454,629,273 B; `converted 1 layers to W4A8 (skipped boundary=0, non-256-group=0)` |
| Stamp of the converted layer | `{"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256}` |
| Key delta of the conversion | `+weight_s_rel`, `+weight_s_channel`, `+weight_codebook`, `−weight_scale` |
| Calibration (1 sample × 2 steps, 32×32 latent, INT8 pack) | `act_mean` on 847 layers, identity map 846, exit 0 |
| Calibration (1 sample × 2 steps, 32×32 latent, bfloat16 base) | `act_mean` on 846 layers, identity map 846, exit 0 |
| Impact measurement (1 layer, 2 steps, 1024×1024) | `impact = 5.464045898406766e-06`, JSON written, exit 0 |
| Trajectory cost with offload | 183 s per step at 1024×1024, peak 13.53 GiB |

What these numbers are not: they are **not** a fidelity claim. A trajectory cosine measures
whether two runs produced the same latent; two noise fields would also correlate highly. Picture
judgement is made by decoding and looking, never from a table.

---

## 11. Finding k

k is checkpoint-specific and the quality surface is **not a single cliff**: which seeds fail
changes with k, and quality can recover and fail again. The procedure is a sequential search:

1. Start from a value of k that leaves a visible INT8 remainder (the pool is 840 on the reference
   checkpoint).
2. Run the full chain (build → optional bias correction → gate).
3. If it passes (mean ≥ 0.95, 0/25 bifurcated), raise k and repeat. The answer is the
   **largest k that still passes**; raising k buys size and costs fidelity, so the last
   passing point is the one to keep.
4. If it fails, lower k until it passes; that k is the answer.
5. Any k with a single bifurcated seed is rejected even when the mean passes.
6. Near an ambiguous boundary, sweep k ± 1–2: passing islands exist.

k equal to the ranked set converts every eligible layer and leaves no INT8 remainder; nothing
outside the ranking is touched at any k.

**The size side of the curve is not linear in k.** Each converted layer's saving is
$\tfrac{7}{16}NK - 64$ bytes (§2.8), fixed by its shape, so a sweep has to be a **measured**
sweep: the pack at each value of k is built and its size read from the file.

**The quality side of the curve needs the base checkpoint.** The gate compares the pack against
the bfloat16 DiT, so a k curve is a trajectory measurement and cannot be produced without the
base checkpoint and the text encoder.

---

## 12. Runtime and loader architecture

- **Pack layout.** `asym_w4a8_int8`: `.weight` int8 nibble-packed `[N, K/2]`,
  `.weight_s_rel` fp8_e4m3 `[N, K/16]`, `.weight_s_channel` float32 `[N]`,
  `.weight_codebook` float32 `[16]`, and `.comfy_quant` carrying
  `{"format":"asym_w4a8_int8","group_size":16,"convrot_groupsize":256}`.
- **Reader.** ComfyUI core's grouped-int8 branch in `comfy/ops.py` decodes the sidecars and builds
  `AsymW4A8Int8Layout`; nothing about the layout is re-implemented by this repository at load
  time.
- **Rotation.** The stamp (`convrot_groupsize: 256`) makes the runtime rotate the activation
  online for the same group size. Nothing in the pack stores a rotation matrix; the weight is
  stored rotated because that is the basis the GEMM multiplies in (§2.3).
- **Hybrid arming.** A hybrid pack carries both formats, so the INT8 stack arms in addition to the
  W4A8 path; a pack that is purely W4A8 arms only the grouped-int8 path. Measured on the reference
  one-layer hybrid: 845 `int8_tensorwise` layers and 1 `asym_w4a8_int8` layer, 846 quantized layers
  in total out of 3,628 keys.
- **LoRA.** A 4-bit weight has 16 code levels; a LoRA delta of roughly 0.1–0.8 % of amax is below
  half a code step, so baking the delta into the packed weight rounds it away. Apply LoRA at base
  precision and quantize the result.
- **Shape guard.** `img_in`, `proj_out` and `txt_in` are never packed by this pipeline (§4.5), so
  the detector always reads the full width.
- **ComfyUI-master is untouched.** All patching happens at runtime; the bundled runtime reference
  is read, never edited.

---

## 13. Forbidden mistakes and operational contracts

| Contract | Why |
|---|---|
| **Never mix ranking sources across checkpoints** | The impact JSON is a property of the weights. A ranking measured on another checkpoint reorders the conversion and silently converts the wrong layers. |
| **Never build the hybrid from the base precision** | The rotation domain comes from the INT8 pack's stamps; re-deriving it per layer adds a second place for the domain to disagree (§3.2). |
| **Never inject in the rotated basis** | Injecting $W_{\text{rot}}$ measures a basis mismatch, not the quantization (§2.6, §5.1). |
| **Never double-rotate in the builder** | The W4A8 packer rotates internally; handing it the rotated INT8 weight yields $x\,\mathcal H\,W^{\top}$ at runtime, not $x\,W^{\top}$ (§6.2). |
| **Never pack `img_in` / `proj_out` / `txt_in`** | The Qwen-Image detector reads their `shape[1]`; packing halves the K it reads and the model is mis-sized (§4.5). |
| **Never feed a four-dimensional calibration latent** | `process_img` unpacks five dimensions; a 4-D latent raises `ValueError: not enough values to unpack (expected 5, got 4)` (§7.3). |
| **Never bias-correct an already-corrected pack** | The reverse converter starts from the INT8 pack; a corrected input subtracts a second delta (§7.6). |
| **Never reference the INT8 dequant for the Card 1 delta** | It measures $\varepsilon_4-\varepsilon_I$, leaving the INT8 error in the output; `--fp16` is the reference that matches the model's own weight (§7.2). |
| **Never calibrate with an `isinstance` filter on a pack** | `MixedPrecisionOps.Linear` is not an `nn.Linear`; the shape-attribute filter is what makes the DualMonitor see the packed layers (§7.4). |
| **Never report a mean without the bifurcation count** | A high mean can hide a single discontinuous seed, which is a different picture (§9.2). |
| **Never call trajectory cosine an image-quality measure** | It compares latents; identical noise correlates at 0.99. Quality is judged by decoding and looking. |
| **Never edit `ComfyUI-master/`** | It is the bundled runtime reference; the pipeline patches at runtime only. |
| **One process at a time** | The measurement, the conversion and the gate each hold a full 38 GiB-class DiT; concurrent runs exhaust VRAM and can produce spurious failures. |
| **Never hand-build the W4A8 sidecars** | The layout class the runtime reads is the one that must write the pack; hand-built names drift from the reader. |

---

## 14. Key formulas and function map

$$H_g=\tfrac{1}{\sqrt g}H_4^{\otimes\log_4 g},\quad H_g^{\top}=H_g,\quad H_gH_g^{\top}=I,\quad H_g^{-1}=H_g
\qquad\text{(§2.2: symmetric, orthogonal, involution)}$$

$$W_{\text{rot}}=W\mathcal H^{\top}=W\mathcal H,\qquad (x\mathcal H)W_{\text{rot}}^{\top}=xW^{\top}
\qquad\text{(§2.3: the weight/activation rotation pair is the identity)}$$

$$s_n=\frac{\max_k\lvert W_{\text{rot}}[n,k]\rvert}{127},\qquad q[n,k]=\operatorname{clip}\!\left(\operatorname{round}\frac{W_{\text{rot}}[n,k]}{s_n}\right),\qquad W_q=Q\,\operatorname{diag}(s)\,\mathcal H
\qquad\text{(§2.5–2.6)}$$

$$\hat W_{\text{rot}}[n,k]=s^{\text{ch}}_n\,s^{\text{rel}}_{n,\lfloor k/16\rfloor}\,c[\mathrm{code}_{n,k}]
\qquad\text{(§2.7: W4A8 = channel scale × group scale × 16-level table)}$$

$$\text{impact}(l) = \frac{1}{T}\sum_{t=1}^{T}\frac{\lVert x_t(l) - x_{\text{ref},t}\rVert_F^2}{\lVert x_{\text{ref},t}\rVert_F^2}
\qquad\text{(§5.2: mean over the recorded steps, one layer substituted)}$$

$$\text{order} = \operatorname{argsort}_{\uparrow}\,\text{impact}(l),\qquad \text{candidates} = \text{order}[0:r],\qquad \text{converted} = \text{candidates} \setminus \text{boundary}
\qquad\text{(§6.1)}$$

$$\mu\leftarrow\frac{\mu\,C+\bar x_{\text{cur}}\,(1-t)}{C+(1-t)},\qquad \Delta b=(\hat W-W)\,\mu,\qquad b\leftarrow b-\Delta b
\qquad\text{(§7.1, §7.3: Card 1)}$$

$$\text{gate} = \left[\,\overline{\cos_T} \ge 0.95\,\right] \wedge \left[\,\#\{\text{bifurcated}\} = 0 / 25\,\right]
\qquad\text{(§9.3)}$$

$$\text{saving}(N,K)=(NK+4N)-\left(\tfrac{NK}{2}+\tfrac{NK}{16}+4N+64\right)=\tfrac{7}{16}NK-64
\qquad\text{(§2.8)}$$

| Function / argument | Role |
|---|---|
| `build_hadamard(size)` | $H_g$ of §2.2 (Kronecker power of $H_4$, normalised by $\sqrt g$) |
| `convrot_group_size_for_features(n)` | largest power-of-4 divisor of $K$ that is $\le 256$ |
| `rotate_weight(W, H, g)` | $W_{\text{rot}}=W\mathcal H^{\top}$, block-wise (§2.3) |
| `_unrotate(W_rot, g)` | $W=W_{\text{rot}}\mathcal H$, the same matrix (§2.2 involution) |
| `pack_channelwise(w)` / `quantize_int8_channelwise(w)` | $s_n=\text{amax}_n/127$, $q=\text{round}(W_{\text{rot}}/s_n)$ (§2.5) |
| `convrot_int8_quant_error(w)` | $W_q=Q\,\operatorname{diag}(s)\,\mathcal H$, the true INT8 reconstruction (§2.6) |
| `rel_mse(a, b)` | per-step relative MSE, averaged over steps (§5.2) |
| `is_boundary_layer(name)` | the candidate filter (`img_in`, `txt_in`, `time_text_embed`, `norm_out`, `proj_out`, `txt_norm`, `norm`) |
| `_pack_key(module_name)` | writes the impact key in the pack namespace (`model.diffusion_model.` + name) |
| `ck.quantize_w4a8_int8_weight(...)` | the W4A8 encoder of §2.7 (rotates internally, group 16, Lloyd-Max) |
| `ck.dequantize_w4a8_int8_weight(...)` | the physical $[\,N,K\,]$ $\hat W$ used for the Card 1 delta |
| `DualMonitor.update(x, y, m, w)` | the weighted running mean of §7.3 |
| `compute_int8_bias_delta(W, W_q, mu)` | $\Delta b=(W_q-W)\mu$ (§7.1) |
| `gen_reverse_w4a8.py <k> <out> <src> <impact>` | reverse hybrid builder; `--out-dir` must exist |
| `_find_qwen_key_prefix(keys)` | signature check: `img_in.weight` + `transformer_blocks.0.attn.to_q.weight` under the same prefix |
| `--fp16` (builder) | base reference for the Card 1 delta; without it the INT8 dequant is used and under-corrects |
| `--bias_correction` (builder) | Card 1 ON; requires `--calib_file`, `--clip_path`, `--comfy_path` |
| `--num_calib_samples` / `--num_inference_steps` / `--latent_size` | calibration recipe (32 / 25 / 32) |
| `native_convert_int8_convrot_qwen.py` | the Stage 1 INT8 base pack |
| `hswq_convrot_w4a8_qwen_v1.0.py` | the direct W4A8 builder under the fixed structure blacklist |
| `qwen_image_edit_w4a8_traj_compare.py --fp16 --w4a8` | the 25-seed gate; `--seeds` defaults to the gate set; `--cfg 2.5` explicit |
| `comfy/ops.py` grouped-int8 branch | decodes `asym_w4a8_int8`; the pack's reader |
| the measured pack's own header | the layer set, the format of every layer and every byte of it |

---

## 15. Reproduction checklist

1. Build the complete ConvRot INT8 pack (`Qwen_Image/native_convert_int8_convrot_qwen.py`,
   FULL ConvRot ON by default, group size 256 with the power-of-4 fallback).
2. `Qwen_Image/diag_impact.py <base> impact/impact_<stem>.json --artifact <int8> --clip_path
   <qwen2.5-vl-7b> --comfy_path <ComfyUI>` — never reuse another model's file, never use
   `--limit` for a ranking.
3. `Qwen_Image/gen_reverse_w4a8.py <k> <name> <int8> <impact>` — start from a value of k that leaves a
   visible INT8 remainder (the pool is 840 on the reference checkpoint).
4. Optional Card 1: add `--bias_correction --fp16 <base> --calib_file <prompts> --clip_path
   <qwen2.5-vl-7b> --comfy_path <ComfyUI> --num_calib_samples 32 --num_inference_steps 25`;
   confirm the printed `applied` count is non-zero (the run aborts otherwise).
5. Gate: `benchmark/qwen_image_edit_w4a8_traj_compare.py --fp16 <base> --w4a8 <hybrid> --clip_path
   <qwen2.5-vl-7b> --comfy_path <ComfyUI> --steps 25 --cfg 2.5`; read the summary block for mean,
   min, same-image and bifurcated counts (this comparator prints no GATE footer).
6. If the gate fails, move k and repeat from 3; reject any k with a bifurcated seed.
7. Record the adopted k, the mean, the minimum, the bifurcation count **and** the pack size
   together. A size without a gate result, or a gate result without a size, is an incomplete
   record.
8. Decode and look at the images before making any statement about picture quality.
