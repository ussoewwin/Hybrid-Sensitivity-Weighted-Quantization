# HSWQ ConvRot INT8 (MOSS-Image, v1.0) — Technical Guide

**Document version:** 1.0
**Date:** 2026-12-06
**Scope:** the MOSS-Image ConvRot INT8 pipeline, as implemented by:

| Stage | Script / Module | Output |
|---|---|---|
| Plain ConvRot INT8 baseline | `moss/native_convert_int8_moss.py` | `<model>_convrot_int8.safetensors` |
| Sensitivity-weighted ConvRot INT8 | `moss/hswq_convrot_int8_moss_v1.0.py` | `<model>_hswq_convrot_int8_<on/off>_s<M>.safetensors` |
| Weight-distortion axis | `histogram/weighted_histogram_mse_fast.py` | per-layer FP8-grid MSE at the optimal `amax` |
| Acceptance gate | `benchmark/moss_int8_traj_compare.py` | per-seed cosines, verdicts, `GATE: … PASS/FAIL` |
| Runtime | ComfyUI core mixed-precision ops | `int8_tensorwise` + `convrot` |

This document is **MOSS-Image-specific**. The Z-Image 4-bit counterpart is
[Reverse-Method Hybrid ConvRot NVFP4 (Z Image, v1.1) — Technical Guide](ZImage_Hybrid_ConvRot_NVFP4_Technical_Guide.md),
and the operating procedure is [How to quantize MOSS-Image](How%20to%20quantize%20MOSS-Image.md).
Measured results are in [MOSS-Image ConvRot INT8 Benchmark Test Results](../benchmark%20result/benchmark_moss_int8.md).

§2 derives every object the pipeline computes from the code itself — the Hadamard matrices, the
rotation identity the runtime depends on, the two INT8 quantizers, the pack layout and its stamps,
the DualMonitor moments, the Card 1 bias arithmetic, the histogram distortion axis, the composite
ranking and the gate arithmetic — and states, for each, the value measured on the reference
artifact. Every later section is a consequence of §2.

---

## 1. What this pipeline is (one paragraph)

This pipeline builds an **INT8 MOSS-Image DiT** in which the layers that survive 8-bit are rotated
by an orthonormal Hadamard transform before rounding (`ConvRot`), and the layers that would lose the
most from that rounding are returned to their source dtype by a **measured** ranking rather than by
a hand-written blacklist. The base conversion packs every ConvRot-eligible diffusion-scope
`Linear`/`Conv2d` weight to `int8_tensorwise` with a per-out-channel `float32` scale; the HSWQ
variant adds a calibration pass that records, per layer, the input-channel activation mean
$\mathbb{E}[x]$ and second moment $\mathbb{E}[x^2]$, uses the second moment to form an
activation-weighted quantization error (the dynamic axis), uses a weighted-histogram distortion of
the weight itself as the static axis, fuses the two through a rank transform and a pool-derived
weighted geometric mean, and reverts the **M** highest-composite layers to their original dtype.
Card 1 optionally folds the expected quantization offset back into each layer's bias with
$\Delta b = -(W_q - W)\,\mathbb{E}[x]$, rotated into the same basis as the packed weight. On the
reference checkpoint the run converts **185** candidate weights, keeps **32** of them in `bfloat16`
(`s+32`), packs **153** INT8 layers of which **152** carry a group-256 rotation and **1** a group-64
rotation, and writes a **5,657,523,266 B** file whose tensor payload accounts for every byte. The
25-seed trajectory gate on that pack measures a mean final cosine of **0.99040** with **0/25
bifurcated** seeds, against **0.98573** and **0/25** for the plain all-INT8 pack on the same
checkpoint and the same seed list.

---

## 2. Mathematical foundations

### 2.1 Notation

| Term | Definition / Meaning |
|---|---|
| **candidate layer** | A tensor that satisfies all four tests in the converter loop: the key lies under the detected prefix, ends with `.weight`, has `ndim ∈ {2,4}`, and its dtype is `float16` or `bfloat16`. Measured on the reference artifact: **185** candidates. |
| **non-diffusion key** | A key containing one of `conditioner.`, `cond_stage_model.`, `text_encoders.`, `text_encoder.`, `text_encoder_2.`, `text_encoder_3.`, `text_model.`, `text_projection`, `logit_scale`, `clip_l.`, `clip_g.`, `t5xxl.`, `first_stage_model.`, `vae.`. Such a key is copied unchanged. A MOSS-Image DiT-only checkpoint measured here contains **0** of them. |
| **fp32 weight** | A candidate-shaped `.weight` stored as `float32`; the loop keeps it in `float32` and never quantizes it (measured: **0** on the reference artifact). |
| **kept (other)** | Every key the loop does not pack and does not revert: 1-D norms, biases, and non-diffusion tensors. Measured: **193** (177 norms + 16 biases). |
| **ConvRot** | The pair of operations $W_{\text{rot}} = W H^\top$ applied offline and $x' = x H$ applied online, per group of `in_features`. Stamped per layer as `convrot: true` with `convrot_groupsize`. |
| **group size $g$** | The power-of-4 divisor of `in_features` chosen by `convrot_group_size_for_features`; the rotation never mixes channels across a group boundary. Measured distribution on the reference pack: **152** layers at 256 and **1** at 64. |
| **tensorwise INT8** | One `float32` scale per tensor, $s = \max|W| / 127$. Used for plain (non-ConvRot) layers. |
| **channelwise INT8** | One `float32` scale per output channel, $s_o = \max|W_o| / 127$. Used for **every** ConvRot layer and, with `--per_channel_int8`, for plain layers too. |
| **protected layer** | A candidate the HSWQ run returns to its original dtype after the INT8 pass, by the composite ranking of §8. Measured on the reference pack: **32**. |
| **M** | `--keep_sensitive M`: the number of highest-composite layers reverted. A per-checkpoint search value, not a method constant. |
| **DualMonitor** | The forward-hook accumulator that records $\mathbb{E}[x]$, $\mathbb{E}[x^2]$ and $\mathbb{E}[|x|]$ per input channel, weighted by the timestep factor $1-t$. |
| **dynamic axis** | Per-layer activation-weighted relative weight error, $\lVert (W - W_q)\sqrt{\mathbb{E}[x^2]} \rVert / \lVert W\sqrt{\mathbb{E}[x^2]} \rVert$ — what the error costs **through the activations the model actually produces**. |
| **static axis (HistMSE)** | Per-layer weighted-histogram distortion of the weight under an E4M3 grid at its own optimal `amax` — what the weight's distribution would cost **in isolation**. |
| **composite** | The pool-midrank weighted geometric mean of the two axes (§8.4); higher means a stronger claim to protection. |
| **gate** | The deterministic 25-seed latent-trajectory comparison (`benchmark/moss_int8_traj_compare.py`), which prints per-seed rows and its own `GATE: mean >= 0.95 AND 0/n bifurcated -> PASS` line. |

### 2.2 The Hadamard matrix

`moss/hswq_convrot_int8_moss_v1.0.py` builds the rotation matrix locally and imports no other
converter for it. The construction is a Kronecker power of the order-4 seed

$$h_4 = \begin{bmatrix} 1 & 1 & 1 & -1 \\ 1 & 1 & -1 & 1 \\ 1 & -1 & 1 & 1 \\ -1 & 1 & 1 & 1 \end{bmatrix}, \qquad H_{4^k} = \underbrace{h_4 \otimes \cdots \otimes h_4}_{k}, \qquad H \leftarrow \frac{H}{\sqrt{n}}$$

with three properties enforced in code:

- **Order must be a power of 4.** `build_hadamard` rejects `size < 4`, non-powers-of-two, and any size whose base-4 logarithm is not integral (`math.log(size, 4) % 1 != 0`). Order 8, 32 and 512 are therefore rejected even though they are powers of two.
- **Built in `float32`, before any cast.** The matrix is constructed and normalized in `float32` and only then cast to the weight's dtype at the multiply (`h_matrix.T.to(dtype=weight.dtype, device=weight.device)`). Building the Kronecker product in a narrow dtype loses orthonormality before the rotation is applied.
- **Cached per (size, device, dtype).** `_HADAMARD_CACHE` holds one matrix per key; the cache is process-local and never written to disk — the pack stores no rotation matrix, only the stamp.

The same `h4` seed, the same Kronecker recursion and the same `1/sqrt(n)` normalization are what
`comfy_kitchen`'s ConvRot path assumes. The identity of §2.3 is exact only under that agreement, so
the matrix is a contract, not an implementation detail.

### 2.3 The rotation identity and the runtime contract

The converter rotates the weight offline; the runtime rotates the activation online; the product is
the unrotated product:

$$W_{\text{rot}} = W H^\top, \qquad x' = x H, \qquad y = x' W_{\text{rot}}^\top = (xH)(H^\top W^\top) = x\,\underbrace{HH^\top}_{I}\,W^\top = xW^\top$$

because $H$ is orthonormal ($HH^\top = I$ at every order the constructor accepts). Three
consequences follow, and each is enforced somewhere in the pipeline:

1. **The pack stores no matrix.** It stores `convrot: true` and `convrot_groupsize`, and the runtime
   rebuilds $H$ from the group size. A pack whose stamp disagrees with its weight basis does not
   compute a small error — it computes a different function of the input (§3.1).
2. **Both sides must use the same group size.** The rotation is block-diagonal by group, so
   $HH^\top = I$ holds blockwise and the identity survives any group partition that both sides share.
   A mismatch in group size is a mismatch in the block structure, and the product is no longer
   $xW^\top$.
3. **Rotation is orthogonal, so it changes no norm.** $\lVert W H^\top \rVert_F = \lVert W \rVert_F$
   and $\lVert xH \rVert_2 = \lVert x \rVert_2$ exactly. What the rotation changes is the
   **distribution** of the entries — which is what the quantizer sees (§3.1) — never the scale of
   the layer.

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

The rule returns the **largest power of 4 not greater than `preferred` that divides `in_features`**,
or `None` when `in_features < 4` or no such divisor exists. `profile(n)` walks
$256 \to 64 \to 16 \to 4$ and stops at the first divisor. Measured on the reference pack, the
prediction and the stamp agree on **all 153** INT8 layers (0 mismatches):

| `in_features` $K$ | Layers | Predicted $g$ | Stamped $g$ | Which tensors |
|---|---|---|---|---|
| 128 | 1 | 64 | 64 | `video_embedder` — 128 is not divisible by 256, but is by 64 |
| 256 | 1 | 256 | 256 | `time_embedding.0` |
| 3072 | 123 INT8 + 15 kept | 256 | 256 (INT8) | `proj.qkv`, `proj.o`, `text_embedder.*`, `time_embedding.2`, `final_linear_video` |
| 4096 | 1 | 256 | 256 | `text_embedder.proj` |
| 8192 | 27 INT8 + 17 kept | 256 | 256 (INT8) | `proj.ffn_down` |

A layer with no power-of-4 divisor is **not** rotated: it falls through to the plain branch, counted
as `plain INT8`. Measured on the reference pack: `convrot` **153**, `plain` **0** — every candidate
on this checkpoint has a valid group. The plain branch exists because a model with, say, a
`in_features = 1000` head would otherwise fail the conversion instead of degrading to tensorwise
INT8.

### 2.5 The INT8 quantizer: two forms, and exactly what each clamps

Both quantizers are symmetric (`q ∈ [-127, 127]`, no zero-point) and both store the scale as
`float32`. They differ in the reduction axis and in **where the clamp sits**.

**Tensorwise** (plain layers without `--per_channel_int8`):

$$\text{amax} = \max(\lvert W \rvert, 10^{-6}), \quad s = \frac{\text{amax}}{127}, \quad q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{W}{s}\right), -127, 127\right)$$

The clamp is applied **after** rounding. An entry with $|W| > \text{amax}$ cannot occur, because
`amax` is the maximum of $|W|$ — but a tie at the boundary rounds to 128 before the clamp and lands
on 127, so the reconstruction of the largest entry is one step low rather than out of range.

**Channelwise** (every ConvRot layer, and plain layers with `--per_channel_int8`):

$$\text{amax}_o = \max\!\left(\max_{k}\lvert W_{o,k}\rvert,\, 10^{-6}\right), \quad s_o = \frac{\text{amax}_o}{127}, \quad q_o = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{\operatorname{clamp}(W_o,\, \pm\text{amax}_o)}{s_o}\right), -127, 127\right)$$

with the reduction over every non-output axis, so the scale shape is `[O, 1]` for a 2-D `Linear`
and `[O, 1, 1, 1]` for a 4-D `Conv2d`. Here the clamp to $\pm\text{amax}_o$ happens **before** the
divide, so $|q_o| \le 127$ is guaranteed by construction and the post-round clamp is a safety net
rather than the working mechanism.

The two forms differ in what a single outlier costs:

| | Tensorwise | Channelwise |
|---|---|---|
| Scale count | 1 | `O` |
| An outlier in row $o$ | raises the step for **all** rows | raises the step for row $o$ only |
| Storage overhead | 4 B per tensor | 4 B per output channel |
| Measured on the reference pack | 0 layers | 153 layers, 5,341,696 B of scales |

The channelwise form is what the ConvRot runtime expects: `comfy_kitchen`'s per-channel dequant
reads a scale of shape `[O, 1]` for a rotated `Linear`, so the quantization axis and the dequant
axis are the same axis. Using tensorwise on a ConvRot layer would still load (the format tag is the
same) but the dequant would broadcast a scalar against a per-row scale, and the reconstruction would
not be the one the converter computed.

### 2.6 The dequantization identity and the pack layout

The pack stores, per converted layer, four objects:

| Key | dtype | Shape | Meaning |
|---|---|---|---|
| `<layer>.weight` | `int8` | `[O, K]` | rounded codes, symmetric |
| `<layer>.weight_scale` | `float32` | `[O, 1]` (2-D) or `[O, 1, 1, 1]` (4-D) | per-output-channel step |
| `<layer>.comfy_quant` | `uint8` | JSON bytes | the layer stamp (§2.7) |
| — | — | — | no zero-point, no bias inside the quantized object |

The converter's own reconstruction is $\hat{W} = q \cdot s$ in `float32`, and the same expression is
what the runtime performs before the multiply. The best approximation the pack can express is
therefore

$$\hat{W} = s \cdot \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{W}{s}\right), -127, 127\right), \qquad \lVert W - \hat{W} \rVert_\infty \le \frac{s}{2}$$

per output channel, before the rotation is undone. Everything the HSWQ layers add — Card 1, the
protection ranking — is a statement about the **consequence** of that per-channel error, never about
its magnitude, which is fixed by `amax` and the 8-bit grid.

### 2.7 The layer stamp

```python
quant_config = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": int(used_gs)}
new_state_dict[f"{module_key}.comfy_quant"] = _encode_comfy_quant(quant_config)
```

`_encode_comfy_quant` serializes with `separators=(",", ":")` and stores the bytes as a `uint8`
tensor, so the stamp costs exactly the JSON length (measured: **10,250 B** over 153 layers, ~67 B
per layer). The stamp is what the runtime reads to decide **whether** to rotate the activation and
**at which group size**; the format string stays `int8_tensorwise` because the storage layout really
is one signed byte per weight — `convrot` is the marker that the byte is in a rotated basis.

The same dictionary is also collected into `_quantization_metadata` under the **stripped** key
(`_meta_base_key` removes `model.diffusion_model.` / `diffusion_model.`), which is the layer list a
later tool can enumerate without re-deriving eligibility. The per-tensor stamp and the metadata
entry are written from one dict, so they cannot disagree.

### 2.8 DualMonitor moments

Each `Linear`/`Conv2d` in the loaded DiT gets a forward hook. For an input tensor $x$ the monitor
records, per input channel $j$:

$$\mu_j = \mathbb{E}[x_j], \qquad \sigma^2_j = \mathbb{E}[x_j^2], \qquad a_j = \mathbb{E}[\lvert x_j \rvert]$$

with the reduction over every axis except the channel axis (`(0,2,3)` for a 4-D `Conv2d`, all
leading axes for a `Linear`). The running forms are weighted means, with the timestep factor $w$ as
the increment:

$$\mu^{(n+1)}_j = \frac{\mu^{(n)}_j n + \mu_j w}{n + w}, \qquad \sigma^{2,(n+1)}_j = \frac{\sigma^{2,(n)}_j n + \sigma^2_j w}{n + w}, \qquad n \leftarrow n + w$$

The scalar output statistics are accumulated the same way (`output_sum`, `output_sq_sum`) and are
recorded but not consumed by the protection ranking. Non-finite means are dropped rather than
stored: `update` takes `mean_val`, `sq_mean_val` and only adds them `if math.isfinite(...)`.

Two properties of this definition matter downstream:

- **$\mathbb{E}[x]$ is the exact object Card 1 needs.** The bias correction of §2.9 is a statement
  about the *expected* output, so the first moment is the sufficient statistic — no histogram of the
  activation is required.
- **$\mathbb{E}[x^2]$ is the exact object the dynamic axis needs.** A weight error $\Delta W$ enters
  the output as $\Delta W x$, whose expected squared magnitude over channels is
  $\sum_j \Delta W_{\cdot j}^2 \mathbb{E}[x_j^2]$ under an independence approximation. That is
  precisely the weighted Frobenius norm of §8.1.

### 2.9 Card 1 bias correction arithmetic

For a layer computing $y = Wx + b$, the quantized layer computes $y_q = W_q x + b'$. Matching the
expected outputs under the layer's own input distribution gives

$$\mathbb{E}[y] = W\mu + b, \qquad \mathbb{E}[y_q] = W_q\mu + b' \;\Rightarrow\; b' = b + (W - W_q)\mu = b - (W_q - W)\mu$$

so the correction is

$$\boxed{\;\Delta b = -\,(W_q - W)\,\mu_x\;}$$

and the converter stores `bias + Δb`. In code the sign is carried explicitly: `compute_int8_bias_delta`
returns `(W_dq - W) @ mu`, and the pending value is `-delta`. The correction is **additive and
static**: it moves the layer's mean output back to the unquantized mean, and it costs one bias
vector.

The derivation assumes the quantized weights act on the same input distribution as the float layer —
true at the same point in the network, false after a large upstream perturbation. It also assumes
$\mu$ is the right summary: a correction that matches the mean leaves the variance of the output
error untouched, so a layer whose error is dominated by high-variance directions gains nothing.

**Under ConvRot the correction is applied in the rotated basis.** The stored weight is
$W_{\text{rot}} = WH^\top$ and the packed reconstruction is $\hat{W}_{\text{rot}}$, so the error
$(W_q - W)$ is only meaningful in that basis — and the input moment must be rotated with the same
matrix:

$$\mu' = \mu H, \qquad \Delta b = -\,\big(\hat{W}_{\text{rot}} - W_{\text{rot}}\big)\,\mu'$$

Composing, $\Delta b = -(\hat{W}H^\top - WH^\top)(\mu H) = -(\hat{W}-W)H^\top H \mu = -(\hat{W}-W)\mu$,
i.e. the unrotated correction — the rotation cancels exactly **when both sides use the same matrix
and group size**. The code enforces the agreement by rebuilding $H$ from the layer's own recorded
group size (`layer_convrot_gs[module_key]`) and rotating `act_mean` with `rotate_weight` before the
delta. A layer that was not rotated gets no rotation of $\mu$, because it has no entry in
`layer_convrot_gs`.

For a 4-D `Conv2d` the contraction is over the input channel axis only:

$$\Delta b_o = -\sum_{i} \big(\hat{W}_{o,i,\cdot,\cdot} - W_{o,i,\cdot,\cdot}\big)\, \mu_i = -\left(\big(\hat{W} - W\big) \odot \mu\right)\text{ summed over } (1,2,3)$$

which is the `(err * mu.view(1,-1,1,1)).sum(dim=(1,2,3))` branch. Both branches reject a
shape mismatch (`mu.numel() != err.shape[1]`) instead of broadcasting, and the counter
`bias_corr_skipped_bad_shape` records it.

### 2.10 The HistMSE axis

The static axis does not look at activations at all. For one weight tensor it

1. builds a **weighted histogram** of the weight values with `bins = 4096`, weighting each sample by
   the layer's per-input-channel importance (DualMonitor's $\mathbb{E}[\lvert x \rvert]$ when
   available, otherwise $\lVert W_{\cdot j} \rVert_1$ as a proxy), so that the histogram counts
   channels the model actually uses more heavily;
2. for a candidate `amax`, quantizes each **bin centre** to the E4M3 grid at that `amax` and
   accumulates

$$\mathrm{MSE}(\text{amax}) = \sum_i H_i \left( q(x_i; \text{amax}) - x_i \right)^2$$

3. searches `amax` over $[0.5, 1.0] \times \max|W|$ with `num_candidates = 200` points, then refines
   three times by narrowing the bracket to $\pm\frac{1}{4}$ of its width around the best point
   (clamped to $[0.1, 1.2]\max|W|$), and reports the MSE at the best `amax`.

The score is taken with `scaled=False`, i.e. **a single per-tensor scale**, not the two-level scheme
— a deliberately simple grid, because the axis is used as a *ranking signal*, not as a prediction of
the INT8 error. Its value is that it is independent of the sampler: it separates layers whose weight
distribution is intrinsically hard to grid from layers that are easy, without spending a single
forward pass. The complement is that it cannot see how the error propagates (§3.3).

### 2.11 The composite ranking

Let $\mathcal{P}$ be the pool of INT8-converted layers that produced a histogram score (measured:
**153**), and $\mathcal{D} \subseteq \mathcal{P}$ the subset that also produced a dynamic-axis value
(measured: the layers with $\mathbb{E}[x^2]$ available). Both axes are replaced by **pool midranks**

$$r(x) = \frac{\tfrac{1}{2}\big(\#\{x' < x\} + 1 + \#\{x' \le x\}\big)}{|\mathcal{P}|} \in (0, 1]$$

with ties sharing the average midrank, so a layer's position — not its magnitude — is what enters the
composite. Layers in $\mathcal{P} \setminus \mathcal{D}$ receive the neutral value $r_{\text{dm}} = 0.5$.

Axis weights are derived from the **matched subset only**, so neutral entries cannot dilute the
spread that sets them:

$$d_{\text{dm}} = \frac{\operatorname{IQR}(r_{\text{dm}})}{\operatorname{median}(r_{\text{dm}})}, \qquad d_{\text{hist}} = \frac{\operatorname{IQR}(r_{\text{hist}})}{\operatorname{median}(r_{\text{hist}})}, \qquad w_\bullet = \frac{d_\bullet}{d_{\text{dm}} + d_{\text{hist}}}$$

and the composite is the weighted geometric mean

$$C(l) = r_{\text{dm}}(l)^{w_{\text{dm}}} \cdot r_{\text{hist}}(l)^{w_{\text{hist}}}$$

with a fallback to $w = (0.5, 0.5)$ when both dispersions are numerically zero, and to
$(0, 1)$ when no layer has a dynamic value at all. The ranking is $C$ descending; the run reverts the
first **M** layers.

The form is chosen so that neither axis can veto the other: a layer must rank high on **both** to
reach the top, a layer that is extreme on one axis alone is pulled toward the middle of the
geometric mean, and the exponent pair adapts to whichever axis actually spreads on this checkpoint.

### 2.12 The trajectory gate arithmetic

The gate runs the production sampler (`comfy.sample.sample`) twice per seed — once on the source
model, once on the pack — and compares the captured latents step by step:

$$\cos_i = \frac{\langle x_i^{\text{src}},\, x_i^{\text{pack}} \rangle}{\lVert x_i^{\text{src}} \rVert\, \lVert x_i^{\text{pack}} \rVert}, \qquad \Delta_{\max} = \max_{i \ge 1}\left(\cos_{i-1} - \cos_i\right)$$

The MSE printed next to each cosine is a **normalized** squared error,

$$\mathrm{MSE}_i = \frac{\lVert x_i^{\text{src}} - x_i^{\text{pack}} \rVert_2^2}{\lVert x_i^{\text{src}} \rVert_2^2}$$

not a mean over elements — so a value of `9.769e-03` means "0.98 % of the source latent energy",
which is the quantity comparable across seeds and resolutions.

Verdict order is fixed in code and matters: `bifurcated @step N` is tested **first**
($\Delta_{\max} > 0.05$), then `same-image` ($\cos_T \ge 0.98$), then `drifted (different image)`.
A seed whose final cosine is 0.99 but which crossed a discontinuity is reported as bifurcated, not as
same-image. The gate then applies

$$\text{PASS} \iff \overline{\cos_T} \ge 0.95 \;\wedge\; \#\{\text{bifurcated}\} = 0$$

and prints the verdict itself — unlike the Z-Image comparator, this script owns the rule.

### 2.13 What the pack does not contain

The absence of an object is as load-bearing as its presence, and every row below is checkable from
the artifact:

| Absent object | Consequence |
|---|---|
| A rotation matrix | The runtime rebuilds $H$ from `convrot_groupsize`; the pack carries the stamp and nothing else (§2.7). |
| A zero-point | Both quantizers are symmetric, so the dequant is one multiply; a zero-point would have to be stored per channel and read per forward. |
| A per-tensor `input_scale` | The ConvRot INT8 path does not quantize the activation; only the weight is quantized and the activation is rotated in the compute dtype. |
| The text encoder | MOSS-Image's Qwen3.5-9B is a separate file, loaded by `CLIPLoader` at `CLIPType.MOSS_IMAGE`; the DiT pack holds no text weights (measured: 0 non-diffusion keys). |
| A VAE | MOSS-Image has no embedded VAE; the latent is the artifact's output, and the gate compares latents. |
| An orphan scale for a protected layer | Reversion deletes the scale, the stamp and the metadata entry together (§5.4); measured 153 scales for 153 INT8 layers and 0 for the 32 protected ones. |

---

## 3. Why ConvRot INT8, and why the reverse protection

### 3.1 What the rotation buys

INT8 rounding with one scale per output channel spends its resolution on the largest magnitude in
the row. A weight matrix whose rows carry a few large entries therefore quantizes the many small
entries coarsely; the error is not uniform, and it is correlated with the directions the layer uses
least. An orthonormal rotation cannot change the total error energy available to a *fixed* grid, but
it **redistributes** the entries: a Hadamard rotation mixes each group of $g$ inputs, turning a
heavy-tailed row into a spread-out one, so the per-channel maximum and the typical magnitude move
closer together and the grid is used more evenly across the row. That is the whole mechanism — no
information is created, the error is moved to where the layer's own sensitivity is lower.

The identity of §2.3 is what makes the move free at runtime: the activation is rotated with the same
matrix, so the product is unchanged before quantization, and the only new work is one
$g \times g$ multiply per activation group.

### 3.2 Why channelwise on ConvRot layers

After rotation, a row of $W_{\text{rot}}$ is a mixture of $g$ original rows' worth of information,
and its magnitude profile is set by the **output** channel, not the input. A per-tensor scale would
then be dominated by the single largest output channel, and every other channel would quantize with
steps it does not need. The per-output-channel scale restores one degree of freedom per row, which
is exactly the degree of freedom the rotation preserved. This is why the converter's ConvRot branch
calls `pack_channelwise` unconditionally and why `--per_channel_int8` exists only for the *plain*
branch.

### 3.3 Why the ranking is two-axis

A static statistic (weight histogram MSE, kurtosis, outlier ratio) describes the **weight**; a
trajectory measurement describes the **effect** of the weight's error after the sampler amplifies it.
Neither alone is the right selector:

- A static selector can rank a layer high that the network never excites (its inputs are near zero,
  so its error never reaches the output) and rank low a layer whose small weight error is amplified
  by a long chain of residual blocks.
- A pure trajectory measurement on this family would be expensive: the MOSS-Image DiT has 185
  candidates and each substitution costs a full sampling trajectory, so a per-layer sweep is
  `185 × steps × seeds` forward passes before any protection decision.

The two-axis composite is the compromise the pipeline implements: the dynamic axis supplies the
"is this layer actually exercised, and with what magnitude" information from **one** calibration
pass (the hooks are free — they run while the model is loaded anyway), and the static axis supplies
the "is this weight intrinsically hard to grid" information for every converted layer, including
those whose activations were not captured. Both axes are then **ranked**, because their units are
incomparable (a relative error versus a weighted histogram MSE in weight units).

### 3.4 Why ranks and not raw values

The two axes live on different scales and have different tail behaviour: a relative error is bounded
below by 0 and can span orders of magnitude across layers, while a histogram MSE is bounded by the
weight energy. Averaging the raw values would let whichever axis happens to have the larger spread
dominate the ranking on every checkpoint. The midrank transform removes both the unit and the
tail shape, and the geometric mean then behaves like a soft AND: a layer must be high on both axes
to reach the top of the list.

The price is resolution: ranks discard the distance between adjacent layers, so two layers whose
dynamic errors differ by a factor of 10 but sit next to each other in the ordering are treated as
neighbours. That is acceptable here because the cut **M** is itself a coarse search value (§12), and
because the ranking's job is to find the top of the distribution, not to predict a layer's error to
three digits.

---

## 4. Architecture surface

### 4.1 The candidate set

The eligibility rule is stated once and used everywhere: a key under the detected prefix, ending in
`.weight`, with `ndim ∈ {2,4}` and a float16/bfloat16 dtype. There is **no structure blacklist** on
this family — no `first.`/`last.`/`mod.`/`norm`/`projector` exclusion list, no BF16-keep list on
particular block names. A layer is in or out by the four tests above, and `n` in the tag
(`s+32`) counts how many of the resulting candidates the ranking reverted.

### 4.2 The measured inventory

Measured on `Moody-Moss-Mix-V7.1_hswq_r128_1off_s32_convrot_int8.safetensors`
(5,657,523,266 B, 684 tensors):

| Quantity | Measured |
|---|---|
| 2-D `.weight` tensors | **362** |
| 4-D `.weight` tensors | **0** |
| Candidates (`ndim ∈ {2,4}` and float16/bfloat16 at conversion time) | **185** |
| INT8-converted layers in the pack | **153** |
| Protected (reverted to `bfloat16`) layers | **32** |
| Layers stamped `convrot: true` | **153** |
| Layers stamped plain `int8_tensorwise` | **0** |
| Stamp group sizes | **152 × 256**, **1 × 64** |
| 1-D norms (`bfloat16`) | 177 |
| Biases (`bfloat16`) | 16 |
| `uint8` stamps | 153 |
| `float32` scales | 153 |

`153 + 32 = 185` is the identity the tag encodes: the converter packs all 185 and then reverts 32.

The per-layer module set is uniform across the 42 transformer blocks — four 2-D weights each:

| Module | Shape $[O, K]$ | Role |
|---|---|---|
| `layers.N.proj.qkv` | `[9216, 3072]` | fused q/k/v (3 × 3072) |
| `layers.N.proj.o` | `[3072, 3072]` | output projection |
| `layers.N.proj.ffn_up_gate` | `[16384, 3072]` | fused gate/up (2 × 8192) |
| `layers.N.proj.ffn_down` | `[3072, 8192]` | feed-forward down |

plus, outside the blocks: `shared_block_modulation` `[18432, 3072]` (6 × 3072),
`video_head_modulation` `[6144, 3072]`, `text_embedder.proj` `[3072, 4096]`,
`text_embedder.blocks.{0,1}.{qkv,proj,ffn_up,ffn_gate,ffn_down}` (five each),
`time_embedding.0` `[3072, 256]`, `time_embedding.2` `[3072, 3072]`,
`video_embedder` `[3072, 128]`, `final_linear_video` `[128, 3072]`.

`42 × 4 + 17 = 185` accounts for every candidate; `17 = 1 (shared_block_modulation) + 1
(video_head_modulation) + 1 (text_embedder.proj) + 10 (text_embedder blocks) + 2 (time_embedding)
+ 1 (video_embedder) + 1 (final_linear_video)`.

### 4.3 Geometry read from the artifact

The converter detects the family by two keys and derives the whole configuration from their shapes;
the same derivation applied to the pack gives

| Field | Derivation in code | Measured |
|---|---|---|
| `dim` | `shared_block_modulation.weight.shape[0] // 6` | **3072** |
| `ffn_dim` | `layers.0.proj.ffn_up_gate.weight.shape[0] // 2` | **8192** |
| `num_heads` | `dim // 128` | **24** |
| `head_dim` | `q_norm.weight.shape[0]` | **128** |
| `num_layers` | max index over `layers.\d+.` + 1 | **42** |
| `text_dim` | `text_embedder.proj.weight.shape[1]` | **4096** |
| `latent_channels` | `video_embedder.weight.shape[1]` | **128** |
| `fused_qkv` | `layers.0.proj.qkv.weight` present | **True** |

The `// 6` and `// 2` are not guesses: `shared_block_modulation` emits six modulation vectors per
token and `ffn_up_gate` fuses the gate and up projections, so the divisors follow from what the
module must produce. Detection is **fatal on failure** — a file without
`shared_block_modulation.weight` aborts rather than producing a pack with the wrong geometry, and a
file with the first key but not `layers.0.proj.ffn_up_gate.weight` aborts with an explicit
"signature incomplete" error instead of guessing the feed-forward width.

### 4.4 No Conv2d on this family

The reference checkpoints hold **0** four-dimensional weights. The rotation branch for `Conv2d`
exists (`rotate_weight_conv2d`) and is exercised by unit-level tests, but on the artifacts measured
here it never fires: `ConvRot Conv2d: 0` in the run log. A MOSS-Image checkpoint with a convolutional
patch embedder would take the 4-D path unchanged; the 4-D branch permutes to `(O, kH, kW, I)`,
flattens the kernel axes, applies the same group-wise rotation along $I$, and permutes back — the
same matrix, the same divisor rule, a different index order.

### 4.5 Where the protection landed (measured)

The 32 protected layers on the reference pack are not spread uniformly. Measured:

| Module family | Count | Block indices |
|---|---|---|
| `layers.N.proj.ffn_down` | **16** | 24, 25, 26, 27, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40 |
| `layers.N.proj.o` | **15** | 25, 26, 27, 29, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41 |
| `text_embedder.blocks.1.ffn_down` | **1** | — |

Two facts follow and neither is a design choice:

- **The tail blocks dominate.** Blocks 24–41 hold 31 of the 32 protected layers and blocks 0–23 hold
  none; the remaining entry (`text_embedder.blocks.1.ffn_down`) sits outside the transformer stack.
  The composite ranking therefore found the late-block feed-forward and output projections to be the
  most error-sensitive on this checkpoint.
- **The two wide modules are the ones protected.** `ffn_down` ($K = 8192$) and `proj.o`
  ($K = 3072$) account for all 31 block-level entries; `qkv` and `ffn_up_gate` are protected zero
  times. A protection budget spent on `ffn_down`/`o` is a budget spent on the widest reductions.

A different checkpoint will produce a different set; the table is evidence that the ranking acts,
not a recipe.

---

## 5. The converter (`moss/hswq_convrot_int8_moss_v1.0.py`)

### 5.1 Pipeline order

The run is a single pass with four phases, and the order is load-bearing:

1. **Validation of the calibration contract.** `run_dual_monitor = keep_sensitive > 0 or
   bias_correction or (calib_file and clip_path)`. If the DualMonitor is required and either path is
   missing, the run raises before loading anything — a calibration-less DualMonitor path does not
   exist.
2. **Calibration (optional phase).** CLIP contexts are encoded and cached on CPU, the DiT is loaded
   with hooks, the trajectory sweep runs, the moments are collected, and the DiT is freed before the
   conversion pass. Measured coverage on the reference checkpoint: 185 layers.
3. **Conversion pass.** One loop over every tensor: non-diffusion → copy; fp32 candidate → copy;
   non-candidate → copy; candidate → rotate (if a group exists), quantize, write `weight`,
   `weight_scale`, `comfy_quant`, record the stamp and the two axis values.
4. **Reversion pass.** The composite ranking is computed from the recorded axes, the top **M** layers
   are restored to their source tensors, and — critically — their `weight_scale`, `comfy_quant` and
   metadata entries are **deleted**, so the pack contains no orphan scale for a float layer
   (measured: the 32 protected layers contribute no scale, no stamp, and no metadata entry).

Then the metadata block and the file write.

### 5.2 Detection

`_find_moss_key_prefix` probes three prefixes in order — `model.diffusion_model.`,
`diffusion_model.`, and the empty prefix — and requires both signature keys under the same one. The
detected prefix is stripped for boundary/stamp bookkeeping and re-attached when writing keys. This
matters because MOSS-Image checkpoints appear both with and without the ComfyUI wrapper prefix, and a
signature test against a raw key would silently miss every module in a prefixed checkpoint.

### 5.3 The per-tensor loop

```python
w_fp = tensor.float()
used_gs = convrot_group_size_for_features(int(w_fp.shape[1]), group_size) if enable_convrot else None
if used_gs is not None and tensor.ndim == 2:
    h = build_hadamard(used_gs, device="cpu", dtype=torch.float32)
    w_fp = rotate_weight(w_fp, h, used_gs); q, scale = pack_channelwise(w_fp)
    conf = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": int(used_gs)}
```

Four details are worth stating because they are where a re-implementation diverges:

- **The weight is cast to `float32` before the rotation.** The rotation and the amax are computed in
  `float32`; the source `bfloat16` never enters the multiply.
- **The rotation is applied to the float weight, then the rotated weight is quantized.** The reverse
  order (quantize then rotate) would rotate the *error*, which is not the same operator.
- **`used_gs` is stored per module key** (`layer_convrot_gs`), because Card 1 later needs to rotate
  $\mu$ with the same matrix — recomputing it from `in_features` would also work, and the explicit
  record is the safer of the two.
- **The scale is channelwise for both 2-D and 4-D ConvRot layers**, so the ConvRot tag and the scale
  shape always agree.

### 5.4 Reversion

```python
def _revert_to_original(rk, cscore, label):
    new_state_dict[rk] = state_dict[rk]                 # source tensor, exact bytes
    del new_state_dict[f"{mk}.weight_scale"]            # no orphan scale
    del new_state_dict[f"{mk}.comfy_quant"]             # no orphan stamp
    del quant_meta_layers[_meta_base_key(mk)]           # no orphan metadata entry
    bias_corr_pending.pop(mk, None)                     # no bias delta for a float layer
    converted_count -= 1
```

Reversion restores the **original tensor object** from the source state dict — not a dequantized
reconstruction — so a protected layer is bit-identical to the source checkpoint. Every derived object
is removed with it, which is what keeps `converted layers == stamped layers == scaled layers`
(measured: 153 = 153 = 153).

### 5.5 Metadata

```python
metadata = {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": quant_meta_layers})}
save_file(new_state_dict, output_path, metadata=metadata)
```

The metadata lists only the layers that survived as INT8, keyed by the stripped name. A later tool
that enumerates the pack's quantized layers therefore gets the post-reversion set, not the
pre-reversion one — which is the correct answer for a runtime that has to arm exactly what is packed.

---

## 6. DualMonitor calibration

### 6.1 CLIP contract

The calibration needs real text conditioning, and MOSS-Image's text encoder is a Qwen3.5-9B pack
read at `CLIPType.MOSS_IMAGE`. The contract in code:

- the CLIP is loaded on the **compute device**, encodes every calibration prompt, and is then
  unloaded before the DiT is loaded — so the two models never hold VRAM at once;
- the encoded context must be 3-D `(batch, seq, fused)` and its last dimension must equal the DiT's
  `txtlayers × txtdim` (`text_dim`, measured 4096); a mismatch raises with the CLIP-type hint rather
  than proceeding;
- contexts are moved to `bfloat16` and kept on **CPU**, one per prompt, and moved to the device per
  sample;
- a `torchaudio` stub is installed before `comfy.sd` is imported, because ComfyUI's audio VAE module
  imports `torchaudio` at module scope and a CUDA-mismatched build aborts before any CLIP load. The
  stub is process-local and never touches the ComfyUI tree.

### 6.2 Trajectory and timestep weighting

The sweep is deliberately small and deterministic:

| Item | Value |
|---|---|
| Calibration samples | `--num_calib_samples` (default 32) |
| Steps per sample | `--num_inference_steps` (default 25) |
| Latent shape | `[1, latent_channels, 32, 32]` (measured `latent_channels = 128`) |
| Per-sample seed | `42 + i` |
| Timestep | $t = \text{step} / \text{steps}_{\max}$ |
| Moment weight | $w = 1 - t$ |

The weight is the whole point of the sweep: at step 0 ($t = 0$) the sample is pure noise and the
activations carry no image structure; at the last step ($t \to 1$) the weight $\to 0$, because the
final steps of this sampler run at a very small effective noise level. Weighting by $(1-t)$
concentrates the moments on the middle-to-late portion of the trajectory, where the layer inputs are
the ones the layer will see during a real render. Because the weight enters the running mean as its
increment, a sample contributes in proportion to its own $(1-t)$, not equally across steps.

### 6.3 The EMA forms

The monitor's update is a weighted running mean with the weight as the increment (`w`), and the
channel moments use the same form:

$$\mu^{new} = \frac{\mu^{old} n + \mu w}{n + w}, \qquad n \leftarrow n + w$$

The first observation initializes the moment directly (`if self.channel_importance is None`), and a
shape change across observations is ignored rather than broadcast (`elif current_imp.shape ==
self.channel_importance.shape`). A `Linear` and a `Conv2d` with the same channel count produce the
same shape, so the guard is about architecture changes inside one model, not about dtype.

### 6.4 Coverage and what "185 layers" means

The run prints `Captured act means for N layers` at the end of calibration. Measured on the
reference checkpoint: **185** — every candidate produced a moment. That equality is not automatic:
a layer that never runs (an unused branch, a module the forward skips) produces no moment, and the
ranking then handles it as a **neutral** entry (rank 0.5) rather than dropping it from the pool
(§2.11). On this architecture every candidate is on the executed path, so the neutral population is
empty and both axes cover the full pool.

---

## 7. Card 1 bias correction

### 7.1 Derivation

§2.9 derives $\Delta b = -(W_q - W)\mu_x$ by matching the expected outputs. Three properties are
worth spelling out because they bound what the correction can do:

- **It corrects the mean, not the variance.** After correction the layer's expected output matches
  the float layer's; the fluctuation around that mean is still the quantized one. A layer whose error
  is mostly a constant offset (a bias-like error) is fixed almost entirely; a layer whose error is
  mostly random is barely affected.
- **It is exact only under linearity of the downstream.** The correction makes $\mathbb{E}[y_q] =
  \mathbb{E}[y]$ at that layer's output; the network's response to that output is not linear, so the
  correction is a first-order improvement, not a guarantee.
- **It costs one bias vector.** No runtime work, no extra tensor per layer.

### 7.2 Under ConvRot

The stored weight is rotated, so both the error and the input moment must be rotated, and the code
does exactly that: `layer_convrot_gs` records the group size used for the layer, the bias pass
rebuilds $H$ at that size, rotates `act_mean` with `rotate_weight`, and only then computes
$\Delta b$. The composition collapses to the unrotated correction (§2.9) **provided both rotations
use the same matrix and group size** — which is why the group size is carried per layer rather than
assumed global.

A layer that was packed plain (no valid group) has no entry in `layer_convrot_gs` and its $\mu$ is
used unrotated, matching its unrotated weight. The two cases are separated by the presence of the
entry, not by a heuristic.

### 7.3 The 4-D form

For `Conv2d` the contraction is over input channels only and sums over the kernel axes, giving one
scalar per output channel — the same shape as the layer's bias. A 4-D layer with a non-matching
`$\mu$` length is skipped and counted (`bad_shape`), never broadcast.

### 7.4 What it cannot correct

The delta is a single vector per layer, chosen to zero the **expected** error. It cannot:

- fix a layer whose quantized output has a large per-token variance;
- compensate for a downstream layer's amplification;
- substitute for protection — a layer whose error is large in a direction the data explores will
  still be wrong after the mean is shifted.

That is why Card 1 and `--keep_sensitive` are independent switches: the bias flag drops only the
delta, and the protection flag drives the ranking. Neither implies the other, and the converter
states this in its own help text.

### 7.5 Measured applicability

On the reference checkpoint the DiT carries **16** bias tensors, all `bfloat16`:

| Bias | Shape | Count |
|---|---|---|
| `shared_block_modulation.bias` | `[18432]` | 1 |
| `text_embedder.blocks.{0,1}.{qkv,proj,ffn_up,ffn_gate,ffn_down}.bias` | `[9216]`, `[3072]`, `[8192]`, `[8192]`, `[3072]` | 10 |
| `text_embedder.proj.bias` | `[3072]` | 1 |
| `time_embedding.{0,2}.bias` | `[3072]` | 2 |
| `video_embedder.bias` | `[3072]` | 1 |
| `video_head_modulation.bias` | `[6144]` | 1 |

The 32 transformer blocks' `qkv`, `o`, `ffn_up_gate` and `ffn_down` carry **no bias**, so a Card 1
run on this architecture corrects at most the 16 layers listed above, and the run reports
`no_bias` for every other candidate. The measured counters on the reference run were
`applied = 16`, `no_bias = 169`, `no_act = 0`, `bad_shape = 0` — i.e. every layer with a bias got a
delta and every layer without one was skipped for exactly that reason.

This is the structural difference from a family whose quantized blocks are bias-free: there Card 1
has no target at all, here it has sixteen.

---

## 8. The sensitivity ranking

### 8.1 The pool and the two axis values

For every layer the conversion pass already computes the reconstruction $\hat{W} = q \cdot s$, so the
error is available for free. The **dynamic axis** value is the activation-weighted relative error

$$e_{\text{dm}}(l) = \frac{\big\lVert (W - \hat{W}) \odot \sqrt{\mathbb{E}[x^2]} \big\rVert_F}{\big\lVert W \odot \sqrt{\mathbb{E}[x^2]} \big\rVert_F}$$

with $\sqrt{\mathbb{E}[x^2]}$ broadcast along the input-channel axis (`unsqueeze(0)` for 2-D, a
`view(1,-1,1,1)` for 4-D). A layer without a captured second moment does not enter
$\mathcal{D}$; it still enters the pool through the histogram axis.

The **static axis** value is the weighted-histogram MSE of §2.10, computed for **every** converted
layer — including the ones with no activation moment — so the pool is the full INT8 set.

### 8.2 Rank transform

Both axes are converted to pool midranks with ties sharing the average rank (§2.11). The transform is
computed once per axis over the relevant pool: the dynamic ranks over $\mathcal{D}$, the histogram
ranks over $\mathcal{P}$. A layer in $\mathcal{P} \setminus \mathcal{D}$ is then given $r_{\text{dm}} =
0.5$ — the middle of the rank range — so it competes on the static axis without being pushed to either
end by the absence of a measurement.

### 8.3 Weight derivation

The exponent pair is derived from the matched subset's own dispersion:

$$d_\bullet = \frac{\operatorname{IQR}(r_\bullet)}{\operatorname{median}(r_\bullet)}, \qquad
(w_{\text{dm}}, w_{\text{hist}}) = \left(\frac{d_{\text{dm}}}{d_{\text{dm}} + d_{\text{hist}}},
\frac{d_{\text{hist}}}{d_{\text{dm}} + d_{\text{hist}}}\right)$$

A relative interquartile range is used rather than a variance because the ranks are bounded and
often skewed; dividing by the median keeps the measure scale-free. If the two dispersions sum to
essentially zero the run falls back to equal weights, and if no layer has a dynamic value at all it
falls back to $(0, 1)$ — the histogram axis alone — which is the honest behaviour when the
calibration produced nothing to rank on.

The measured weights and the resulting top of the list are printed by the run
(`[Reverse ranking] … form=…, w_dm=…, w_hist=…`), so the pair that produced a given protection set is
readable from the log rather than inferred.

### 8.4 The composite

$$C(l) = r_{\text{dm}}(l)^{w_{\text{dm}}} \cdot r_{\text{hist}}(l)^{w_{\text{hist}}}$$

The geometric form makes $C$ a "soft minimum" of the two ranks: a layer at the 95th percentile on one
axis and the 5th on the other lands near the middle, while a layer at the 90th percentile on both
lands near the top. That is the intended semantics of "protect the layers that are wrong **and**
matter".

### 8.5 Neutral entries and what they cannot do

A neutral dynamic rank of 0.5 is a placeholder, not a measurement. On this architecture the neutral
population is empty (every candidate produced a moment), so the question does not arise; on a model
with a skipped branch it would. The code keeps the neutral entries **out of the weight derivation**
(the exponents come from the matched subset only) precisely so that a large neutral population cannot
flatten the dynamic spread that sets $w_{\text{dm}}$.

### 8.6 What M means

**M** is the number of layers the run reverts, taken from the top of the composite list. It is not a
fraction of the model and not a target size: it is a point on a discrete curve whose other coordinate
is the gate result. The measured pack in §10 used **M = 32** (`s+32`), which left 153 INT8 layers out
of 185 candidates. Raising M shrinks the INT8 set and grows the file; lowering it moves toward the
plain all-INT8 pack. §12 states how to pick it.

---

## 9. The trajectory gate

### 9.1 Fixed configuration

| Item | Value |
|---|---|
| Instrument | `benchmark/moss_int8_traj_compare.py` |
| Sampler | the production sampler, `comfy.sample.sample`, `denoise = 1.0` |
| Steps | `--steps`, default **25** |
| Resolution | `--width` / `--height`, default **1024 × 1024** |
| CFG | `--cfg`, default **1.0** |
| Sampler / scheduler | `--sampler euler`, `--scheduler simple` |
| Prompt | `--prompt`, default `masterpiece, best quality, 1girl, solo, standing, simple background`; `--negative` default empty |
| Text encoder | `--clip_path`, required: Qwen3.5-9B loaded on **CPU**, encoded, unloaded before any DiT |
| Latent | `[1, 128, H/16, W/16]` — the model's own latent format |
| Seeds | `--seeds`, default the 25-value list `42,137,849,2024,7391,18429,53082,149206,382715,826401,1938502,4710928,8391642,15820493,36192847,71058294,128491703,285039184,491730285,762019483,938174026,1409285713,2683910547,3851729406,4195820371` |
| Capture | a sampler callback records `x` and `x0` per step, on CPU, in `float32` |

The two models are run one after the other with the FP16 model unloaded before the pack is loaded,
so the comparison never holds two DiTs at once. Both arms use the **same** latent tensor
(`make_empty_latent` on the source model) and the **same** per-seed noise
(`comfy_sample.prepare_noise`), so a seed difference is the only difference.

### 9.2 Metrics

- **final cosine** — cosine between the last captured `x` of each arm.
- **final MSE** — the **normalized** squared error of §2.12, comparable across seeds.
- **max step drop** — the largest single-step decrease of the per-step cosine, and the step index
  where it happened.
- **x0 cosine** — cosine between the last step's predicted clean latent; recorded per row and in the
  `--out` JSON, printed with `--show-steps`.

### 9.3 Verdicts

| Verdict | Rule |
|---|---|
| `bifurcated @step N` | $\Delta_{\max} > 0.05$ — a discontinuity, i.e. a different picture rather than a degraded one |
| `same-image` | final cosine $\ge 0.98$ **and** no step crossed the bifurcation threshold |
| `drifted (different image)` | final cosine $< 0.98$ with no discontinuity — a coherent picture that is not identical |

The bifurcation test runs first (§2.12), so a high final cosine cannot mask a jump.

### 9.4 The gate

The script itself prints

```
GATE: mean >= 0.95 AND 0/<n> bifurcated -> PASS
```

with `n` the number of seeds actually run, and the same boolean is stored in the `--out` JSON as
`summary.pass`. The denominator is not fixed at 25: a run with `--seeds` of length 5 prints
`0/5`. Quoting a verdict without its denominator is therefore incomplete.

### 9.5 What the gate does not measure

- **It is not an image-quality measure.** A trajectory cosine compares two latents; two noise fields
  also correlate highly. Picture judgement is made by decoding and looking, never from this table.
- **It does not separate the error sources.** The pack carries both the ConvRot INT8 rounding of 153
  layers and the `bfloat16` exactness of 32 protected layers; the gate measures their **sum**.
- **It does not test the runtime.** The gate loads the pack through `comfy.sd.load_diffusion_model`,
  which is the stock ComfyUI path, so it does exercise the real dequant and the real ConvRot
  activation rotation. A pack that loads here but fails in a node graph would be a graph problem, not
  a pack problem.

---

## 10. Measured results

### 10.1 The two arms

Source: `benchmark result/score_moss_int8.txt`, tabulated in
`benchmark result/benchmark_moss_int8.md`. Both runs are on the same checkpoint and the same seed
list, one after the other in one session.

| Arm | Tag in the log | Mean final cosine | Min | Max | Same-image | Bifurcated | Wall / seed (FP16 → INT8) |
|---|---|---|---|---|---|---|---|
| **HSWQ ConvRot INT8** | `Moody-Moss-Mix-V7.1 1off s+32` | **0.99040** | **0.95654** | **0.99964** | **21/25** | **0/25** | 15.90 s → **8.44 s (+46.9 %)** |
| **Native ConvRot INT8** | `native convrot int8` | 0.98573 | 0.92045 | 0.99923 | 21/25 | 0/25 | 15.86 s → 7.03 s (+55.7 %) |

Mean final latent MSE (normalized, §2.12): **0.0192** for the HSWQ pack against **0.0286** for the
plain pack — a **0.0093** absolute reduction, **32.7 %** of the native mean. Per-seed, the HSWQ pack
is ahead on both cosine and MSE in **16 of 25** seeds, the plain pack in **9**, and no seed is mixed
(higher cosine but higher MSE, or the reverse).

Both runs print `GATE: mean >= 0.95 AND 0/25 bifurcated -> PASS`.

### 10.2 Per-seed structure

The verdicts are not identical between the arms, and the difference is informative:

| | Drifted seeds |
|---|---|
| HSWQ `s+32` | 1337, 2024, 9999999, 105829104 |
| Native | 1337, 849201, 9999999, 105829104 |

Seed **849201** returns to the same-image side under the HSWQ pack (0.94127 → 0.99328, MSE 0.1174 →
0.0135), while seed **2024** drifts under it (0.99650 → 0.97459, MSE 0.0070 → 0.0510). The two arms
therefore agree on three of the four drifted seeds and swap one, which is what a per-seed comparison
is for: a mean alone would have hidden both swaps.

The worst seed of each arm is also different: the HSWQ pack's minimum is **0.95654** (seed
105829104), the plain pack's is **0.92045** (seed 1337) — a **+0.0361** improvement in the tail.

### 10.3 What the table supports, and what it does not

1. **Bifurcation count.** Both arms measure 0/25. On this checkpoint the plain pack does not
   bifurcate either, so the table does **not** support a claim that the protection removes
   bifurcations here; that claim is checkpoint-specific and must be re-measured per checkpoint.
2. **Mean and tail separation.** The HSWQ pack is ahead on mean cosine (+0.00467), on mean MSE
   (−32.7 %), and on the worst seed (+0.0361) simultaneously. That combination is what a protection
   budget is supposed to buy.
3. **Speed.** The INT8 pack runs 46.9 % faster per seed than the source at identical settings; the
   plain pack runs 55.7 % faster. The protected layers are `bfloat16` in the HSWQ pack, so it is
   slower than the plain pack and faster than the source — the expected ordering, measured.
4. **What it is not.** These are trajectory numbers on one checkpoint. They are not an image-quality
   claim (§9.5) and they are not transferable: the ranking, `M` and the gate result are all
   checkpoint-specific.

### 10.4 The configuration the log records, and the part it does not

`score_moss_int8.txt` records the run tag, the 25 per-seed rows, the summary line, the gate line and
the average wall time per seed. It does **not** record the step count, the resolution, the CFG, the
sampler or the scheduler. Those values are the script defaults of §9.1, but a default is not a
record: the only run in this repository whose full protocol survives in a JSON is the earlier
V4.1 run (`benchmark result/moss_int8_traj_25.json`), which used `steps = 12`, `1024 × 1024`,
`cfg = 1.0`, `euler` / `simple`, the **canonical** 25-seed list starting `42,137,849,…`, and
measured `mean 0.97779 / min 0.92547 / 16 of 25 same-image / 0 bifurcated` on a different pack
(`…V4.1_00001__clean_convrot_int8`).

Two consequences, stated plainly:

- **The §10.1 table must not be mixed with the V4.1 row.** Different checkpoint, different pack,
  and a step count that the newer log does not state. They are two records, not one curve.
- **The seed list in the newer log is not the canonical list.** It reads
  `42,1337,2024,8888,12345,45678,98765,102030,246810,314159,555555,777777,849201,1048576,2847193,
  5928104,7182818,9999999,14285714,27182818,48151623,67391024,83910294,105829104,204858291`,
  which differs from the script default in every value after 42. The gate line's denominator is
  therefore 25 seeds of *this* list, and a new run that uses `--seeds` unset is not comparable to the
  table.

---

## 11. Pack size arithmetic (measured)

The file is the sum of its tensors plus the header. Measured from the `data_offsets` of
`Moody-Moss-Mix-V7.1_hswq_r128_1off_s32_convrot_int8.safetensors`:

| Component | Count | Bytes | Formula |
|---|---|---|---|
| INT8 weights | 153 | **4,512,546,816** | $\sum O \cdot K$ at 1 byte |
| INT8 scales | 153 | **5,341,696** | $4 \sum O$ at 4 bytes (one per output channel) |
| Layer stamps | 153 | **10,250** | compact JSON, ~67 B per layer |
| Protected 2-D weights | 32 | **1,138,753,536** | $2 \sum O \cdot K$ at 2 bytes (`bfloat16`) |
| 1-D norms | 177 | **569,344** | 2 bytes each |
| Biases | 16 | **200,704** | 2 bytes each |
| Tensor payload | — | **5,657,422,346** | sum of the six rows |
| Header (JSON) | — | **100,912** | key names, shapes, offsets, metadata |
| Length prefix | — | **8** | the `uint64` header length |
| **File** | — | **5,657,523,266** | payload + header + prefix, **0 B** difference |

Two derived numbers frame the cost of the conversion:

- The **same 185 layers** would occupy **10,163,847,168 B** at `bfloat16`, so the pack's share of the
  source payload is **55.60 %** — the 153 INT8 layers carry **4,512,546,816 B** where they held
  **9,025,093,632 B**, and the 32 protected layers stay at their full **1,138,753,536 B**.
- The **protection** of 32 layers adds **568,981,408 B** relative to packing the same layers as
  INT8 (weights, scales and stamps of those 32 layers: 569,376,768 + 393,216 + 2,144 B). The
  protected layers therefore occupy 1,138,753,536 B where they would have occupied 569,772,128 B —
  **10.06 %** of the file bought the mean/tail improvement of §10. The trade is stated in bytes here
  so it can be judged against §12.

The 1-D and bias rows are independent of M: norms and biases are never candidates. Only the weights,
scales and stamps move with the protection count, so protecting one more layer changes the file by

$$\Delta\text{bytes} = O\cdot K - 4O - s_{\text{stamp}}$$

— one extra byte per weight element, minus its per-output-channel scale and its stamp ($s_{\text{stamp}}
\approx 67$ B on this pack, the measured mean of the 153 stamps). Measured over the 32 protected
layers: $1,138,753,536 - (569,376,768 + 393,216 + 2,144) = 568{,}981{,}408$ B, i.e. **10.06 %** of the
file, is what the protection adds relative to packing the same 32 layers as INT8.

---

## 12. Choosing M

**M** is a per-checkpoint search value. The procedure that the pipeline supports:

1. Pick a starting M — on this family the measured reference point is **32** (`s+32`), which is the
   run in §10.
2. Build the pack with that M and run the gate on the **same** seed list, step count and resolution
   that the comparison table uses.
3. Accept the pack only if the gate passes **and** the measured mean/tail is at least as good as the
   plain pack's on the same checkpoint. The HSWQ pack is not allowed to be worse than the pack it
   improves on; a protection set that loses to no protection is a measurement failure, not a result.
4. Move M and repeat. Raising M trades size for tail behaviour; the curve is not monotone in any
   single number, so the decision is made on (mean, minimum, bifurcated count, bytes) together.
5. Record the adopted M, the mean, the minimum, the bifurcation count, the pack bytes **and** the seed
   list with the result. A number without its seed list is not a gate result.

Two constraints apply to the sweep itself:

- **The ranking is checkpoint-specific.** A protection set measured on one checkpoint must never be
  reused on another; the converter recomputes it per run, and the record of which layers were
  protected is printed per layer (`[keep_sensitive] … composite=… dm_rel=… hist_mse=… dtype=…`).
- **The gate is the arbiter, not the composite.** A high composite means "predicted to be
  error-sensitive"; only the gate says whether reverting those layers actually helped.

---

## 13. Forbidden mistakes and operational contracts

| Contract | Why |
|---|---|
| **Never reuse a protection set across checkpoints** | The composite depends on the weights and on the activations the model produces; a copied set protects the wrong layers. |
| **Never build a "hybrid" by re-quantizing a protected layer** | A protected layer is the **source** tensor, bit-identical. Re-deriving it from the INT8 reconstruction would make the pack worse than plain INT8 in the very layers chosen to be exact. |
| **Never leave an orphan scale or stamp** | Reversion must delete `weight_scale`, `comfy_quant` and the metadata entry. An orphan scale makes a float layer look quantized to any tool that enumerates the pack. |
| **Never rotate the quantized weight instead of the float weight** | The rotation must act on $W$, then the quantizer must see $W H^\top$ (§5.3). Rotating $q$ rotates the error. |
| **Never use tensorwise INT8 on a ConvRot layer** | The runtime dequantizes a ConvRot `Linear` per output channel; a scalar scale does not reconstruct the packed tensor (§2.5). |
| **Never apply Card 1 with an unrotated $\mu$ on a rotated layer** | The delta would be computed in the wrong basis; the rotation cancels only when both sides use the same $H$ (§2.9, §7.2). |
| **Never apply Card 1 to a pack whose INT8 base already carries a bias correction** | The lifted layers would carry two deltas. The native converter writes no correction, so its pack is the correct input. |
| **Never run the DualMonitor without both paths** | There is no calibration-less DualMonitor path; the converter raises instead of guessing moments. |
| **Never report a gate verdict without its denominator and seed list** | `0/25` and `0/5` are different claims, and the newer log's list differs from the script default (§10.4). |
| **Never call the trajectory cosine an image-quality measure** | It compares latents; identical noise correlates at 0.99. Decode and look. |
| **Never mix the V4.1 record with the V7.1 table** | Different checkpoint, different pack, and the newer log does not state its step count (§10.4). |
| **One process at a time** | Calibration, conversion and gate each hold a full DiT plus a text encoder; concurrent runs exhaust VRAM and can produce spurious failures. |
| **Never edit `ComfyUI-master/`** | It is the bundled runtime reference; the pipeline reads it, and a local edit invalidates every measurement taken against it. |

---

## 14. Key formulas and function map

$$\text{candidate} = [\text{prefix}] \wedge .weight \wedge \text{ndim} \in \{2,4\} \wedge \text{dtype} \in \{\text{fp16}, \text{bf16}\}$$

$$g = \max\{\,4^k : 4^k \le 256,\; 4^k \mid K \,\}, \qquad H_{4^k} = h_4^{\otimes k}\big/\sqrt{4^k}$$

$$W_{\text{rot}} = W H^\top, \qquad x' = xH, \qquad x'W_{\text{rot}}^\top = xW^\top \quad (HH^\top = I)$$

$$s_o = \frac{\max(\max_k \lvert W_{o,k}\rvert,\,10^{-6})}{127}, \qquad q_o = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{\operatorname{clamp}(W_o, \pm \text{amax}_o)}{s_o}\right), \pm 127\right), \qquad \hat{W} = q\,s$$

$$\Delta b = -(W_q - W)\,\mu_x \qquad (\text{ConvRot: } \mu_x \leftarrow \mu_x H,\; W \leftarrow WH^\top)$$

$$e_{\text{dm}}(l) = \frac{\lVert (W-\hat{W})\sqrt{\mathbb{E}[x^2]} \rVert_F}{\lVert W\sqrt{\mathbb{E}[x^2]} \rVert_F}, \qquad e_{\text{hist}}(l) = \sum_i H_i\big(q(x_i;\text{amax}^*) - x_i\big)^2$$

$$r(x) = \frac{\#\{x'<x\} + \tfrac{1}{2}\#\{x'=x\} + \tfrac{1}{2}}{|\mathcal{P}|}, \qquad w_\bullet \propto \frac{\operatorname{IQR}(r_\bullet)}{\operatorname{median}(r_\bullet)}, \qquad C(l) = r_{\text{dm}}^{w_{\text{dm}}}\, r_{\text{hist}}^{w_{\text{hist}}}$$

$$\cos_i = \frac{\langle x_i^{\text{src}}, x_i^{\text{pack}}\rangle}{\lVert x_i^{\text{src}}\rVert\,\lVert x_i^{\text{pack}}\rVert}, \qquad \mathrm{MSE}_i = \frac{\lVert x_i^{\text{src}} - x_i^{\text{pack}}\rVert_2^2}{\lVert x_i^{\text{src}}\rVert_2^2}, \qquad \text{PASS} \iff \overline{\cos_T} \ge 0.95 \wedge \#\{\text{bifurcated}\} = 0$$

| Function / argument | Role |
|---|---|
| `_find_moss_key_prefix(state_dict)` | family detection: `shared_block_modulation.weight` + `layers.0.proj.ffn_up_gate.weight`, under three candidate prefixes |
| `detect_moss_dit_config(state_dict, prefix)` | derives `dim`, `ffn_dim`, `num_heads`, `num_layers`, `fused_qkv`, `text_dim`, `latent_channels` from the shapes |
| `build_hadamard(size, device, dtype)` | normalized power-of-4 Hadamard, `float32`, cached |
| `convrot_group_size_for_features(n, preferred)` | the power-of-4 divisor rule (§2.4) |
| `rotate_weight(w, H, gs)` / `rotate_weight_conv2d(w, H, gs)` | offline rotation of a 2-D / 4-D weight |
| `pack_tensorwise(w)` / `pack_channelwise(w)` | the two INT8 quantizers (§2.5) |
| `run_card1_calib(...)` | CLIP encode → DiT hooks → trajectory sweep → moments |
| `DualMonitor.update(...)` | the per-channel moments and their EMA (§6.3) |
| `compute_int8_bias_delta(w_fp, w_dq, mu)` | Card 1 delta, 2-D and 4-D forms |
| `_pool_midranks` / `_true_median` / `_iqr` / `_derive_dm_hist_weights` / `_composite_dm_hist` | the ranking machinery (§2.11, §8) |
| `_histogram_mse_score(w, imp, hist_opt)` | the static axis (`scaled=False`) |
| `HSWQWeightedHistogramOptimizerFast(bins=4096, num_candidates=200, refinement_iterations=3)` | the histogram search used by the static axis |
| `convert_to_int8(...)` / `main()` | the CLI: `--model --output --per_channel_int8 --bias_correction --calib_file --clip_path --comfy_path --num_calib_samples --num_inference_steps --no-convrot --group_size --keep_sensitive` |
| `moss/native_convert_int8_moss.py` | the plain baseline: the same ConvRot INT8 pass with no calibration and no protection |
| `benchmark/moss_int8_traj_compare.py --fp16 --int8 --clip_path --comfy_path [--steps --seeds --width --height --cfg --sampler --scheduler --out --show-steps]` | the gate |
| `_cos` / `_mse` / `verdict` | the gate arithmetic (§2.12) |

---

## 15. Reproduction checklist

1. Confirm the checkpoint carries the signature (`shared_block_modulation.weight` and
   `layers.0.proj.ffn_up_gate.weight`); the converter aborts otherwise.
2. For a plain baseline: `moss/native_convert_int8_moss.py --model <src> --output <pack>`. Read
   `Converted layers:` and compare it against the candidate count before trusting the tag.
3. For an HSWQ pack: add `--calib_file`, `--clip_path` (Qwen3.5-9B at `CLIPType.MOSS_IMAGE`),
   `--comfy_path`, `--keep_sensitive M`, and optionally `--bias_correction`. Confirm the run prints
   `Captured act means for N layers` with N equal to the candidate count; a smaller N means some
   layers were never executed and will enter the ranking as neutral.
4. Read the printed ranking header — `form`, `w_dm`, `w_hist`, the pool size and the DM-real / DM-neutral
   split — and the per-layer `[keep_sensitive]` lines. The protection set is the top M of that list.
5. Confirm the pack's identity: `converted == stamped == scaled`, and
   `converted + protected == candidates`. On the reference artifact that is 153 = 153 = 153 and
   153 + 32 = 185.
6. Run the gate:
   `python benchmark/moss_int8_traj_compare.py --fp16 <src> --int8 <pack> --clip_path <clip> --comfy_path <comfy>`
   with **explicit** `--seeds`, `--steps`, `--width`, `--height`, `--cfg`, `--sampler` and
   `--scheduler` when the result is to be compared with an existing table — the script defaults are
   not a record of what an earlier run used.
7. Read the gate line together with its denominator, and the average wall time line. A mean without
   the bifurcation count, or a count without the seed list, is an incomplete record.
8. Record the adopted M, the mean, the minimum, the bifurcated count, the pack bytes and the seed
   list together. Bytes without a gate result, or a gate result without its configuration, is an
   incomplete record.
9. Decode and look at the images before making any statement about picture quality.
