# Reverse-Method Hybrid ConvRot NVFP4 (Z Image, v1.1) — Technical Guide

**Document version:** 1.1
**Date:** 2026-12-06
**Scope:** the Z-Image hybrid ConvRot NVFP4 pipeline, as implemented by:

| Stage | Script / Module | Output |
|---|---|---|
| Complete ConvRot INT8 pack | `Z_Image/native_convert_int8_convrot_zi.py` | all converted layers INT8, rotation stamped per layer |
| Per-layer trajectory impact | `Z_Image/diag_impact.py` | `impact/impact_<stem>.json` |
| Reverse hybrid pack builder | `Z_Image/gen_reverse_nvfp4.py` | `<model>_hswq_hybrid_nv<k>_convrot_nvfp4.safetensors` |
| `input_scale` calibration | `Z_Image/calib_input_scale_nvfp4.py` | `<model>_hswq_hybrid_nv<k>_convrot_nvfp4_calib.safetensors` |
| Acceptance gate | `benchmark/zi_convrot_nvfp4_traj_compare.py` | per-seed cosines, verdicts, gate verdict |
| Runtime loader | `ComfyUI-HSWQ-Loader-and-Tools` | ComfyUI load of the pack |

This document is **Z-Image-specific**. The SD1.5 forward top-$K$ counterpart is
[Diag Impact → Forward Top-K Hybrid Quantization (SD1.5, v1.1) — Technical Guide](Diag_Impact_SD1.5_v1.1_Technical_Guide.md),
the SDXL reverse hybrid counterpart is [Diag → Reverse Hybrid Quantization (SDXL, v1.1) — Technical Guide](Diag_Reverse_SDXL_v1.1_Technical_Guide.md),
and the operating procedure is [How to create Hybrid ConvRot NVFP4 from ConvRot INT8 (Z Image, Reverse Method)](How%20to%20quantize%20Z%20Image%20-%20Hybrid%20ConvRot%20NVFP4.md).
Measured results are in [Z-Image ConvRot Hybrid NVFP4 Benchmark Test Results](../benchmark%20result/benchmark_zi_nvfp4.md).

§2 derives every object the pipeline computes from the code itself — the Hadamard matrices and
where they differ, the rotation identity the runtime depends on, the INT8 dequantization the
builder inherits, the two-level NVFP4 scale scheme, the Tensor Core and parity arithmetic, the
calibration `amax` domain, the impact metric and the gate arithmetic — and states, for each, the
measured value it produces. Every later section is a consequence of §2.

---

## 1. What this pipeline is (one paragraph)

This pipeline builds a **4-bit hybrid** Z-Image DiT from a pack that is already quantized:
the input is the **ConvRot INT8 UNet** (every converted layer rotated and packed INT8, error
near zero), and the builder converts the **r** lowest-impact layers to NVFP4 in ascending
order of measured trajectory impact**. The ordering comes from `diag_impact.py`, which replaces
one layer at a time with its **true NVFP4 round-trip reconstruction** (E2M1 4-bit codes in
16-element blocks with a global scale, the same `comfy_kitchen` kernel that produces the
shipped artifact) and measures the terminal latent divergence $x_T$ of a full denoising
trajectory. Every measurement substitutes one layer into the **unquantized FP16 base** and leaves
the other layers exact, so the recorded number is that layer's own error contribution. The output
mixes two formats in one file — NVFP4 for the converted layers, ConvRot INT8 for the rest — and
loads in ComfyUI, where the `nvfp4` format is declared in core and the ConvRot activation
rotation for it is supplied by the HSWQ loader. When the
pack is calibrated (`input_scale` written per layer), the Blackwell Tensor Core W4A4 path runs;
without calibration the loader falls back to the parity (W4A16) path. Measured on 11 Z-Image
checkpoints and 220 seed runs, the hybrid reaches a **mean final trajectory cosine of
0.96025–0.97366 against 0.90049–0.94680 for native all-NVFP4**, with **0/20 bifurcated seeds on
every checkpoint** (native bifurcates on 4 seeds spread over 3 of the 11 checkpoints).

---

## 2. Mathematical foundations

### 2.1 Notation

| Term | Definition / Meaning |
|---|---|
| **candidate layer** | A ConvRot-eligible module of the Z-Image DiT that appears in the complete INT8 pack's `_quantization_metadata.layers`. The candidate set is read from the artifact, not guessed from module names, so it is exactly the set the runtime will arm. |
| **terminal latent $x_T$** | The latent produced after the last Euler step of the trajectory loop; the tensor the VAE would decode. |
| **pristine run $x_{\text{ref}}$** | The trajectory run of the **unquantized FP16 base** — `diag_impact.py` calls `load_zit_model(a.base, device, comfy_path, is_nvfp4=False)`. The INT8 pack is the *build* input; the measurement's zero point is the FP16 model. |
| **perturbed run $x_T(l)$** | The trajectory run where candidate $l$'s FP16 weight is replaced by its NVFP4 round-trip reconstruction, every other layer left at FP16. |
| **trajectory impact $\text{impact}(l)$** | $\dfrac{\lVert x_T(l) - x_{\text{ref}}\rVert_F^2}{\lVert x_{\text{ref}}\rVert_F^2}$ — one scalar per candidate layer and seed; the JSON stores the mean over seeds (§2.10). |
| **reverse order** | Candidates sorted **ascending** by $\text{impact}(l)$; the builder takes the first k as conversion candidates (boundary modules inside them are then skipped and are **not** back-filled, §4, §6.1). |
| **k** | The number of lowest-impact layers the run converts — the figure the tag carries (`nv<k>`, e.g. `nv100` = 100 layers; the Flux1 and Qwen Image runs write the same field as `rNNN`). A per-checkpoint search value, not a method constant. The converted count is at most k because of the boundary skip. |
| **boundary layer** | A module excluded from conversion regardless of its rank: `cap_embedder`, `x_embedder`, `final_layer`, `norm_out`, `t_embedder`, `context_embedder`. |
| **native NVFP4** | Every candidate 2D Linear of the `Z-Image-Turbo` profile (`layers.*`, refiners excluded by the Kitchen blacklist: `cap_embedder`, `x_embedder`, `noise_refiner`, `context_refiner`, `t_embedder`, `final_layer`) converted to NVFP4 by `Z_Image/native_convert_nvfp4_zi.py` — the comparison baseline. Blacklisted tensors are written back as `bfloat16`. The converter writes **no `input_scale`**, so a native pack runs parity (W4A16) by construction; "native" is used repo-wide in this sense. |
| **TC (W4A4)** | Blackwell Tensor Core GEMM: 4-bit weights against 4-bit activations scaled by the calibrated `input_scale` (§2.7). |
| **parity (W4A16)** | Stock ComfyUI GEMM in the compute dtype with the online activation rotation; the 4-bit weight is dequantized for the multiply (§2.8). |
| **gate** | Latent-trajectory comparison run by `benchmark/zi_convrot_nvfp4_traj_compare.py`: it prints per-seed cosines, per-seed verdicts and summary statistics. **The script itself prints no PASS/FAIL verdict** (§2.11); the acceptance rule is applied by the operator. |

### 2.2 The Hadamard matrix

Three code sites construct the rotation matrix, and they do not all construct the same one.

| Site | Construction | Used for |
|---|---|---|
| `Z_Image/native_convert_int8_convrot_zi.py` → `build_hadamard` | Kronecker power of `h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]`, then `h / size**0.5` | offline weight rotation of the INT8 pack |
| `benchmark/hswq_stack/zimage_nvfp4/zi_nvfp4_hadamard.py` → `build_hadamard` | same `h4` Kronecker power, float32 master cached and cast to the compute dtype | online activation rotation (TC and parity) |
| `Z_Image/calib_input_scale_nvfp4.py` → `_hadamard` | Sylvester recursion `h ← [[h, h], [h, −h]]`, then `h / n**0.5` | the rotation applied before the calibration `amax` |

Both constructors reject orders that are not powers of 4 (`size < 4`, `(size & (size - 1)) != 0`, `math.log(size, 4) % 1 != 0`) and build in float32 before any cast; the runtime docstring records that building the Kronecker product directly in float16 destroys ConvRot orthonormality. Measured in float64 on this machine for $n \in \{4, 16, 64, 256\}$: both matrices are symmetric ($H = H^\top$) and orthonormal ($H H^\top = I$) to $10^{-12}$. The two families are nevertheless different matrices — at order 4 the first rows are $[1,1,1,1]$ (Sylvester) against $[1,1,1,-1]$ (`h4`) — and the difference is not a permutation or sign change: $\mathbf{1}^\top H_4$ evaluates to $[2,0,0,0]$ for the Sylvester matrix and $[1,1,1,1]$ for the `h4` matrix. §2.9 states what that costs in the calibration.

### 2.3 The rotation, and the runtime contract

The offline converter rotates the weight, and the runtime rotates the activation with the same matrix and the same group size:

$$W_{\text{rot}} = W H^\top \quad\text{(group-wise along \texttt{in\_features})}, \qquad x' = x H$$

The runtime then multiplies the rotated activation against the stored rotated weight:

$$y = x' W_{\text{rot}}^\top = (xH)(WH^\top)^\top = x\,H H^\top\,W^\top = x W^\top$$

The identity holds because $H$ is orthonormal, and it is exact only when both sides use the same matrix and the same group size. This is why the pack stores **no rotation matrix** — only the stamp `convrot: true` with `convrot_groupsize` — and why the runtime rebuilds $H$ from that group size. In the parity path the loader additionally clears the kitchen `Params.convrot` flag at load (`_arm_convrot_after_ComfyUI_load`, `_clear_int8_qt_params_convrot`), because the kitchen INT8 dequantizer unrotates when that flag is set; leaving it set while the parity forward also rotates the activation would rotate twice.

### 2.4 Group-wise rotation along in_features

The group size is not a free parameter. `convrot_group_size_for_features(in_features, preferred=256)` returns the **largest power of 4 not greater than `preferred` that divides `in_features`**, and `None` when `in_features < 4` or no such group exists. The rotation reshapes to `(out, G, gs)` (weights) or `(-1, G, gs)` (activations) and right-multiplies each group by $H_{\text{gs}}$, so the rotation never mixes channels across a group boundary. When no valid group exists the layer is converted **without** rotation: the INT8 converter counts it as plain INT8, the NVFP4 converter as plain NVFP4 (`n_plain_nvfp4`), and the calibration reports `WARN: no valid Hadamard group ... (unrotated amax)`. The calibration helper `_group_size_for` implements the same rule, so the `amax` domain matches the weight rotation domain in group size.

### 2.5 The INT8 dequantization identity shared by converter and builder

The INT8 pack stores, per converted layer, `weight` (int8) and `weight_scale` (float32). `pack_channelwise` computes

$$\text{amax}_o = \max\!\left(\lvert W\rvert_o,\,10^{-6}\right), \quad s_o = \frac{\text{amax}_o}{127}, \quad q_o = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{\operatorname{clamp}(W_o, \pm\text{amax}_o)}{s_o}\right), \pm127\right)$$

with the reduction taken over every non-output axis, so the scale shape is `(O, 1)` for a 2D Linear and `(O, 1, 1, 1)` for a 4D Conv2d. The converter's own reconstruction is `weight_dq = q.float() * scale`, and `gen_reverse_nvfp4.py` repeats exactly that expression (`dq = (q.float() * s)`) before narrowing to bfloat16 for the NVFP4 quantizer. The INT8 → float step therefore introduces **no additional error** in the hybrid builder: the value handed to the 4-bit quantizer is bit-identical to the converter's own dequantized weight, rounded once to bfloat16. Dequantizing directly in bfloat16 would round before the 4-bit quantizer sees the value.

### 2.6 The NVFP4 two-level scale scheme and the `input_scale` formula

NVFP4 storage is two-level: an E2M1 code per element (largest representable magnitude `F4_E2M1_MAX`), an E4M3 block scale per 16 elements (`F8_E4M3_MAX`), and one per-tensor float32 scale. Measured on this machine: `F4_E2M1_MAX = 6.0`, `F8_E4M3_MAX = 448.0`, product `2688.0`.

| Tensor | Measured shape | Dtype |
|---|---|---|
| packed weight | `(rows, in/2)` where `rows` is the row count after padding to a multiple of 16 | `uint8` |
| block scale `_scale` | `(roundup(rows, 128), roundup(in/16, 4))` | `float8_e4m3fn` |
| per-tensor scale `_scale_2` | scalar `()` | `float32` |

`rows` is the row count returned by `TensorCoreNVFP4Layout.get_padded_shape`, which pads rows to a multiple of 16 (measured: `(100, 256) → (112, 256)`). The builder docstring describes the block scale as `[out, in/16]`; the measured layout pads the row count to a multiple of 128 as well (measured `(64, 256) → (128, 16)`), which is the shape the GEMM validates in §2.7.

The calibration writes the activation scale with the same quotient:

$$\text{input\_scale}_l = \frac{\max(\text{amax}_l,\,10^{-12})}{448 \times 6} = \frac{\max(\text{amax}_l,\,10^{-12})}{2688}$$

Measured on the weight side, `TensorCoreNVFP4Layout.quantize` produces a per-tensor `_scale_2` that equals `amax / 2688` to a relative difference of at most $9 \times 10^{-4}$ — for `amax = 4.34375` it returns `0.001617431640625` against the exact quotient `0.001615978`, and the returned value is exactly representable in bfloat16. The formula is therefore shared by both sides, with the weight scale stored at bfloat16 precision.

### 2.7 The Tensor Core arithmetic

`zi_nvfp4_forward._tc_forward_pooled` is the W4A4 path. In order:

1. `scale_a = ensure_act_scale(input_2d, act_scale)` — the checkpoint's `input_scale` cast to float32, or `ones(1)` when the key is absent.
2. `alpha = scale_a * scale_b` is computed once per module and cached on it (`_hswq_nvfp4_alpha`); both factors are static for a calibrated pack.
3. `quantize_nvfp4_act_pooled` calls the kitchen CUDA kernel with `epsilon = 0.0`, `hi_first = True` and `pad_16x` when the shape is not already a multiple of 16; its block-scale buffer is `(roundup(rows, 128), roundup(cols/16, 4))`.
4. `scaled_mm_nvfp4_pooled` validates that the packed $K$ dimensions agree, that $n \bmod 8 = 0$, and that the block scales have shape `(roundup(m, 128), roundup(k/16, 4))` and `(roundup(n, 128), roundup(k/16, 4))` with `block_length = 16` and $k = 2 k_a$, then calls `_C.cublas_gemm_blockwise_fp4` with the **weight first and the activation second**, `accumulate = False` and `alpha`.

The arithmetic the kernel realises is

$$y = \alpha \cdot \big(\hat{A}\,\hat{B}^\top\big) + b, \qquad \alpha = s_a s_b$$

where $\hat{A}, \hat{B}$ are the block-scaled 4-bit operands. The result is sliced back to `(orig_m, orig_n)` and reshaped with the logical `out_features`. CUDA-graph capture is **off by default** (`HSWQ_NVFP4_CUDAGRAPH=1` opts in, `_GRAPH_MAX_M = 512`); the fallback chain is pooled TC → `QuantizedTensor.from_float` + `scaled_mm_nvfp4_linear` → `F.linear` on dequantized operands, and every fallback is counted (`_DEQUANT_FALLBACKS`).

### 2.8 The parity arithmetic

`_make_convrot_parity_forward` rotates the activation with the `h4` Hadamard of the stamped group size and then calls the unmodified ComfyUI `Linear.forward`. The weight is dequantized by the stock path with `Params.convrot` cleared, so the operand is the rotated float weight $W_{\text{rot}}$ and the identity of §2.3 applies with a float operand on the weight side. The same wrapper arms **INT8 protect** layers of a hybrid pack (`_hswq_int8_convrot`), which is what keeps the INT8 half of a mixed pack in the same basis as its NVFP4 half. `require_convrot_parity_forward()` fails fast if a TC forward is still installed, and `register_nvfp4_addmm_handler()` registers `aten.addmm.default` for `TensorCoreNVFP4Layout` — without it, `F.linear` with a bias decomposes into an addmm that kitchen does not handle and both operands are fully dequantized.

### 2.9 The calibration `amax` domain, and the Hadamard it uses

The calibration hook rotates first and takes the running maximum second:

```python
x_f = x.detach().reshape(-1, int(m.in_features)).float()
if st["gs"]:
    x_f = _rotate_last_dim(x_f, int(st["gs"]))
amax = float(x_f.abs().amax().clamp_min(1e-12).item())
```

The activation is reshaped to 2D, cast to float32, rotated per group and reduced to a single scalar over the whole tensor, so the stored `amax` is a **global** maximum, not a per-row or per-group one. The group size comes from `_group_size_for(in_features, convrot_groupsize)`, the same rule as §2.4.

The matrix, however, is the Sylvester one (§2.2), while the weight side and the runtime use the `h4` Kronecker power. Measured in float64 with Gaussian inputs at $n = 256$ over 100 trials, the global `amax` of the rotated tensor differs between the two matrices:

| Quantity | Value |
|---|---|
| ratio `amax(h4) / amax(Sylvester)`, minimum | `0.864005` |
| ratio, mean | `1.018097` |
| ratio, maximum | `1.187229` |
| trials where `amax(h4)` is the larger | `54 / 100` |

The deviation has **no fixed sign** and reaches about $\pm 19\%$ at this group size, and the same non-equality was measured at $n = 4, 16, 64$. The calibration docstring states that the local rotation is "the same math as `native_convert_int8.build_hadamard`"; measured against the two source files, the group-size rule is the same and the matrix is not. The calibration therefore measures the `amax` of a differently rotated activation than the one the runtime quantizes. A scale that is too small clips the largest rotated activations in the W4A4 path; a scale that is too large leaves dynamic range unused. This guide records the measurement; changing the calibration matrix is a code change and is not made here.

### 2.10 What the impact metric measures and what it does not

`nvfp4_quant_error` round-trips the **FP16** weight through `TensorCoreNVFP4Layout.quantize` → `dequantize`, and `diag_impact.py` copies that reconstruction into the single candidate module, runs the trajectory and restores the original weight:

$$\text{impact}(l) = \frac{\lVert x_T(l) - x_{\text{ref}}\rVert_F^2}{\lVert x_{\text{ref}}\rVert_F^2}$$

Three properties follow from the code:

- **The measurement is per seed and averaged.** `--seed` accepts a comma-separated list; `impacts[l]` is the mean over the seeds that produced a finite value, and `impact_stats[l]` carries `mean`, `std`, `max`, `p95`, `n_seeds`, `per_seed` and `rank_per_seed`.
- **Rank stability is measured, not assumed.** `seed_rank_correlation` stores Spearman $\rho$ for every seed pair (`pairs`, `rho_min`, `rho_mean`) over the layers that completed on all seeds, with ties resolved by average ranks.
- **Non-finite results are dropped, not stored.** A run that raises is caught, and the value is appended only `if math.isfinite(imp)`. A layer that never produces a finite number therefore does not appear in `impacts` at all — it is not written as `nan`, and it cannot reach the builder's sort.

`x_ref_norm` is the squared Frobenius norm of the pristine terminal latent, used as the denominator of the metric. It is assigned inside the per-seed loop, so the value written to the JSON is the one belonging to the **last** seed, while each seed's `rel_mse` was computed against its own pristine run.

The shipped pack does not carry the FP16 weight: it carries the INT8 reconstruction of §2.5 round-tripped through NVFP4. The measurement therefore isolates the 4-bit transition, while the finished pack's error is that transition **plus** the INT8 dequantization error. The gate (§9) measures the total.

### 2.11 The trajectory gate arithmetic

The comparator compares two runs seed by seed on the per-step latents:

$$\cos_i = \frac{\langle x_i^{\text{fp16}}, x_i^{\text{quant}}\rangle}{\lVert x_i^{\text{fp16}}\rVert\,\lVert x_i^{\text{quant}}\rVert}, \qquad \Delta_{\max} = \max_{i \ge 1}\big(\cos_{i-1} - \cos_i\big)$$

with `BIFURC_DROP = 0.05` and `SAME_IMG_COS = 0.98`. The verdict order is fixed in the code: `bifurcated @step N` when $\Delta_{\max} > 0.05$, otherwise `same-image` when the final cosine is $\ge 0.98$, otherwise `drifted (different image)`. `_mse` is a mean over elements, not a sum. The summary prints `min`, `median`, `mean`, `max`, the sample standard deviation ($n-1$), a 95% confidence interval $1.959964 \cdot s/\sqrt{n}$, and the counts at $\ge 0.98$, $\ge 0.95$ and $< 0.90$. **No PASS/FAIL line is produced**; the acceptance rule (mean $\ge 0.95$ and zero bifurcated seeds) is applied by the operator, and §10 records which seed set and which attention mode the published table was produced with.

---

## 3. Why the reverse direction

### 3.1 Additivity requires a low-error anchor

Quantization error does not compose linearly in general: two layers perturbed together do not
produce the sum of their individual errors once the intermediate state leaves the neighbourhood
where the map is approximately linear. The reverse method buys additivity by measuring against
an **exact anchor**: the measurement substitutes one NVFP4 layer into the FP16 model and leaves
every other layer exact, so the recorded number is that layer's own contribution with no other
error term present. Under that condition $\text{impact}(l)$ behaves as a marginal cost, and
sorting is meaningful.

Forward top-$K$ (SD1.5) uses the same additivity argument from the other side: it starts at FP16
and asks which layers must stay pristine, one at a time. Both are single-layer measurements;
they differ in which end of the precision ladder is held fixed. What neither can do is measure a
**set**: the interaction term is not observed. The pipeline is designed so that the interaction
term stays small enough not to reorder the ranking, and the gate (§9) is what verifies it after
the fact.

### 3.2 Why FP16 cannot be the base for a 4-bit reverse build

A 4-bit target needs the intermediate dequantized float to be as close as possible to the value
the runtime will reconstruct. The INT8 pack already carries the rotation in its stamps
(`convrot`, `convrot_groupsize`), so the builder can dequantize in the rotated domain and hand
the rotated float to the NVFP4 quantizer, which stores it with `convrot: true` for the same
group size. Starting from FP16 instead would require re-deriving the rotation for every layer and
re-validating the group size — the same arithmetic, but with one more place for the rotation
domain to disagree with the runtime. A domain mismatch is not a degraded approximation — it is a
**different operation**: the weight is stored rotated (`convrot: true`, group 256) and the
runtime rotates the activation for the same group size, so the GEMM assumes both sides are in
the rotated basis. Feed it a weight outside that basis and the multiply computes a different
function of the input; the trajectory numbers then describe another model, not a quantization
error.

### 3.3 Why not "protect the important layers"

A conventional selector ranks layers by static weight statistics (histogram MSE, kurtosis,
outlier ratio, weight-space SVD). Those statistics describe the weight, not the **effect of the
weight's error on the output**, and they are blind to the amplification the sampler performs:
the same relative weight error can leave the terminal latent almost unchanged or destroy it,
depending on where the layer sits in the denoising chain. The reverse pipeline ranks by the
terminal state that the sampler actually produces, so the ordering already contains the
amplification.

---

## 4. Architecture surface: what is a candidate, and what is protected

Z-Image is a NextDiT-style single-stream DiT. Two properties shape this pipeline:

1. **The candidate set is the artifact's layer list.** `diag_impact.py` reads
   `_quantization_metadata.layers` from the complete INT8 pack with `safetensors.safe_open` and
   measures exactly those keys (L528-531). A layer that the INT8 conversion did not convert is
   not a candidate for NVFP4 either — the two formats are produced by the same eligibility rule,
   so the hybrid never contains a layer that has no measured ε at another precision.
2. **Boundary modules are excluded by name, not by rank.** `gen_reverse_nvfp4.py` skips any
   candidate whose stripped key contains `cap_embedder`, `x_embedder`, `final_layer`, `norm_out`,
   `t_embedder` or `context_embedder` (L89-92). These sit at the interface between the latent,
   the timestep embedding and the text conditioning; converting them changes the scale of the
   model's inputs and outputs rather than the computation inside it, and no amount of fidelity in
   the blocks compensates for a mis-scaled embedding.

Prefix handling matters for the same reason: Z-Image checkpoints come with different top-level
key prefixes across repacks, so the builder detects the prefix once (`_find_prefix`) and strips
it for boundary matching, then re-attaches it when writing keys (L82-102). A boundary check
against the raw key would silently miss every module in a prefixed checkpoint.

---

## 5. The measurement machinery (`Z_Image/diag_impact.py`)

### 5.1 The right quantizer: true NVFP4, not a proxy

```python
def nvfp4_quant_error(w):
    """TRUE NVFP4 quantization error via comfy_kitchen roundtrip
    (E2M1 x 16-element blocks + global scale): exactly the kernel that
    produces the shipped artifact. The old e4m3-per-256 proxy understates
    the error ~13x and flattens the ranking; do not fall back to it."""
    from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout as _NVFP4
    w2 = w if w.is_contiguous() else w.contiguous()
    qdata, params = _NVFP4.quantize(w2)
    return _NVFP4.dequantize(qdata, params)
```

The measurement must use the same quantizer the artifact will be built with. An
E4M3-per-256 simulation is a different quantization: its error magnitude is roughly an order of
magnitude smaller and its error is distributed more evenly, which **flattens the ranking** — the
top of the list stops separating from the middle, and the k cut lands on noise. The docstring
records the ratio (~13×).

### 5.2 Trajectory loop and the terminal-state metric

The loop is deliberately small and explicit so that the measurement is reproducible bit-for-bit
on the same GPU:

```python
def run():
    x = torch.randn(1, 16, 128, 128, device=device, dtype=torch.float16,
                    generator=torch.Generator(device).manual_seed(seed))
    sigmas = torch.linspace(1.0, 0.0, steps + 1, device=device)
    with torch.no_grad():
        for step in range(steps):
            out = model(x, sigmas[step:step + 1], embeds, None, attention_mask=None)
            if isinstance(out, tuple):
                out = out[0]
            x = (x + (sigmas[step + 1] - sigmas[step]) * out).to(torch.float16)
    return x
```

- **Explicit Euler** with a uniform sigma ladder from 1.0 to 0.0 in `steps + 1` points. The step
  is `sigmas[t+1] - sigmas[t]`, so the loop integrates the model's velocity directly; there is no
  scheduler table to keep in sync with the production sampler.
- **Fixed initial noise per seed** from a device-side generator: two runs that use the same seed
  start from identical $x_0$ bit-for-bit, which is what makes a per-layer difference meaningful.
- **A synthetic conditioning tensor**: `embeds = torch.randn(1, 256, 2560, device=device, dtype=torch.float16)`. The ranking is a property of the weights and the trajectory, not of a prompt, so no text encoder is loaded. The tensor is drawn from the **global** RNG without an explicit generator, which means it differs from process to process; the fixed part of the measurement is the per-seed initial noise, which does carry `generator=torch.Generator(device).manual_seed(seed)`. Real prompts are encoded only in the gate (§9), which loads the Qwen3-4B text encoder; the calibration (§7) does not encode prompts either.
- **Default resolution** `1×16×128×128` latent (the Z-Image latent shape), so no VAE and no image-space metric is involved anywhere in the pipeline.
- **Defaults** (`parse_args`): `--steps 12`, `--seed 42`, `--comfy-path ComfyUI-master`, `--repo-root None`. `--seed` is a comma-separated list; the stored impact is the mean over the seeds (§2.10).

The metric is the **terminal** state only:

$$\text{impact}(l) = \frac{\lVert x_T(l) - x_{\text{ref}}\rVert_F^2}{\lVert x_{\text{ref}}\rVert_F^2}$$

```python
def rel_mse(a, b):
    a = a.float().reshape(a.shape[0], -1)
    b = b.float().reshape(b.shape[0], -1)
    return float(((a - b) ** 2).sum() / (b ** 2).sum())
```

A step-by-step average would mix the early steps — where the latent is dominated by noise and
every layer's error looks similar — into the final number, diluting the layers whose error
actually reaches the decoded image. The last state is what the VAE sees, so it is what the metric
scores.

**What the measurement does and does not cover.** The substituted weight is the FP16 weight
round-tripped through NVFP4. The shipped pack instead carries the **INT8 reconstruction**
round-tripped through NVFP4, so the pack additionally carries the INT8 dequantization error of
the converted layers, which this measurement does not include. The ranking therefore measures
the 4-bit transition alone, while the hybrid's total error is that transition plus the INT8
error; the gate (§9) measures the total. Keep the two apart when reading a number:
`diag_impact.py` answers "which layer should lose the most bits", the gate answers "how good is
the finished pack".

### 5.3 Cost

For every seed the script runs one pristine trajectory and then one trajectory per candidate, so
the total is `len(seeds) × (1 + candidates)` runs of the full `steps`-step loop. `--steps` defaults
to **12**, the same value the gate uses (`parse_args`), so the ranking is measured at the
production trajectory length rather than a shortened one. `torch.backends.cudnn.deterministic` is
pinned to `True` and `cudnn.benchmark` to `False` for the whole measurement.

### 5.4 JSON contract

```json
{
  "x_ref_norm": 123456.75,
  "seeds": [42],
  "impacts": {
    "model.diffusion_model.<block>.<module>": 0.000123
  },
  "impact_stats": {
    "model.diffusion_model.<block>.<module>": {
      "mean": 0.000123, "std": 0.0, "max": 0.000123, "p95": 0.000123,
      "n_seeds": 1, "per_seed": [0.000123], "rank_per_seed": {"42": 1}
    }
  },
  "impacts_per_seed": {
    "model.diffusion_model.<block>.<module>": [0.000123]
  },
  "seed_rank_correlation": {
    "pairs": [], "rho_min": null, "rho_mean": null
  }
}
```

- Keys are the **artifact's** key form, with the `model.diffusion_model.` prefix kept when present;
  the builder strips the prefix itself (§6).
- `impacts` is the per-layer **mean** over the seeds that produced a finite value, and it is the
  only field the builder reads. `impact_stats` adds `std`, `max`, `p95`, `n_seeds`, the raw
  `per_seed` list and `rank_per_seed`; `impacts_per_seed` keeps the same raw lists without the
  statistics.
- `seed_rank_correlation` records the Spearman rank correlation between every pair of seeds over
  the layers that completed on all seeds, with `rho_min` and `rho_mean` as the summary. Ties are
  resolved by average ranks.
- `x_ref_norm` is the squared Frobenius norm of the pristine terminal latent. It is assigned inside
  the per-seed loop, so the stored value belongs to the **last** seed; each seed's own `rel_mse`
  was computed against its own pristine run (§2.10).
- **A layer that never produces a finite impact is absent from `impacts`** — the value is appended
  only `if math.isfinite(imp)`, so no `nan` is written and no non-finite entry can reach the
  builder's sort. A layer that raised on every seed is therefore missing from the file rather than
  present with an unusable value; compare `n_seeds` against `len(seeds)` to find such layers.
- The JSON is **checkpoint-specific**. It is never copied between models: the ranking is a
  property of the weights, the architecture and the trajectory, and only the first survives a
  copy.

---

## 6. The pack builder (`Z_Image/gen_reverse_nvfp4.py`)

### 6.1 Selection

```python
ranked = [k[:-len(".weight")] if k.endswith(".weight") else k
          for k, _ in sorted(imp.items(), key=lambda kv: kv[1])]
...
for L in ranked[:a.k]:
```

Ascending sort, take the first k. No weighting, no threshold, no per-block quota: one scalar
per layer, one cut. The k argument is the whole control surface, which is what makes the search
in §11 a one-dimensional sweep.

Three details of the loop matter when reading a build log:

- **The boundary skip does not back-fill.** `ranked[:a.k]` is a fixed slice, and a boundary module
  inside it is skipped (`SKIP (boundary layer)`), so the number of converted layers is at most k.
  The log prints the real count as `converted {n_conv} layers to NVFP4`; compare that number, not
  k, against the `input_scale` key count written by the calibration (§7).
- **The sort assumes finite values.** `sorted(imp.items(), key=lambda kv: kv[1])` orders whatever
  the JSON contains; because `diag_impact.py` never writes a non-finite impact (§5.4), the
  ordering is deterministic for a file produced by that script.
- **Key resolution is prefix-first, then raw.** For each layer the builder tries
  `prefix + L_stripped + ".weight"` and falls back to `L + ".weight"`; a layer whose key is in
  neither form is reported as `SKIP (not in sd)` and left untouched. `_find_prefix` probes
  `layers.0.attention.qkv.weight`, `blocks.0.attn.qkv.weight`, `cap_embedder.1.weight` and
  `x_embedder.proj.weight` under `model.diffusion_model.`, `diffusion_model.` and the empty
  prefix before falling back to a `startswith` scan.

### 6.2 Conversion of one layer

```python
q = sd[wk]            # I8 rotated
s = sd[sk]            # F32 [out,1]
dq = (q.float() * s)  # W_rot approx in fp32
w_for_q = dq.to(torch.bfloat16)
qdata, params = TensorCoreNVFP4Layout.quantize(w_for_q)
tensors = TensorCoreNVFP4Layout.state_dict_tensors(qdata, params)
```

- The INT8 pair `(q, s)` is dequantized in **float32** and only then narrowed to bf16 for the
  NVFP4 quantizer: dequantizing in bf16 would round the INT8 reconstruction before the 4-bit
  quantizer sees it, adding an error the pipeline never intended.
- The value handed to `quantize` is the **rotated** weight. The stamp written in the next block
  says so (`"convrot": True`, `"convrot_groupsize": 256`), and the runtime rotates the activation
  for the same group size. This is the one invariant that must hold across the builder, the
  calibration and the loader; §3.2 explains why a mismatch is catastrophic rather than marginal.
- `state_dict_tensors` is used rather than hand-built names so the packed layout, the block scales
  and the global scale all come from the same layout class the loader will read.

### 6.3 The layer stamp

```python
conf = {
    "format": "nvfp4",
    "convrot": True,
    "convrot_groupsize": 256,
    "orig_shape": [int(dq.shape[0]), int(dq.shape[1])],
    "in_features": int(dq.shape[1]),
    "out_features": int(dq.shape[0]),
}
sd[base_k + ".comfy_quant"] = torch.frombuffer(
    json.dumps(conf).encode("utf-8"), dtype=torch.uint8
).clone()
```

`orig_shape` is not decoration: packed NVFP4 storage is narrower than the logical width, and the
loader sizes the module from the stamp. With the stamp present the loader takes `orig_shape`
from the `comfy_quant` conf; without it the loader falls back to reconstructing the logical
width from the packed tensor (`packed_K × 2`), which is wrong whenever the storage is
16-padded — the module is then built with a width the GEMM never intended.

The same dict is recorded twice — under the prefixed key and under the stripped key in
`_quantization_metadata` (L124-125). The metadata block is what `diag_impact.py` reads to
enumerate candidates for a **later** build, so a hybrid pack can itself be used as the layer-list
source; the per-tensor stamp is what the runtime reads.

### 6.4 What is not touched

Layers outside the first k, boundary modules, and every key the builder does not recognize are
copied through unchanged (`sd` is loaded from the source and only modified keys are replaced).
A hybrid pack is therefore the INT8 pack with a subset of layers re-encoded — not a rebuild from
scratch.

---

## 7. `input_scale` calibration (`Z_Image/calib_input_scale_nvfp4.py`)

### 7.1 Rotate first, then take the amax

The header states the contract:

> The rotation MUST happen before amax ("rotate first, then amax"): the hybrid pack's weights are
> in the rotated domain, so an amax measured on unrotated activations is in the wrong basis and
> mis-scales the grid.

Concretely, each tracked module's input is reshaped to `(-1, in_features)`, cast to float32 and
rotated per group, and the running maximum is taken over the **rotated** activation with a single
scalar over the whole tensor (§2.9). A group size that cannot be formed for a layer is reported
and the rotation is skipped for it (`WARN: no valid Hadamard group ... (unrotated amax)`) rather
than silently using a wrong-basis value; the group-size rule is `_group_size_for`, the same
power-of-4 divisor rule as §2.4.

Two facts about the measurement setup:

- **The hooks sit on the FP16 base model.** The calibration loads `a.base` with
  `is_nvfp4=False`, attaches forward hooks to the Linear modules named in the hybrid pack's
  `_quantization_metadata`, and runs the trajectories on that unquantized model. The `amax` is
  therefore the activation statistic of the FP16 model at those modules.
- **The rotation matrix is not the runtime matrix.** The docstring says the local rotation is the
  same math as the converter's; the group-size rule is the same and the matrix is not (§2.2,
  §2.9).

### 7.2 The scale

```python
from comfy_kitchen.float_utils import F4_E2M1_MAX, F8_E4M3_MAX
denom = float(F8_E4M3_MAX) * float(F4_E2M1_MAX)
...
sd[f"{full}.input_scale"] = torch.tensor(
    max(v["amax"], 1e-12) / denom, dtype=torch.float32
)
```

$$\text{input\_scale} = \frac{\max(\text{amax},\,10^{-12})}{448 \times 6} = \frac{\text{amax}}{2688}$$

The denominator decomposes into the two maxima of the two-level scale scheme: **448** is the
largest value an E4M3 global scale can represent, and **6** is the largest magnitude an E2M1
FP4 code can carry. Their product bounds what one group can express, so dividing the observed
amax by it puts the largest activation element exactly at that upper limit — the dynamic range
of the grid is used in its entirety, with nothing wasted. The same quotient is the default
scale that `comfy_kitchen`'s `TensorCoreNVFP4Layout.quantize` computes for weights
(`scale = torch.amax(tensor.abs()) / (F8_E4M3_MAX * F4_E2M1_MAX)`), so the activation scale and
the weight scale follow one formula, and the GEMM's two `tensor_scale` factors (`scaled_mm_nvfp4`:
`y = (a @ b.T) * (tensor_scale_a * tensor_scale_b)`) stay in a shared range.

### 7.3 Calibration set

`--samples` defaults to 32 trajectories and `--steps` to 4, and `--prompts` accepts a UTF-8 file
of one prompt per line; a 16-entry synthetic list is used when the option is omitted, and the list
is repeated and truncated to exactly `--samples` entries. **The prompt text is never encoded.**
Each trajectory draws `embeds = torch.randn(1, 256, 2560, generator=manual_seed(42 + sample_idx))`
and starts from the same initial noise `torch.randn(1, 16, 128, 128, generator=manual_seed(42))`,
so the prompt file determines how many trajectories run, and the per-sample seed determines the
conditioning tensor. Coverage is printed as the run proceeds (`amax coverage: n/total`), and a
layer whose `amax` never rose above zero is reported as missing and dropped from the tracked set,
so no `input_scale` key is written for it — an uncalibrated layer is a fact to be stated, not a
layer to be left with a placeholder.

The output is written with `save_file(sd, a.out, metadata={"_quantization_metadata": json.dumps(meta)})`,
i.e. the hybrid's other metadata entries are not carried over. The layer keys are re-attached
with the prefix detected from the hybrid's own tensor names (`model.diffusion_model.`,
`diffusion_model.`, or none).

### 7.4 What happens without calibration

The loader decides the GEMM mode from the presence of `*.input_scale` keys (§8): a pack without
them never arms the TC forward at all, so it loads and is validated on the parity path. Forcing TC
on an uncalibrated pack (`HSWQ_ZI_FORCE_TC=1` or `--tc`) is the one configuration that produces a
meaningless result: `ensure_act_scale` then returns `ones(1)` and the measured cosine collapses —
the failure is in the scale, not in the weights.

Every gate run therefore states its GEMM mode, and `print_gemm_mode_summary()` prints

```
[HSWQ NVFP4] GEMM MODE: TC (W4A4 scaled_mm)
[HSWQ NVFP4] GEMM MODE: PARITY (W4A16 dequant GEMM)
[HSWQ NVFP4] GEMM MODE: mixed/unexpected (tc_hits=…, parity_fwd=…)
```

from the counters `scaled_mm_hits` (TC forward) and `parity_nvfp4_fwd` (parity forward). **Read
the third line carefully:** the parity counter is read through `parity.nvfp4_parity_stats()` and
the addmm counters through `addmm.nvfp4_addmm_stats()`, and neither function exists in
`benchmark/hswq_stack/zimage_nvfp4/`. Both calls raise `AttributeError` inside `try/except
Exception: pass`, so the parity count stays `0` and the addmm line prints zeros. A parity run
therefore reports `mixed/unexpected (tc_hits=0, parity_fwd=0)`, and the `PARITY (W4A16 dequant
GEMM)` string is not produced by the current code. The `TC (W4A4 scaled_mm)` line is still
reliable, because it depends only on the TC counter. The configuration of a number is never
inferred from memory; state which mode the run actually used.

---

## 8. GEMM modes and how they are selected

| Mode | Computation | Selected when |
|---|---|---|
| **TC (W4A4)** | Blackwell block-scaled FP4 GEMM (`scaled_mm_nvfp4_pooled` → `_C.cublas_gemm_blockwise_fp4`), activations quantized with `input_scale` (§2.7) | `zi_use_tensorcore(unet_path)` returns `True`: the checkpoint carries at least one `*.input_scale` key |
| **Parity (W4A16)** | stock ComfyUI GEMM in the compute dtype plus the online activation rotation; the 4-bit weight is dequantized for the multiply (§2.8) | `zi_use_tensorcore(unet_path)` returns `False`: no `input_scale` keys, or `HSWQ_ZI_FORCE_PARITY=1` |

- Auto-selection is a property test on the checkpoint, not a user setting.
  `checkpoint_has_input_scale` reads **only the safetensors header** and returns `False` on any
  error, so an unreadable checkpoint stays on the parity path.
- **The selection itself does not look at the GPU.** `zi_use_tensorcore` inspects the two
  environment variables and the checkpoint; `HSWQ_ZI_FORCE_PARITY=1` takes precedence over
  `HSWQ_ZI_FORCE_TC=1`, and both take precedence over the checkpoint probe. The hardware is
  checked separately: `nvfp4_tc_gate.probe_nvfp4_tc_support()` compares the compute capability
  against `(10, 0)` — `comfy_kitchen`'s `scaled_mm_nvfp4` minimum — and announces the result when
  the addmm handler is registered. The first `CUBLAS_STATUS_NOT_SUPPORTED` (or any message
  containing "not supported") calls `disable_nvfp4_tc`, which is permanent for the process and
  mutes the kitchen warning loggers. On Ada / Hopper / Ampere the TC forward can therefore be armed
  and then fall back to dequantized GEMM after the first failure; a gate number is only a TC number
  on a Blackwell GPU.
- Overrides exist for A/B work only: `--tc` / `--parity` on the benchmark set
  `HSWQ_ZI_FORCE_TC=1` / `HSWQ_ZI_FORCE_PARITY=1` (each clearing the other) before
  `apply_nvfp4_patches`. The decision function lives in
  `benchmark/hswq_stack/zimage_nvfp4/load_unet.py`; the loader package carries the same modules
  for the ComfyUI runtime.
- **A parity number is not a substitute for a TC number**, and the native baseline is parity by
  construction because a native pack carries no calibrated scales. State the mode with the result;
  §7.4 records what the mode line actually prints for each path.

---

## 9. The trajectory gate (`benchmark/zi_convrot_nvfp4_traj_compare.py`)

### 9.1 Fixed configuration

| Item | Value |
|---|---|
| Seeds | `42,137,849,2024,7391,18429,53082,149206,382715,826401,1938502,4710928,8391642,15820493,36192847,71058294,128491703,285039184,491730285,762019483,938174026,1409285713,2683910547,3851729406,4195820371` — the `--seeds` default is this list, and `--canonical-seeds` replaces whatever `--seeds` holds with the same 25 values from `CANONICAL_SEEDS`. **The table in §10 was not produced with this set** (§10). |
| Steps | 12 (the script default) |
| Resolution | 1024 × 1024 (`--width` / `--height`) |
| CFG / sampler / scheduler | 2.5 / euler / simple |
| Text encoder | `--clip_path` is **required**: the Qwen3-4B text encoder is loaded on CPU, encodes `--prompt` (default `masterpiece, best quality, 1girl, solo, standing, simple background`) and `--negative` (default empty), and is then unloaded and freed before any DiT is loaded. The gate is the only stage that encodes real prompts. |
| Attention | SA2 — pass `--attention sage2` (INT8 QK + FP8 PV, sm120 CUDA path). The default is `sdpa`, i.e. no attention patch. The patch is installed after the FP16 branch has finished, so it applies to the **quantized** model only and the FP16 baseline keeps baseline attention. |
| GEMM | TC — pass `--tc` on the calibrated hybrid; `--parity` forces the other path. Both set the environment overrides of §8. |
| Pack argument | `--quant` / `--nvfp4` / `--hybrid` are aliases of one `dest="quant_path"` argument |
| Per-step curve | `--show-steps` prints the per-step cosine/MSE table for both `x` and `x0`; without it only the final per-seed line is printed |

A seed is the only source of variation: both models start from the noise that seed produces, so
the comparison is paired seed by seed. The seed set, the step count and the attention mode are
all **explicit arguments** in a gate run, because each of them changes the numbers; a run that
relies on a default is not comparable to the table in §10.

### 9.2 Verdicts

| Verdict | Rule |
|---|---|
| `same-image` | final cosine ≥ 0.98 (`SAME_IMG_COS`, L670) and no step exceeded the bifurcation threshold |
| `drifted (different image)` | final cosine < 0.98 with no step exceeding the bifurcation threshold — a coherent picture that is not identical |
| `bifurcated @step N` | one step's cosine drops by more than 0.05 (`BIFURC_DROP`, L669): the trajectory jumps into another attractor, which is a different picture, not a degraded one |

The order of the tests matters: the bifurcation test runs first, so a seed whose final cosine is
above 0.98 but which crossed a discontinuity is reported as `bifurcated @step N`, not as
`same-image` (L693-698).

Bifurcation is the failure that matters. A run whose final cosine is 0.95 but which crossed a
discontinuity is a failed run; a run whose final cosine is 0.94 without a discontinuity is a
drifted image and may be acceptable. Averages hide this, so the count is reported and gated
separately.

### 9.3 Gate

The acceptance rule is **mean final cosine ≥ 0.95 AND zero bifurcated seeds**. Both conditions are
required; either one alone admits configurations that fail in the other. The comparator does not
evaluate it — it prints the per-seed rows, the summary statistics and the mode lines (§2.11,
§7.4), and the operator applies the rule. The seed count in the denominator is whatever the run
used, so quote it together with the verdict.

---

## 10. Measured results (11 checkpoints × 20 seeds)

Source: `benchmark result/score_zi_nvfp4.txt`, tabulated in
`benchmark result/benchmark_zi_nvfp4.md`. Every number below was re-read from those two files.

**The configuration this table was produced with, as recorded in the source files:**

| Item | Recorded value |
|---|---|
| Seeds per run | 20, in **two different sets**: `42,1337,7,2024,555,43,1458,9,2026,777,44,1338,8,2028,888,46,1587,12,2047,222` for `moodyWildMixZIBZID_v02` and `divingZImageTurbo_v70Fp16`; `42,137,5517,92048,371506,5293047,64820153,731509284,8426170395,9517038246,210987,6543210,98765432,1357924680,2468135791,3579246812,4680357923,5791468034,6802579145,7913680256` for the other nine checkpoints. Neither set is `CANONICAL_SEEDS`, so this table is not a 25-seed table. |
| Attention | `attention mode : sdpa` is printed for the first checkpoint; no other run in the file prints an attention line |
| GEMM mode | **not recorded** — the file contains no `GEMM MODE` line, so whether these runs used the TC or the parity path cannot be read from the record |
| Comparator | the file header reads `Deterministic per-step latent trajectory divergence (FP16 vs ConvRot Hybrid)`, which is the header `benchmark/zi_convrot_nvfp4_traj_compare.py` prints. `benchmark_zi_nvfp4.md` attributes the runs to `benchmark/zi_traj_compare.py`, whose own header reads `FP16 vs INT8` and whose pack argument is `--fp8`; the attribution in that report does not match the recorded output. |

A gate run that is meant to be compared against this table must state its own seed set, attention
mode and GEMM mode; the table itself does not pin them to SA2 or TC.

| Model | Hybrid k | HSWQ mean | Native mean | Δ | HSWQ bifurcated | Native bifurcated |
|---|---|---|---|---|---|---|
| moodyWildMixZIBZID_v02 | 99 | **0.96546** | 0.93505 | +0.03041 | **0/20** | 1/20 |
| moodyProMix_collectorsEdition | 100 | **0.96158** | 0.92672 | +0.03486 | **0/20** | 0/20 |
| moodyRealMix_xhsEdition | 100 | **0.97366** | 0.94680 | +0.02686 | **0/20** | 0/20 |
| zimageTurboByStable_2602 | 99 | **0.96242** | 0.92187 | +0.04055 | **0/20** | 0/20 |
| unstableRevolution_V3Fp16 | 100 | **0.96216** | 0.92187 | +0.04029 | **0/20** | 0/20 |
| gonzalomoZpop_insta2 | 100 | **0.96554** | 0.92187 | +0.04367 | **0/20** | 0/20 |
| divingZImageTurbo_v70Fp16 | 99 | **0.96107** | 0.93218 | +0.02889 | **0/20** | 0/20 |
| beyondREALITY_V30 | 100 | **0.96025** | 0.90049 | +0.05976 | **0/20** | 2/20 |
| 2127ZImageAsianUtopian_v40Turbo | 100 | **0.96558** | 0.91271 | +0.05287 | **0/20** | 1/20 |
| copaxTimeless_xplusZ13 | 100 | **0.96408** | 0.94334 | +0.02074 | **0/20** | 0/20 |
| unstablebastard_v14 | 100 | **0.96382** | 0.92822 | +0.03560 | **0/20** | 0/20 |

What the table supports, and what it does not:

1. **Bifurcation elimination.** 0/20 on every checkpoint — 0 bifurcated seeds in 220 runs —
   against 4 native bifurcated seeds spread over 3 checkpoints (`beyondREALITY_V30` 2/20,
   `moodyWildMixZIBZID_v02` 1/20, `2127ZImageAsianUtopian_v40Turbo` 1/20). This is the
   strongest statement in the table because the count is discrete.
2. **Mean cosine separation.** The hybrid's mean sits 0.02074–0.05976 above native on every
   checkpoint, and no checkpoint inverts the ordering.
3. **Latent MSE.** Mean final latent MSE falls by roughly 40–60% relative to native across the
   set (e.g. `moodyWildMixZIBZID_v02` 0.8584 against 1.6914).
4. **Worst case.** The worst seed in the whole set is `6802579145` on
   `2127ZImageAsianUtopian_v40Turbo`: native reaches a final cosine of **0.54584** (bifurcated at
   step 10) while the hybrid reaches **0.79572** on the same seed. The hybrid's per-checkpoint
   minima therefore span 0.79572–0.94122; a mean hides that tail, which is why the minimum is
   listed per checkpoint in the benchmark report.
5. **What the numbers are not.** They are **not** an image-quality claim. A trajectory cosine
   measures whether two runs produced the same latent; two noise fields would also correlate
   highly. Picture judgement is made by decoding and looking, never from this table.

`same-image` counts are low across the set: counting the verdict column of the benchmark report's
per-seed rows gives **60 of 220 runs (27.3%)** — the other 160 are `drifted`, and none are
bifurcated. A 4-bit DiT at these settings drifts, and the pipeline's claim is that it drifts
**without** crossing a discontinuity, not that it is indistinguishable.

---

## 11. Finding k

k is checkpoint-specific and the quality surface is **not a single cliff**: which seeds fail
changes with k, and quality can recover and fail again. The procedure is a sequential search:

1. Start at r90 and run the full chain (build → calibrate → gate).
2. If it passes (mean ≥ 0.95, 0/20 bifurcated), raise k by 10 and repeat. The answer is the
   **largest k that still passes**.
3. If it fails, lower k by 10 until it passes; that k is the answer.
4. Any k with a single bifurcated seed is rejected even when the mean passes.
5. Near an ambiguous boundary, sweep k ± 1–2: passing islands exist.

Reference curve for one checkpoint (`moodyProMix_collectorsEdition`, 20 seeds × 12 steps, measured
before the SA2 option existed, so **without** SA2 acceleration — kept as the TC-vs-parity ordering
only, and re-measured in SA2 + TC before shipping). The table is the one published in
`md/How to quantize Z Image - Hybrid ConvRot NVFP4.md`, Step 8. Its `nv100` and `native` rows are a
**different run** from the `moodyProMix_collectorsEdition` row of §10 (0.96033 against 0.96158,
and 0.91079 against 0.92672), so the two tables must not be mixed into one curve:

| Pack | k | mean | min | max | same-image | bifurcated | GEMM |
|---|---|---|---|---|---|---|---|
| nv90 | 90 | 0.95852 | 0.82504 | 0.98816 | 5/20 | 0/20 | TC (W4A4) |
| **nv100 (adopted)** | **100** | **0.96033** | **0.87123** | **0.98680** | **4/20** | **0/20** | **TC (W4A4)** |
| native | 180 | 0.91079 | 0.59021 | 0.96337 | 0/20 | **1/20** | PARITY (W4A16) |

The curve shows the shape the search has to handle: raising k from 90 to 100 bought +0.0018 mean
while the minimum rose +0.046, and the next step is where failures reappear. k is chosen at the
point where the mean stops paying for the extra bytes, and the minimum (the tail a user will hit)
is part of the decision, not a footnote.

---

## 12. Runtime and loader architecture

- **Layout.** NVFP4 storage is read through `comfy_kitchen`'s `TensorCoreNVFP4Layout`; the packed
  tensor plus its block scales and global scale reconstruct the rotated weight.
- **Runtime stack.** The benchmark runs the pipeline's own stack in `benchmark/hswq_stack/`
  (`zimage_nvfp4/`: `zi_nvfp4_forward.py`, `nvfp4_addmm_patch.py`, `nvfp4_comfy_parity.py`,
  `nvfp4_tc_gate.py`, `nvfp4_lora_bake.py`), inserted into `sys.path` by the benchmark itself; the
  loader package in `ComfyUI-HSWQ-Loader-and-Tools` carries the same modules for the ComfyUI
  runtime.
- **Rotation.** The stamp (`convrot: true`, `convrot_groupsize: 256`) makes the runtime rotate the
  activation online for the same group size. Nothing in the pack stores a rotation matrix.
- **Mode.** TC is armed by the presence of `input_scale`; otherwise the loader keeps the stock
  GEMM and the online rotation (parity). The mode is printed once per load.
- **Loader.** `ComfyUI-HSWQ-Loader-and-Tools` arms the Detect/Load/forward path and supplies the
  ConvRot activation rotation for the NVFP4 format; core declares the `nvfp4` format in
  `QUANT_ALGOS` and reads its packed weight and scales, but the rotation and the parity/TC
  selection are the loader's. Every number in §10 was measured on the HSWQ loader.
- **Placeholders.** In the shared NVFP4 stack, `arm_nvfp4_module`
  (`benchmark/hswq_stack/nvfp4/nvfp4_load.py`) sets `_hswq_nvfp4_scale_placeholder` on a module
  whose checkpoint carries no `input_scale`, and `ensure_act_scale_cached` reads that flag before
  falling back to a one-shot online `amax`. The Z Image stack does not go through that function:
  `zi_use_tensorcore` decides per checkpoint, and a pack without `input_scale` keys never arms the
  TC forward at all (§8). Inside the TC forward, a missing `input_scale` simply makes
  `ensure_act_scale` return `ones(1)` with no flag, which is the configuration §7.4 describes as
  meaningless. A parity run is never reported as a TC run because the mode line and the TC counter
  are the record.

---

## 13. Forbidden mistakes and operational contracts

| Contract | Why |
|---|---|
| **Never mix ranking sources across checkpoints** | The impact JSON is a property of the weights. A ranking measured on another checkpoint reorders the conversion and silently converts the wrong layers. |
| **Never build the hybrid from FP16** | The rotation domain comes from the INT8 pack's stamps; re-deriving it per layer adds a second place for the domain to disagree (§3.2). |
| **Never measure with a proxy quantizer** | The E4M3-per-256 proxy understates the error ~13× and flattens the ranking (§5.1). |
| **Never force TC on an uncalibrated pack** | The activation scale is a placeholder; the measured result collapses and the number is meaningless (§7.4). |
| **Never report a TC number measured off a Blackwell GPU** | The NVFP4 GEMM needs compute capability ≥ 10.0; below it the run is a parity run whatever the flags say (§8). |
| **Never judge a pack from a parity run when the target is TC** | Different computation, different number. State the mode with the result (§8). |
| **Never report a mean without the bifurcation count** | A high mean can hide a single discontinuous seed, which is a different picture (§9.2). |
| **Never call trajectory cosine an image-quality measure** | It compares latents; identical noise correlates at 0.99. Quality is judged by decoding and looking. |
| **Never edit `ComfyUI-master/`** | It is the bundled runtime reference; the pipeline patches at runtime only. |
| **One process at a time** | The measurement, the conversion and the gate each hold a full DiT; concurrent runs exhaust VRAM and can produce spurious failures. |
| **Never copy `impact/impact_<stem>.json` from another model** | Same as the first row: it is not a template. |
| **Never read the calibration `amax` as the runtime rotation domain** | The calibration rotates with the Sylvester Hadamard while the weight and the runtime use the `h4` Kronecker power; the measured `amax` differs by up to about ±19% at group size 256 with no fixed sign (§2.9). |
| **Never describe the §10 table as a 25-seed, SA2 or TC measurement** | The recorded runs used 20 seeds from two different sets, `sdpa` attention where the line is printed, and no `GEMM MODE` line at all (§10). |

---

## 14. Key formulas and function map

$$\text{impact}(l) = \frac{\lVert x_T(l) - x_{\text{ref}}\rVert_F^2}{\lVert x_{\text{ref}}\rVert_F^2} \qquad\text{(terminal state, one layer substituted, per seed)}$$

$$\text{order} = \operatorname{argsort}_{\uparrow}\,\overline{\text{impact}}(l), \qquad \text{candidates} = \text{order}[0:r], \qquad \text{converted} = \text{candidates} \setminus \text{boundary}, \quad |\text{converted}| \le r$$

$$W_{\text{rot}} = W H^\top,\quad x' = x H,\quad y = x' W_{\text{rot}}^\top = x W^\top \qquad (H H^\top = I)$$

$$\hat{W}_{\text{rot}} = \operatorname{bf16}\big(q \cdot s\big), \quad q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{W_{\text{rot}}}{s}\right), \pm127\right), \quad s_o = \frac{\max(\lvert W_{\text{rot}}\rvert_o, 10^{-6})}{127}$$

$$\text{input\_scale}_l = \frac{\max(\text{amax}_l, 10^{-12})}{448 \times 6} = \frac{\max(\text{amax}_l, 10^{-12})}{2688}, \qquad \text{amax}_l = \max \lvert x H_{\text{calib}} \rvert$$

$$y = \alpha\,\big(\hat{A}\hat{B}^\top\big) + b, \qquad \alpha = s_a s_b, \qquad k = 2k_a, \quad \text{block} = 16$$

$$\text{gate} = \left[\,\overline{\cos_T} \ge 0.95\,\right] \wedge \left[\,\#\{\text{bifurcated}\} = 0\,\right] \qquad\text{(operator-applied; the script prints no verdict)}$$

$$\Delta_{\max} = \max_{i \ge 1}\big(\cos_{i-1} - \cos_i\big) > 0.05 \Rightarrow \text{bifurcated},\quad \cos_T \ge 0.98 \Rightarrow \text{same-image},\quad \text{else drifted}$$

| Function / argument | Role |
|---|---|
| `diag_impact.py <base> <artifact> <out>` | base = FP16 DiT, artifact = complete ConvRot INT8 pack (candidate list), out = impact JSON |
| `--steps` / `--seed` (diag) | trajectory length (default 12) and the measurement seeds (default `42`, comma-separated list; the stored impact is the mean) |
| `nvfp4_quant_error(w)` | true NVFP4 round-trip through `TensorCoreNVFP4Layout` |
| `rel_mse(a, b)` | terminal relative MSE |
| `gen_reverse_nvfp4.py <k> <out_name> <src> <impact> [--out-dir]` | reverse hybrid builder |
| `_find_prefix` / `_strip_prefix` | checkpoint prefix detection for boundary matching and key writes |
| `calib_input_scale_nvfp4.py <base> <hybrid> <out>` | `input_scale` writer; `--samples` (32), `--steps` (4), `--prompts` |
| `zi_convrot_nvfp4_traj_compare.py --fp16 --hybrid --tc --attention sage2 --canonical-seeds --steps 12 --clip_path --comfy_path` | the trajectory gate (`--clip_path` and `--comfy_path` are required; `--canonical-seeds` selects the 25-seed set, `--seeds` alone defaults to the same list) |
| `benchmark/hswq_stack/zimage_nvfp4/nvfp4_tc_gate.py` | compute-capability gate for the TC path (`probe_nvfp4_tc_support`) |
| `benchmark/hswq_stack/zimage_nvfp4/zi_nvfp4_forward.py` | the forward that calls `scaled_mm_nvfp4_pooled` |
| `--tc` / `--parity`, `HSWQ_ZI_FORCE_PARITY` / `HSWQ_ZI_FORCE_TC` | GEMM mode selection |
| `benchmark/zi_traj_compare.py` | the 25-seed comparator referenced by the benchmark report |

---

## 15. Reproduction checklist

1. Build the complete ConvRot INT8 pack (`Z_Image/native_convert_int8_convrot_zi.py`).
2. `diag_impact.py <base> <int8> impact/impact_<stem>.json` — never reuse another model's file.
   `--comfy-path` defaults to `ComfyUI-master`, `--steps` to 12, `--seed` to `42`; pass a seed list
   when the ranking should be averaged over several trajectories, and check `n_seeds` per layer
   afterwards.
3. `gen_reverse_nvfp4.py <k> <name> <int8> <impact>` — start at r90. Read the
   `converted {n_conv} layers to NVFP4` line; the boundary skip makes that number smaller than k.
4. `calib_input_scale_nvfp4.py <base> <hybrid> <calib>` — confirm the `input_scale` key count
   equals the **converted** layer count from step 3, not k. `--samples` defaults to 32 and
   `--steps` to 4; the prompt file only sets the number of trajectories (§7.3).
5. Gate: `zi_convrot_nvfp4_traj_compare.py --fp16 <base> --hybrid <calib> --clip_path <clip>
   --comfy_path <comfy> --tc --attention sage2 --canonical-seeds --steps 12`; read the footer to
   confirm `[HSWQ NVFP4] GEMM MODE: TC (W4A4 scaled_mm)`. A parity run prints
   `mixed/unexpected (tc_hits=0, parity_fwd=0)` in the current code (§7.4), so the TC line is the
   one to look for.
6. If the gate fails, move k by 10 and repeat from 3; reject any k with a bifurcated seed.
7. Record the adopted k, the mean, the minimum, the bifurcation count **and** the pack size
   together, plus the seed set, the attention mode and the GEMM mode. A size without a gate result,
   or a gate result without its configuration, is an incomplete record.
8. Decode and look at the images before making any statement about picture quality.
