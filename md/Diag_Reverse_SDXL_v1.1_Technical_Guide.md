# Diag → Reverse Hybrid Quantization (SDXL, v1.1) — Technical Guide

**Document version:** 3.1
**Date:** 2026-12-06
**Scope:** the SDXL ConvRot INT8 reverse hybrid, as implemented by

| Stage | Script |
|---|---|
| V3.1 predicate (protection) | `sdxl/build_protect_list_sdxl.py` → `sdxl/quantize_sdxl_hswq_v3.1.py` |
| Trajectory impact (diag) | `sdxl/diag_impact_sdxl.py` |
| Reverse hybrid converter | `sdxl/gen_reverse_int8_sdxl.py` |
| Legacy converter (artifact-era) | `sdxl/gen_reverse_int8_sdxl_v1.1.py` |
| Automation driver | `sdxl/auto_reverse_int8_sdxl.py` |
| Gate | `benchmark/sdxl_int8_traj_compare.py` |

This revision is **SDXL-only**: the Krea2 counterpart is documented separately, and the Z Image NVFP4
variant has its own how-to.

**Companion documents:** [Trajectory-Sensitivity Impact Ranking — Technical Guide](diag_impact_trajectory_sensitivity_technical_guide.md)
(the universal theory: interaction terms, nonlinear amplification, marginal effects),
[How to quantize SDXL](How%20to%20quantize%20SDXL.md) (the CLI contract).

This document describes the **machinery**: what is measured, with which kernel, on which trajectory,
with which ranking contract, and how the hybrid file is written. §2 derives every object the
pipeline computes from the code itself (the Hadamard rotation, the two INT8 packers, the injected
reconstruction, the rotated-bias correction, the V3.1 statistics and the size identity); the
mathematics of *why* a per-layer scalar is only the first-order term of the sampling map — and why
the reverse method measures in the low-error regime — is in the companion theory guide.

---

## 1. What this pipeline is (one paragraph)

This is the **existing HSWQ SDXL selector extended with a reverse (trajectory-impact) step** — not a
replacement for it. The selector (calibration with **Dual Monitor hooks**, **weighted-histogram MSE
V4**, **full SVD**, the **300 MiB payload budget** and the key-pattern veto) still decides which layers
are protected and stay at FP16; that decision is the **V3.1 predicate**. The reverse step then measures
every layer the predicate left in the **pool** with a fixed-seed denoising trajectory, ranks them by
the drift that their own ConvRot-INT8 reconstruction causes, and converts the **k lowest-impact pool
layers to ConvRot INT8 in ascending impact order** — **every other layer, including the whole protected
set, stays at FP16** with the original dtype and size. The predicate supplies a **static** protection
from weight/activation statistics; the reverse step supplies the **dynamic** criterion (measured
trajectory propagation) for the remaining pool. The ranking is only trustworthy in the **low-error
regime**, where the interaction terms of the sampling map are negligible — which is why the conversion
is committed in ascending order and why the boundary of usability (the largest `k` that still passes)
is **measured, never extrapolated**.

## 2. Mathematical foundations

Every formula in this section is taken from the three scripts named in the table above; the code is
the definition and this section derives what the code computes.

### 2.1 Notation

| Term | Meaning |
|---|---|
| **candidate** | a ConvRot-eligible `Linear`/`Conv2d` of the base checkpoint (boundary layers excluded) — §4 |
| **pool** | the candidates that remain after the V3.1 predicate has protected its layers (with `--artifact v31`) — §6 |
| **protected set** | layers kept at FP16: the V3.1 predicate's set ∪ the pool layers above the k cutoff ∪ all non-matmul tensors |
| **`k`** | how many ranked pool entries the converter is asked to convert (a count, not a byte budget) |
| **converted** | layers actually written as ConvRot INT8 (≤ `k`: skips do not convert) |
| **impact(l)** | the trajectory divergence caused by quantizing layer `l` alone — §5 |
| **gate** | the deterministic 25-seed latent-trajectory comparison — §8 |
| $W\in\mathbb{R}^{N\times K}$ | one Linear's base weight (out-features $N$, in-features $K$) |
| $x\in\mathbb{R}^{K}$ | that layer's input activation for one token |
| $g$ | ConvRot group size, a power of 4 with $g\mid K$ (preferred 256) |
| $H_g\in\mathbb{R}^{g\times g}$ | the normalised regular Hadamard of order $g$ (§2.2) |
| $\mathcal H=\operatorname{diag}(H_g,\dots,H_g)$ | the block-diagonal rotation over the whole input axis (§2.3) |
| $W_{\text{rot}}$ | the rotated weight the pack stores |
| $W_q=Q\,\operatorname{diag}(s)$ | the INT8 reconstruction **in the rotated basis** (§2.6) |
| $\mu_{\text{rot}}=E[x\mathcal H]$ | per-channel mean of the **rotated** activation (§2.7) |

### 2.2 The Hadamard matrix

`build_hadamard` constructs the regular Hadamard of order $g=4^m$ as the $m$-fold Kronecker power
of the $4\times4$ seed, divided by $\sqrt g$:

$$
H_4=\begin{pmatrix}
 1& 1& 1&-1\\
 1& 1&-1& 1\\
 1&-1& 1& 1\\
-1& 1& 1& 1
\end{pmatrix},
\qquad
H_g=\frac{1}{\sqrt g}\,H_4^{\otimes m},\qquad m=\log_4 g .
$$

Three properties follow from the construction and the pipeline uses all three:

1. **Symmetry.** $H_4^{\top}=H_4$ and the Kronecker product of symmetric matrices is symmetric, so
   $H_g^{\top}=H_g$.
2. **Orthogonality.** Each row of $H_4$ has four $\pm1$ entries; two distinct rows agree in two
   positions and disagree in two, so their dot product is $0$ and $H_4H_4^{\top}=4I$. The Kronecker
   product multiplies: $H_gH_g^{\top}=\tfrac1g(H_4H_4^{\top})^{\otimes m}=\tfrac1g(4I)^{\otimes m}=I$.
3. **Norm preservation.** Every entry is $\pm1/\sqrt g$, so for any $v\in\mathbb R^{g}$,
   $\lVert vH_g\rVert_2^2=vH_gH_g^{\top}v^{\top}=\lVert v\rVert_2^2$.

`convrot_group_size_for_features(n, 256)` picks $g$ as the largest power-of-4 divisor of $n$ that is
at most 256 ($256\to64\to16\to4$) and returns `None` when there is none; the `math.log(gs, 4) % 1 == 0`
check in the loop is what restricts $g$ to powers of four, because only those orders admit the
Kronecker construction.

### 2.3 The rotation

`rotate_weight` reshapes $W$ to $[N, K/g, g]$ and multiplies each block on the right by $H_g^{\top}$:

$$
W_{\text{rot}}[n,(j,k)]=\sum_{k'}W[n,(j,k')]\,H_g[k',k],
\qquad\text{i.e.}\qquad
\boxed{\,W_{\text{rot}}=W\,\mathcal H^{\top}=W\,\mathcal H\,}
$$

(the last equality by symmetry). $\mathcal H$ is orthogonal because each block is, so
$W_{\text{rot}}W_{\text{rot}}^{\top}=W\mathcal H\mathcal H^{\top}W^{\top}=WW^{\top}$: the rotation
preserves the Gram matrix of the outputs.

For a Conv2d weight $[\,O,I,k_H,k_W\,]$ the code permutes to $[\,O,k_H,k_W,I\,]$, flattens to
$[\,O\,k_Hk_W,\,I\,]$, applies the same row rotation along $I$, and permutes back
(`rotate_weight_conv2d`): the rotation acts on the **in-channel** axis, the only axis the GEMM
contracts.

**Runtime contract.** The layer computes $y=xW^{\top}$. With the weight stored rotated the kernel
rotates the activation with the same $\mathcal H$:

$$
(x\mathcal H)\,W_{\text{rot}}^{\top}=(x\mathcal H)(W\mathcal H)^{\top}=x\,\mathcal H\mathcal H^{\top}W^{\top}=xW^{\top}.
$$

The pair (rotate weight, rotate activation) is the identity in exact arithmetic; every approximation
in the pipeline is a quantization inside this identity, never the identity itself. Storing a rotated
weight **without** its activation rotation computes $x\,W_{\text{rot}}^{\top}=x\,\mathcal H\,W^{\top}$,
a different function of the input (§15, "Un-rotating").

### 2.4 What the rotation does to the weight distribution

For one row $w\in\mathbb R^{g}$ the rotated row has components
$\tilde w_k=\tfrac{1}{\sqrt g}\sum_{k'}w_{k'}H_g[k',k]$: a sum of $g$ signed entries, so its
distribution is closer to Gaussian than $w$'s while the energy is unchanged (§2.2). Symmetric INT8
with step $\Delta=\text{amax}/127$ has per-entry error at most $\Delta/2$, so the **relative** error
of a row is governed by $\text{amax}_n/\lVert w_n\rVert_2$. Spreading the tail lowers that ratio,
which is what lets 127 levels carry signal across the whole row. This is the content of
"outlier elimination": not a smaller error bound, but a bound applied to a distribution that fills
the range.

### 2.5 The two INT8 packers

`quantize_int8_rowwise` (Linear, scale shape `[out, 1]`):

$$
\text{amax}_n=\max_k\lvert W_{\text{rot}}[n,k]\rvert\ \ (\text{floor }10^{-30}),\qquad
s_n=\frac{\text{amax}_n}{127},\qquad
q[n,k]=\operatorname{clip}\!\Bigl(\operatorname{round}\frac{W_{\text{rot}}[n,k]}{s_n},-127,127\Bigr).
$$

`quantize_int8_channelwise` (Conv2d, scale shape `[out, 1, 1, 1]`) is the same formula with the amax
reduced over every axis except the output axis and a floor of $10^{-6}$; the function also accepts a
2-D input and then returns the `[out, 1]` layout, but the pipeline calls it for 4-D only. The floor
difference is deliberate: a Linear row is short enough that a zero row must not produce a zero scale
($10^{-30}/127$ keeps the division finite), while the Conv2d path uses the larger floor for the same
reason on a different reduction shape.

Both packers write $(q, s)$ and the reconstruction is $q\cdot s$ — **in the rotated basis**. The
error of one entry is at most $s_n/2$, so the per-row error energy is at most $K\,s_n^2/4$.

### 2.6 What the diag injects, exactly

`convrot_int8_quant_error` returns `(q.float() * s.float())` with **no inverse rotation**:

$$
W_q = Q\,\operatorname{diag}(s) \qquad(\text{rotated basis}).
$$

The diag copies this tensor into `module.weight.data` and runs the **plain** module, so the perturbed
layer computes $x\,W_q^{\top}$ while the deployed layer computes $(x\mathcal H)\,W_q^{\top}$ (§2.3).
The injected layer therefore differs from the shipped layer by exactly one activation rotation, and
the measured $\varepsilon$ is the error of the **stored weight** against the **unrotated base
weight**, evaluated through an unrotated activation. The guide states this as the design choice: the
object injected is the object the file contains. The consequence for reading the ranking is in §5.3:
the number is a consistent, reproducible proxy for the layer's sensitivity to its stored quantization
error, not the deployed layer's output difference. The companion theory guide treats the
general question of basis choice.

For a Linear the packer is rowwise and the scale `[out, 1]`; for a Conv2d the packer is channelwise
and the scale `[out, 1, 1, 1]`. Layers whose $K$ has no power-of-4 divisor return `None` and are
skipped (`SKIP (no group)`).

### 2.7 The rotated-bias correction

The layer computes $y=(x\mathcal H)W_{\text{rot}}^{\top}+b$. With the quantized weight
$W_q=W_{\text{rot}}+\varepsilon_{\text{rot}}$ the layer computes

$$
\hat y=(x\mathcal H)(W_{\text{rot}}+\varepsilon_{\text{rot}})^{\top}+b
=y+(x\mathcal H)\,\varepsilon_{\text{rot}}^{\top}.
$$

The error term's expectation over the activation distribution is
$\mu_{\text{rot}}^{\top}\varepsilon_{\text{rot}}^{\top}$ with $\mu_{\text{rot}}=E[x\mathcal H]$ — a
constant vector, i.e. a bias. Subtracting it leaves the zero-mean fluctuation
$((x\mathcal H)-\mu_{\text{rot}})\varepsilon_{\text{rot}}^{\top}$. This is Card 1 in the rotated
basis:

$$
\boxed{\;\delta=\varepsilon_{\text{rot}}\,\mu_{\text{rot}}=(W_q-W_{\text{rot}})\,E[x\mathcal H],
\qquad b\leftarrow b-\delta.\;}
$$

`compute_bias_delta_rotated` is the formula verbatim (`err @ mu` for a Linear,
`(err * mu.view(1,-1,1,1)).sum(dim=(1,2,3))` for a Conv2d), and `collect_rotated_act_means` measures
$\mu_{\text{rot}}$ with a forward **pre-hook** that applies the layer's own rotation to the incoming
activation (`x @ H`, group size of that layer) and averages over every axis except the channel
axis:

$$
\mu_{\text{rot}}=\frac{1}{n_{\text{calls}}}\sum_{\text{calls}}\ \frac{1}{\prod_{d<D-1}n_d}\sum_{\text{leading indices}}(x\mathcal H),
$$

an unweighted mean over forwards (`acc[name] += m; count[name] += 1; means = acc / count`). The
correction is consistent because error and mean are both in the rotated basis: contracting
$\varepsilon_{\text{rot}}$ with the **unrotated** mean would pair a rotated matrix with an
unrotated vector and compute a different inner product.

### 2.8 The V3.1 statistics

The selector's `DualMonitor.update` records, per layer, four running means over calibration forwards
(recurrence $\bar v\leftarrow(\bar v\,C+v_{\text{cur}})/(C+1)$, $C\leftarrow C+1$):

| Quantity | Code | Formula |
|---|---|---|
| output sensitivity | `get_sensitivity` | $\operatorname{Var}(y)=E[y^2]-E[y]^2$ |
| channel importance | `channel_importance` | $E[\lvert x\rvert]$ per input channel |
| signed input mean | `channel_act_mean` | $E[x]$ per input channel |
| input second moment | `channel_act_sq_mean` | $E[x^2]$ per input channel |

The output moments are clamped to $\pm65504$ before accumulation and a non-finite pair is skipped, so
one divergent forward cannot poison the statistics. The FP16-protection score is then
`_measure_v4_mse_absmax_int8`: the V4 weighted-histogram optimizer's `estimated_mse` evaluated **at
the natural INT8 pack point (absmax)** with `search_range=(1.0, 1.0)` — the score ranks damage, it
does not choose a pack scale. The budget that caps the protected set is counted in
`_fp16_extra_bytes_vs_int8 = weight.numel()`: **one byte per weight element**, the INT8 footprint a
layer would cost if converted, so "300 MiB" is 300·2²⁰ elements.

### 2.9 Size identity

A converted layer stores $NK$ bytes of int8 plus $4N$ bytes of float32 scale; keeping it at FP16
costs $2NK$ bytes. The saving of one converted Linear is therefore

$$
\text{saving}(N,K)=2NK-(NK+4N)=NK-4N ,
$$

i.e. about one byte per weight, which is the "≈3.1 MB per layer" of §7.5 for the average SDXL layer.
A Conv2d stores the same with $N=O$ output channels and $K=I\,k_Hk_W$.

---

## 3. Why a trajectory criterion on top of the static predicate

Static per-layer measures (weight-histogram MSE, cosine similarity, SVD leverage) score a layer **in
isolation, in weight space**. The sampling map is not additive outside the infinitesimal limit: the
joint effect of quantizing many layers contains cross terms (which can be *negative* — error
cancellation) and second-order amplification, so a static scalar alone cannot rank layers for a real
quantization budget. The V3.1 predicate therefore fixes the *protection* (which layers must not be
quantized), and the diag step measures the **propagated** effect on the actual sampler trajectory, in
the regime where a single-layer measurement is meaningful.

Measured evidence for keeping both parts (reference checkpoint, 25-seed gate):

* the static predicate is effective up to its **300 MiB** payload budget; raising the static budget to
  500 MiB lowers the 25-seed mean into the **0.92** range (the budget starts protecting the wrong
  layers), and
* a pure dynamic selection over the whole candidate set (no static protection) already drops below
  0.96 at `k ≈ 570–590`, whereas the combination (static 300 MiB protection + dynamic selection of the
  pool) holds **0.96241** at `k = 670` (bias correction on).

Two operational consequences follow, and both are contracts rather than suggestions:

1. **The candidate set and the ranking must be re-measured for every checkpoint.** Rankings are not
   transferable between checkpoints.
2. **The pool must come from the predicate run on the same checkpoint** (`--artifact v31`), never from
   another model's artifact.

## 4. Candidate enumeration

Candidates are derived from the loaded `BaseModel` — the base checkpoint is the only input:

```python
for n, m in net.named_modules():                      # net = patcher.model (BaseModel)
    m.weight.ndim in (2, 4)      and                  # Linear / Conv2d only
    m.weight.shape[1] >= 4       and                  # at least one Hadamard group
    not is_boundary_layer(n)     and                  # boundary excluded (§4.1)
    convrot_group_size_for_features(shape[1], 256) is not None
```

`convrot_group_size_for_features(n, 256)` returns the **largest power-of-4 divisor ≤ 256 of `n`**
(256 → 64 → 16 → 4) and `None` if there is none; a layer with `None` is not ConvRot-convertible and is
never a candidate. Reference checkpoint: **788** candidates (794 2D/4D weights with `in ≥ 4` minus 4
boundary weights and 2 without an eligible group size).

### 4.1 Boundary layers (never candidates)

`input_blocks.0.0` (conv_in), `out.*` (conv_out), `time_embed.*`, `add_embedding.*`, `label_emb.*`
(matched after stripping the `model.diffusion_model.` / `diffusion_model.` prefix). They stay at their
original precision in every artifact this pipeline produces.

Both the diag script and the current converter (`gen_reverse_int8_sdxl.py`) use the same boundary
definition:

```python
_BOUNDARY_EXACT = ("input_blocks.0.0",)
_BOUNDARY_PREFIX = ("out.", "time_embed.", "add_embedding.", "label_emb.")
```

A name is stripped of the `model.diffusion_model.` or `diffusion_model.` prefix, then matched with
exact equality against `_BOUNDARY_EXACT` and with `startswith` against `_BOUNDARY_PREFIX`.

> **Note — the legacy converter differs.** `gen_reverse_int8_sdxl_v1.1.py` uses artifact-era substring
> patterns `conv_in.` / `conv_out.` / `time_embed.` / `add_embedding.` / `label_emb.` (a name is
> protected if it *contains* one of them). In ComfyUI SDXL checkpoints, `conv_in` is named
> `input_blocks.0.0` and `conv_out` is `out.2`, so `"conv_in."` fails to match `input_blocks.0.0` and
> `"conv_out."` fails to match `out.2`. In the production flow the ranked names come from the diag
> pool, which already excludes the diag boundary set, so the legacy converter's own filter rarely
> fires — but the two sets are **not** the same object. `gen_reverse_int8_sdxl.py` (the current
> converter) fixes this by using the exact/prefix matching scheme, and
> `auto_reverse_int8_sdxl.py` defaults to the current converter (use `--legacy-gen` only for
> artifact-era reproduction).

## 5. The measurement (diag)

### 5.1 The injection kernel

The injected value is the **reconstruction the production kernel would produce** for that layer:
`quantize → dequantize` in the rotated space, **without an inverse rotation** (§2.6). This is the object
the shipped file contains, so the measured error is the real on-device error of the stored weight, not
a proxy for a different packing.

```
Linear 2D :  w_rot = w @ Hᵀ                       (group-wise, group = gs)
             q, s  = per-output-channel INT8      rowwise  scale [out, 1]
Conv2d 4D :  w_rot = rotate along in_channels     (permute → flat 2D rotate → permute back)
             q, s  = per-output-channel INT8      channelwise scale [out, 1, 1, 1]
injected  =  q · s                                # W_q, rotated ; NO un-rotation
```

* `H` = normalized regular Hadamard matrix of size `gs` (`build_hadamard`: `kron` of the 4×4 base,
  divided by `√gs`).
* Linear: `scale = amax / 127`, `q = round(w / scale).clamp(−127, 127)`; amax clamped from
  below at `1e-30`.
* Conv2d: `scale = amax / 127`, `q = round(w / scale).clamp(−127, 127)`; amax clamped from
  below at `1e-6`.
* Because the shipped weights are stored **rotated** and the runtime rotates the activation online
  (`x_rot = x @ H`), injecting the rotated reconstruction is the correct single-layer model of the
  deployed computation. An un-rotated injection would model a different layer.

### 5.2 The trajectory

The impact is a property of *the trajectory*, so the trajectory definition is part of the contract.
SDXL is **epsilon-prediction with the DDPM sigma schedule**: a hand-rolled `σ ∈ [0,1]` Euler loop is a
flow-matching schedule and is **not** the production trajectory (it would bypass `model_sampling` /
`calculate_input`). The implementation therefore calls the **production sampler itself**:

```python
noise = comfy_sample.prepare_noise(latent0, seed, None)
comfy_sample.sample(patcher, noise, steps, cfg, sampler, scheduler,
                    positive, negative, latent0, denoise=1.0, callback=cb, seed=seed, ...)
```

* `latent0`: `zeros([1, 4, H/8, W/8])` on the intermediate device/dtype, then
  `comfy_sample.fix_empty_latent_channels(model, latent, 8, None)`.
* conditioning: CLIP positive/negative through `encode_from_tokens_scheduled(clip.tokenize(...))` —
  the same construction the gate uses.
* `cb` captures the **per-step latent** `x` (the callback's third argument) into a list; `x_ref` is the
  pristine run, `x_t` the run with one layer injected.
* `torch.backends.cudnn.deterministic = True`, `benchmark = False`.
* Defaults (and the production values): `--steps 25 --seed 42 --width 1024 --height 1024 --cfg 7.0
  --sampler dpmpp_2m --scheduler karras`.
* CLIP is freed (`del clip; torch.cuda.empty_cache()`) after building the conditioning and before the
  measurement loop, so peak VRAM is bounded to the UNet and its activations.

### 5.3 The impact value

$$
\text{impact}(l)=\frac{1}{T}\sum_{t=1}^{T}\frac{\lVert x_t(l)-x_{\text{ref},t}\rVert_F^2}{\lVert x_{\text{ref},t}\rVert_F^2},
\qquad
\texttt{rel\_mse}(a,b)=\frac{\sum_i(a_i-b_i)^2}{\sum_i b_i^2},
$$

computed by `rel_mse` on the flattened latents and averaged over the recorded steps with
`imp = sum(rel_mse(x_t[i], x_ref[i]) for i in range(len(x_ref))) / len(x_ref)`. `rel_mse` is
scale-invariant; the injection writes `module.weight.data` directly and is **restored in a
`finally` block** after every measurement, so each layer is measured against the same pristine
trajectory and the values are independent of the other layers' measurement state.

**What the number is.** With the injection of §2.6 the perturbed layer computes $xW_q^{\top}$ and
the pristine layer $xW^{\top}$, so $\text{impact}(l)$ is the trajectory drift caused by replacing the
stored weight's error $\varepsilon=W_q-W$ through an unrotated activation. It is a consistent,
reproducible ranking signal for "how much does this layer's stored quantization move the sampler";
it is not the deployed layer's output difference, which carries the additional activation rotation
of §2.3. The ranking is used only to order layers; the gate (§10) measures the deployed pack.

### 5.4 `--steps` is part of the ranking contract

`impact(l)` is a function of the trajectory, so **the number of denoising steps changes the ranking**.
Measured on the reference checkpoint: a ranking measured with a 25-step trajectory and one measured
with a 4-step trajectory select **different layer sets at the same `k`**, and the disagreement
concentrates at the `k` boundary. Consequently:

* fix `--steps` for the whole production line (`--steps 25`);
* never compare artifacts whose rankings were measured with different `--steps`, **and never expect
  two rankings measured on different machines to be identical** — the trajectory is a long chain of
  GPU kernels, and two runs with the same parameters on different hardware differ in every value
  (measured: the same 715 layers differ in all 715 values, ~0.2–4 % relative, between a local run and
  a cloud run).

What *is* machine-independent is the conversion itself: given the same layer set, the rotated INT8
weights and scales are **byte-identical** across machines.

### 5.5 The JSON contract

```json
{ "x_ref_norm": <float>,      // ‖x_ref‖²_F of the last step (denominator reference)
  "steps": <int>, "seeds": [<int>, ...], "cfg": <float>,
  "sampler": "<name>", "scheduler": "<name>",
  "base": "<absolute path of the measured checkpoint>",
  "impact_stats": { "<module.name>": { "mean": <float>, "std": <float>, "max": <float>,
                                       "p95": <float>, "n_seeds": <int>, "per_seed": [<float>, ...],
                                       "rank_per_seed": { "<seed>": <int> } } },
  "impacts_per_seed": { "<module.name>": [<float>, ...] },
  "seed_rank_correlation": { "pairs": [ { "a": <int>, "b": <int>, "rho": <float|null>, "n_layers": <int> } ],
                             "rho_min": <float|null>, "rho_mean": <float|null> },
  "impacts": { "<module.name>": <relative MSE>, ... } }
```

* `impacts[k]` is the **mean** over the seeds measured for that layer
  (`mu = sum(vals) / len(vals)`); `impact_stats` adds the population standard deviation
  (`var = Σ(v−mu)²/n`), the maximum, the p95 (`sorted[round(0.95·(n−1))]`), the per-seed list and the
  per-seed rank.
* `seed_rank_correlation` records the Spearman ρ of the per-layer impact vectors between every pair of
  seeds (`rho_min`, `rho_mean`): a low ρ means the ranking is seed-sensitive and a single-seed ranking
  should not be trusted at the `k` boundary.
* `x_ref_norm` is `‖x_ref,last‖²_F` — the denominator reference for the last step.
* Keys are `named_modules()` names **without** the `model.` prefix (i.e. `diffusion_model.*`). Ascending
  order = safest to convert. Progress prints every `--progress-every` layers (default 25:
  `[25/715] ...`); the first line can take minutes (checkpoint load + CLIP conditioning + pristine
  trajectory).
* A layer whose measurement raises is recorded as `NaN` and is **excluded** from `impacts_per_seed`
  (`if math.isfinite(imp)`), so it does not appear in `impacts` at all; the converter additionally
  drops any `NaN` value it finds (`math.isnan(v) → continue`). Either way a failed measurement can
  never enter the conversion set.

### 5.6 CLI

| Argument | Default | Description |
|---|---|---|
| `base` (positional) | *(required)* | FP16 SDXL checkpoint (full ckpt: UNet+CLIP+VAE) |
| `out` (positional) | `<repo>/impact/impact_<base-stem>.json` | Output impact JSON path; a bare filename is placed in `<repo>/impact/` |
| `--comfy_path` | *(required)* | ComfyUI-master root |
| `--steps` | `25` | Trajectory denoising steps |
| `--seed` | `42` | Trajectory seed (comma-separated for several) |
| `--width` | `1024` | Image width |
| `--height` | `1024` | Image height |
| `--prompt` | `"masterpiece, best quality, 1girl, solo, standing, simple background"` | Positive prompt |
| `--negative` | `""` | Negative prompt |
| `--cfg` | `7.0` | CFG scale |
| `--sampler` | `"dpmpp_2m"` | Sampler name |
| `--scheduler` | `"karras"` | Scheduler type |
| `--groupsize` | `256` | ConvRot Hadamard group size |
| `--artifact` | `None` | Candidate source: a pack path or the literal `"v31"` to run the V3.1 selector; without this flag every ConvRot-eligible layer is measured |
| `--protect_list` | `None` | JSON/txt of layer names excluded from measurement (kept at FP16) |
| `--limit` | `None` | Debug: limit the number of measured layers |
| `--progress-every` | `25` | Print progress every N layers |
| `--calib_file` | `None` | Calibration prompts (required with `--artifact v31`) |
| `--num_calib_samples` | `32` | Calibration samples for V3.1 |
| `--num_inference_steps` | `25` | Calibration steps for V3.1 |

## 6. The V3.1 predicate (static protection)

`sdxl/build_protect_list_sdxl.py` runs the permitted V3.1 selector over the base checkpoint and derives
the protection list from the pack it writes.

* It imports `sdxl/quantize_sdxl_hswq_v3.1.py` and calls its `main()` with
  `--input <base> --output <pack> --calib_file <prompts> --num_calib_samples N --num_inference_steps N
  --keep_ratio 0 --per_channel_int8 --convrot --no-bias_correction --comfy_path <root> --no-bench`.
  The selector runs the calibration (Dual Monitor hooks) and applies its weighted-histogram MSE V4,
  full SVD, the 300 MiB payload budget and the key-pattern veto.
* Pack path: `<base-dir>/<base-stem>hswq_r32_1off_convrot_int8_repro.safetensors`.
  Protect list: `<impact-dir>/protect_<base-stem>.json`.
* The protection list is derived structurally: `protected = candidates(base) − converted(pack)`.
  Being derived, it cannot drift from the selector's own decision — and any candidate the selector did
  *not* convert is by definition an FP16 layer of the pack.

`protect_<stem>.json`:

```json
{ "source": "<pack path>",
  "candidates": 788, "converted_by_v31": 717,
  "pool": ["...", "..."], "pool_count": 715,
  "boundary_in_pack": ["..."],
  "protected": ["...", "..."], "protected_count": 73,
  "protected_payload_mib": 294.84 }        // Σ(numel of protected weights) / 2^20
```

The payload is the selector's own accounting unit: **1 byte per weight element** (§2.8, the INT8
footprint the layer would cost if converted). Reference checkpoint: 73 non-boundary protected layers,
**294.84 MiB ≤ 300 MiB**, i.e. the budget was respected.

### 6.1 How the predicate enters the diag pool

With `--artifact v31`, `diag_impact_sdxl.py` runs the predicate as a subprocess and then measures
**only the pack's converted layers**:

```
pool = [ layers listed in the pack's _quantization_metadata.layers ]
       ∩ candidates                     # names not resolvable/eligible are skipped and counted
```

Reference checkpoint: 788 candidates − 73 protected = **715 measured pool layers**. This is the
mechanism that preserves the protection: a layer the predicate kept FP16 is not in the pool, so it can
never be selected by the ranking, so it stays FP16 in the hybrid.

`--artifact <path>` (a pack instead of the literal `v31`) does the same with any pack; `--protect_list
<json|txt>` excludes further names from the measurement; `--limit N` truncates the target list for
debugging. Operational detail: with `--artifact v31` an **existing** pack at the expected path is
reused (`--reuse-pack` is passed automatically) — delete the pack to force a re-run of the selector.

## 7. The reverse conversion (`gen_reverse_int8_sdxl.py`)

### 7.1 Ranking and target resolution

1. Read `<impact>.json`, sort the entries by value **ascending** (lowest impact first), drop `NaN`
   entries, strip a trailing `.weight` from the key. Log: `ranked layers available: <N>`,
   `converting: min(k, N) layer(s)`.
2. `k` is a **count of ranked entries**: `k = all` requests the whole pool. Entries that do not convert
   (see 7.2) do not consume a slot, so the final `converted:` count is `≤ k`.
3. Load the base checkpoint via `safetensors.safe_open` into an in-memory dict `sd` (all tensors;
   RAM ≥ 1× file size). The `plan` is built in a single up-front pass over `ranked[:k_req]`.
4. Resolve each diag module name to the checkpoint module key (`module_to_sd_key`): try
   `model.diffusion_model.<name>` and `diffusion_model.<name>`.

### 7.2 Skip classes (counted and printed)

| Skip | Condition | Meaning |
|---|---|---|
| not found | name does not resolve via `module_to_sd_key` | the impact JSON was not measured on this checkpoint |
| boundary/protected | name matches `_BOUNDARY_EXACT` or `_BOUNDARY_PREFIX` (§4.1) | boundary layers stay FP16 |
| shape/dtype | weight is not 2D/4D, or dtype not in `{fp16, bf16, fp32}`, or no eligible group size | not ConvRot-convertible |

The plan is built once; both calibration (if `--bias_correction`) and conversion iterate over the
same `plan`.

### 7.3 Rotation and quantization (identical kernel to diag)

$$
W_{\text{rot}}=W\mathcal H^{\top},\qquad
(q,s)=\begin{cases}
\texttt{quantize\_int8\_rowwise}(W_{\text{rot}}) & \text{Linear}\\[2pt]
\texttt{quantize\_int8\_channelwise}(W_{\text{rot}}) & \text{Conv2d}
\end{cases}
$$

```
stored: q (rotated), s          # weight_scale [out,1] / [out,1,1,1]
```

No inverse rotation is applied — the runtime rotates the activation online (§2.3). The rotation is
performed in float32 (`wf = w.float()`, `h` built in float32) and the code `(q, s)` is the same pair
the diag injects, so the converter and the measurer disagree only in what they do with it (store vs.
inject).

### 7.4 On-disk format of a converted layer

```
<mod>.weight        int8   Linear [out, in] / Conv2d [out, in, kH, kW]    # stored ROTATED
<mod>.weight_scale  f32    Linear [out, 1] / Conv2d [out, 1, 1, 1]
<mod>.comfy_quant   u8     {"format":"int8_tensorwise","convrot":true,"convrot_groupsize":N}
```

Every other tensor — including the whole protected set and all non-matmul tensors (norms, biases,
embedders) — is copied **unchanged** from the base (same dtype, same bytes). ComfyUI's mixed-precision
ops arm the quantized path per layer from the `.comfy_quant` marker, so one file carries both the
FP16-kept and the ConvRot INT8 layers.

File metadata:

```json
"_quantization_metadata": {"format_version":"1.0","layers":{"<mod>":{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}}},
"hswq_reverse_int8": {"base": "...", "impact": "...", "k_requested": 670, "converted": 670,
                      "groupsize": 256, "bias_correction": true, "bias_applied": 274}
```

The base's own metadata keys are preserved. `k_requested` and `converted` are recorded separately
because skips make them differ.

### 7.5 Size

Reference checkpoint: base **6.94 GB** (decimal) / 6.46 GiB. A converted layer drops roughly
**3.1 MB** on average — §2.9's $NK-4N$ bytes for a Linear, one byte per weight element. Measured
before the embedded VAE was removed (v2.3.7): `k = 670` → **4,875,339,410 B
(4.88 GB / 4.54 GiB)**. The pack is now about **0.16 GB** smaller than that (the embedded VAE is no
longer written: `first_stage_model.*` is deleted before `save_file`); measured after the change:
`k = 597` → **4,923,161,506 B (4.92 GB / 4.59 GiB)**.
Because `k` counts layers and not bytes, two artifacts with the same `k` can differ in size — the
size difference is exactly the difference in the *identity* of the converted layers.

### 7.6 CLI

| Argument | Default | Description |
|---|---|---|
| `k` (positional) | *(required)* | Number of layers to convert (ascending impact), or `'all'` |
| `out_name` (positional) | *(required)* | Output filename (created under `--out-dir`) |
| `base` (positional) | *(required)* | FP16 baseline SDXL checkpoint (full ckpt) |
| `impact` (positional) | *(required)* | Impact JSON from `diag_impact_sdxl.py` |
| `--out-dir` | `.` | Output directory |
| `--groupsize` | `256` | ConvRot Hadamard group size (power of 4) |
| `--bias_correction` | `False` | Collect rotated activation means and cancel INT8 bias shift |
| `--calib_file` | `None` | Calibration prompts (required with `--bias_correction`) |
| `--comfy_path` | `"ComfyUI-master"` | ComfyUI root (required with `--bias_correction`) |
| `--num_calib_samples` | `32` | Number of calibration samples |
| `--num_inference_steps` | `25` | Denoising steps per calibration sample |
| `--width` | `1024` | Calibration image width |
| `--height` | `1024` | Calibration image height |
| `--calib_seed` | `42` | Seed for calibration sampling |

## 8. Bias correction (`--bias_correction`)

ConvRot INT8 quantizes the **rotated** weight and the runtime rotates the activation online, so the
systematic output shift of a converted layer is the quantization error contracted with the mean rotated
activation (§2.7):

$$
\delta[o]=\sum_j(\,W_q-W_{\text{rot}}\,)[o,j]\;E[x_{\text{rot}}][j]
\qquad\longrightarrow\qquad
\text{bias}\leftarrow\text{bias}-\delta .
$$

Collection (`collect_rotated_act_means`):

* `--num_calib_samples` (default 32) passes of the **production sampler**
  (`dpmpp_2m` / `karras` / cfg 7.0 / `--num_inference_steps` 25) with seeds `calib_seed + i`
  (`--calib_seed` default 42 → 42, 43, …).
* Latent: `fix_empty_latent_channels` at `--width/--height`; conditioning: the **default prompt**
  (`masterpiece, best quality, 1girl, solo, standing, simple background`) as positive and the empty
  string as negative. The `--calib_file` list is read and truncated/repeated to `--num_calib_samples`
  entries, but the text that actually runs is the fixed default prompt: the list's own text does not
  enter the correction (the file only has to exist — otherwise `FileNotFoundError`).
* Forward **pre-hooks** on exactly the layers in the conversion plan rotate the incoming activation
  offline (`x_rot = x @ H`, group size of that layer) and accumulate the per-in-channel mean
  (2D: mean over all rows; 4D: mean over `(N, H, W)`); the model is then freed
  (`torch.cuda.empty_cache()`).
* `applied` when the layer has both a mean and an existing `.bias`; otherwise counted as
  `no_bias` (no `.bias` tensor) or `no_act` (no calibration mean).

Verification line: `bias correction: applied=<N>, no_bias=<N>, no_act=<N>`. Expect `applied > 0` and
`no_act = 0`; a non-zero `no_act` means the hooks never reached those layers (usually a module-name
mapping error) and the file is byte-equivalent to the uncorrected one. Bias correction is
**model-dependent** — measure both variants with the gate before shipping. For the reference
checkpoint: `k = 670`, bias on → `applied = 274`.

## 9. The precision reserve (what stays at FP16)

The FP16 set is the **complement of the converted set**, derived from the measurement, plus two
structural exclusions:

1. the **boundary** layers of §4.1, and
2. every tensor that is not a convertible matmul weight (norms, biases, embedders, …).

A pool layer that is not among the k lowest-impact entries keeps its original precision. Together with
the V3.1 protection this is the "precision reserve" that makes a reverse hybrid score above a uniform
INT8 pack at the same size.

**Measured invariant (reference checkpoint).** The predicate's protection is the pack's FP16 matmul
set: **77 layers** (73 non-boundary candidates + 4 boundary: `input_blocks.0.0`, `out.2`,
`label_emb.0.0`, `label_emb.0.2`). In the hybrids this pipeline produced (verified at `k = 670`), all 77
stayed FP16 with weights **byte-identical to the base**, and **0** protected layers were converted. The
protection is structural, not coincidental: the pool excludes them.

## 10. The gate

Acceptance is **not** decoded-image SSIM. It is the deterministic per-step latent-trajectory comparison
(`benchmark/sdxl_int8_traj_compare.py`): both models are sampled from **identical noise per seed** and
the per-step latent cosine is compared.

### 10.1 Protocol

1. **Load** the FP16 baseline with `output_vae=False`.
2. **Encode** conditioning (CLIP positive/negative) once from the FP16 model's encoder; reuse the same
   conditioning tensors for both models.
3. **Run** the FP16 model on all 25 seeds, capturing per-step latents (`x` and `x0` predictions) via a
   callback. Offload results to CPU, then free the FP16 model and VRAM
   (`gc.collect`, `unload_all_models`, `empty_cache`, `ipc_collect`).
4. **Load** the INT8 model (with quantized-op patches armed), run on the same 25 seeds with the same
   conditioning. Free the INT8 model and VRAM.
5. **Compare** offline on CPU: per-step cosine, final cosine, MSE, bifurcation detection.

### 10.2 Seeds

Seeds are a **fixed, hardcoded list of 25 integers** (not generated from a base seed):

```
42, 137, 849, 2024, 7391, 18429, 53082, 149206, 382715, 826401,
1938502, 4710928, 8391642, 15820493, 36192847, 71058294, 128491703,
285039184, 491730285, 762019483, 938174026, 1409285713, 2683910547,
3851729406, 4195820371
```

The list is overridable with `--seeds` (comma-separated).

### 10.3 Bifurcation detection

Bifurcation is detected by the **maximum single-step cosine drop**:

$$
c_t=\cos\bigl(x_t^{\text{int8}},\,x_t^{\text{fp16}}\bigr),\qquad
\text{max\_drop}=\max_{t}\bigl(c_{t-1}-c_t\bigr),\qquad
\text{bifurcated}\iff\text{max\_drop}>0.05 .
$$

```python
BIFURC_DROP = 0.05
max_drop = max over consecutive step pairs of (step_cos[i-1] - step_cos[i])
bifurcated = (max_drop > 0.05)
```

This detects a sudden trajectory jump between consecutive denoising steps — the quantized model falls
into a different attractor basin, producing a different picture entirely (not gradual degradation).

### 10.4 Per-seed verdict

| Priority | Condition | Verdict |
|---|---|---|
| 1 (highest) | `max_drop > 0.05` | `bifurcated @step N` |
| 2 | `final_cos >= 0.98` | `same-image` |
| 3 | otherwise | `drifted (different image)` |

`drifted` is normal small divergence and **not** a failure.

### 10.5 Production gate

| Metric | Threshold |
|---|---|
| **Mean final-cosine** (across 25 seeds) | **≥ 0.95** |
| **Bifurcated seeds** | **0 / 25** |

A model that fails either criterion is rejected.

**Finding `k`:** search sequentially (±10, one process at a time). The answer is the **largest `k` that
still passes**; any `k` with a bifurcated seed is rejected even if the mean passes. If a size cap
applies, quality degrades monotonically in `k`, so the cap must be compatible with a passing `k` — or
it is not achievable with this method for that checkpoint.

### 10.6 CLI

| Argument | Default | Description |
|---|---|---|
| `--fp16` | *(required)* | FP16 baseline SDXL checkpoint |
| `--int8` / `--fp8` / `--quant` | *(required)* | ConvRot INT8 quantized checkpoint |
| `--comfy_path` | *(required)* | ComfyUI root |
| `--prompt` | `"masterpiece, best quality, 1girl, solo, standing, simple background"` | Positive prompt |
| `--negative` | `""` | Negative prompt |
| `--steps` | `25` | Sampler steps |
| `--seeds` | 25 fixed seeds (see §10.2) | Comma-separated seed list |
| `--width` | `1024` | Image width |
| `--height` | `1024` | Image height |
| `--cfg` | `7.0` | CFG scale |
| `--sampler` | `"dpmpp_2m"` | Sampler name |
| `--scheduler` | `"karras"` | Scheduler type |
| `--attention` | `"sdpa"` | `sdpa` (ComfyUI) or `sage2` (SageAttention2 for INT8 branch only; FP16 stays ComfyUI) |
| `--show-steps` | `False` | Print per-step divergence curve for every seed |

## 11. Automation driver (`auto_reverse_int8_sdxl.py`)

`sdxl/auto_reverse_int8_sdxl.py` is a self-contained driver that executes the four stages
(A → B → C → D) as subprocesses of this repository's scripts:

| Stage | Script | Skipped when |
|---|---|---|
| A. SELECT | `build_protect_list_sdxl.py` | `--reuse-protect` and the protect list already exists |
| B. IMPACT | `diag_impact_sdxl.py --protect_list <list>` | the impact JSON already exists (override: `--force-impact`) |
| C. CONVERT | `gen_reverse_int8_sdxl.py` with `k = candidates − protected` | — |
| D. GATE | `sdxl_int8_traj_compare.py` | `--gate` not given |

Key defaults: `--steps 25` (diag trajectory), `--seed 42`, `--gate-steps 25` (gate trajectory).
With `--legacy-gen`, stage C uses `gen_reverse_int8_sdxl_v1.1.py` instead.

## 12. Measured results (reference checkpoint, `waiIllustriousSDXL_v170`)

25 seeds × 25 steps, 1024×1024, cfg 7.0, dpmpp_2m/karras (gate protocol):

| Artifact | converted | bias | size | mean final-cos | bifurcated |
|---|---|---|---|---|---|
| FP16 baseline | — | — | 6.94 GB | 1.000 (identity) | — |
| native ConvRot INT8 (all convertible layers) | all | — | — | 0.93874 | 0/25 |
| reverse hybrid v1.1, `k = 670` (pool 715, 25-step ranking) | 670 | on | 4,875,339,410 B (4.54 GiB) — measured before the embedded-VAE removal (v2.3.7) | **0.96241** | 0/25 |

Every number is **checkpoint- and condition-specific** and must be re-measured after any change of
checkpoint, candidate set, `k`, ranking conditions or bias-correction setting. Per-model tables:
`benchmark result/benchmark_sdxl_int8.md`.

## 13. End-to-end function map (SDXL)

| Stage | Functions |
|---|---|
| Bootstrap | `setup_comfy` / `import_comfy` (diag), `_setup_comfy` / `_clear_argv_for_comfy` (converter) |
| Load | `load_sdxl` / `_load_sdxl` → `comfy.sd.load_checkpoint_guess_config` (`output_vae=False`) |
| Candidates | `net.named_modules()` loop; `is_boundary_layer`; `convrot_group_size_for_features` |
| Predicate | `build_protect_list_sdxl.main` → `run_v31` (importlib → `quantize_sdxl_hswq_v3.1.main`); `matmul_modules`; `converted_layers` |
| Kernel | `build_hadamard`, `rotate_weight`, `rotate_weight_conv2d`, `quantize_int8_rowwise`, `quantize_int8_channelwise`, `convrot_int8_quant_error` |
| Trajectory | `build_conditioning`, `make_latent`, `run_trajectory` (`comfy.sample.prepare_noise` / `comfy.sample.sample`) |
| Rank (diag) | `rel_mse`; per-layer inject / restore loop; `_rank_average`; `_spearman`; `_p95`; JSON payload |
| Convert | `parse_args` → rank → `module_to_sd_key` → plan → rotate + INT8 → `_encode_comfy_quant` → `save_file` |
| Bias (opt.) | `collect_rotated_act_means` (pre-hooks, `rotate_activation_lastdim` / `rotate_activation_nchw`), `compute_bias_delta_rotated` |
| Gate | `benchmark/sdxl_int8_traj_compare.py` |

## 14. Key formulas (symbol ↔ code)

| Symbol | Code / meaning |
|---|---|
| $H_g=\tfrac{1}{\sqrt g}H_4^{\otimes\log_4 g}$ | `build_hadamard(size)` — normalized regular Hadamard (power of 4), `kron(h4) / √size`; symmetric, orthogonal, norm-preserving (§2.2) |
| $W_{\text{rot}}=W\mathcal H^{\top}$ | `rotate_weight` (2D) / `rotate_weight_conv2d` (4D, in-channel) (§2.3) |
| $(x\mathcal H)W_{\text{rot}}^{\top}=xW^{\top}$ | the runtime contract: the weight/activation rotation pair is the identity (§2.3) |
| $s_n=\text{amax}_n/127$, $q=\text{round}(W_{\text{rot}}/s_n)$ | `quantize_int8_rowwise` (`[out,1]`, floor 1e-30) / `quantize_int8_channelwise` (`[out,1,1,1]`, floor 1e-6) (§2.5) |
| $W_q=q\cdot s$ | `convrot_int8_quant_error` (diag injection, rotated, no un-rotation) (§2.6) |
| `gs` | `convrot_group_size_for_features(in_dim, 256)` — largest power-of-4 divisor ≤ 256 |
| $\text{impact}(l)=\tfrac1T\sum_t\text{rel\_mse}(x_t,x_{\text{ref},t})$ | `rel_mse` — `‖a−b‖²_F / ‖b‖²_F`, averaged over steps (§5.3) |
| $\mu_{\text{rot}}=E[x\mathcal H]$ | `collect_rotated_act_means` — forward pre-hook, per-in-channel mean of the rotated activation, unweighted over forwards (§2.7) |
| $\delta=\varepsilon_{\text{rot}}\mu_{\text{rot}}$ | `compute_bias_delta_rotated` — `err_rot @ mu_rot` (2D) / `Σ_{H,W} err_rot · mu_rot` (4D); applied as `−δ` on `.bias` (§2.7, §8) |
| $\operatorname{Var}(y)=E[y^2]-E[y]^2$ | `DualMonitor.get_sensitivity` — the selector's output sensitivity (§2.8) |
| `estimated_mse @ absmax` | `_measure_v4_mse_absmax_int8` — the V4 damage score that ranks FP16 protection; no pack-scale search (§2.8) |
| `numel` bytes | `_fp16_extra_bytes_vs_int8` — the 300 MiB budget's unit, 1 B per weight element (§2.8) |
| $\text{saving}(N,K)=NK-4N$ | one converted Linear: $2NK-(NK+4N)$ (§2.9) |
| pool | `pack._quantization_metadata.layers ∩ candidates` |
| protected | `matmul_modules(base) − converted_layers(pack)` (bare names) |
| $\text{max\_drop}=\max_t(c_{t-1}-c_t)>0.05$ | `sdxl_int8_traj_compare.py` — bifurcation test (§10.3) |
| gate | mean final-cosine ≥ 0.95 **and** 0/25 bifurcated (§10.5) |

## 15. Forbidden mistakes

| Mistake | Why it is wrong |
|---|---|
| Deriving the pool from **another model's** artifact | The pool may only come from the predicate run on the same checkpoint (`--artifact v31`). Another model's layer list excludes layers silently and makes the ranking describe a different model; it is also an unauthorized dependency |
| Reporting a ranking/artifact measured with a different `--steps` as comparable | The ranking is a function of the trajectory; different step counts (and different machines) select different layer sets at the same `k` (§5.4) |
| Expecting two runs on different machines to be byte-identical | The trajectory diverges numerically across GPUs/backends; only the conversion is machine-independent once the layer set is fixed |
| Using a hand-rolled `σ ∈ [0,1]` Euler loop for SDXL | That is a flow-matching schedule; it bypasses `model_sampling` / `calculate_input` and does not match the production trajectory. Use the production sampler |
| Mapping module names as `model.diffusion_model.*` when the model exposes `diffusion_model.*` | Hooks silently never fire (calibration collects nothing → `no_act > 0` → the artifact is byte-equivalent to the uncorrected one) |
| Un-rotating the weight before injection or before writing | The shipped artifact stores **rotated** weights and the runtime rotates the activation online; an inverse rotation models a different layer (§2.3, §2.6) |
| Contracting the error with the **unrotated** activation mean | Error and mean must share a basis: $E[(x\mathcal H)\varepsilon_{\text{rot}}^{\top}]=\mu_{\text{rot}}^{\top}\varepsilon_{\text{rot}}^{\top}$ pairs a rotated matrix with a rotated vector; the unrotated mean computes a different inner product (§2.7) |
| Treating `k` as a byte budget | `k` counts ranked entries; skips and the layers' individual sizes decide the file size (§2.9) |
| Reusing a stale V3.1 pack | With `--artifact v31` an existing pack at the expected path is reused automatically; a stale pack silently defines the pool. Delete it to re-run the selector |
| Decoding images and reporting SSIM as the gate | The gate is the latent trajectory comparison; SSIM hides bifurcation |
| Reporting a size or score that was not measured, or that belongs to a different candidate set | Rankings, sizes and scores are checkpoint- and condition-specific |
| Concluding from a few seeds | Small seed counts are noisy; always run the full 25-seed set on a quiet GPU |
| Extrapolating the usable `k` across checkpoints | The cliff is a property of the checkpoint; it is found by **measurement** |

## 16. Reference-checkpoint notes

* **Protection payload:** 73 protected non-boundary layers; FP16 payload 589.69 MiB, selector meter
  (1 B/element) **294.84 MiB ≤ 300 MiB**.
* **Pool:** 715 of 788 candidates.
* **Conversion metadata:** `groupsize = 256` for every converted layer on this checkpoint.
* **`conditioner.embedders.0…layers.11`:** the base checkpoint ships 6 tensors whose weights are
  `NaN` in every element (the layer-11 weights of CLIP-L; its biases are finite). They are identical in
  the base and in every derived pack — this pipeline never converts or rewrites conditioner tensors.
  Recorded here so the numbers in the gate are not mistaken for a pipeline defect.

## 17. Related documents

* [Trajectory-Sensitivity Impact Ranking — Technical Guide](diag_impact_trajectory_sensitivity_technical_guide.md) — the universal theory
* [How to quantize SDXL](How%20to%20quantize%20SDXL.md) — CLI contract for this pipeline
* Scripts: `sdxl/diag_impact_sdxl.py`, `sdxl/build_protect_list_sdxl.py`, `sdxl/quantize_sdxl_hswq_v3.1.py`, `sdxl/gen_reverse_int8_sdxl.py`, `sdxl/gen_reverse_int8_sdxl_v1.1.py`, `sdxl/auto_reverse_int8_sdxl.py`
* Gate: `benchmark/sdxl_int8_traj_compare.py`
* Benchmarks: `benchmark result/benchmark_sdxl_int8.md`
