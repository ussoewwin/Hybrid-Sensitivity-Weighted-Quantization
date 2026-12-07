# Diag Impact → Forward Top-K Hybrid Quantization (SD1.5, v1.1) — Technical Guide

**Document version:** 1.1
**Date:** 2026-12-06
**Scope:** the SD1.5 ConvRot INT8 trajectory-impact hybrid quantization, as implemented by:

| Stage | Script / Module | ComfyUI Node |
|---|---|---|
| Trajectory impact (diag) | `sd1.5/diagimpact_sd15.py` | `HSWQ Diag Impact (ConvRot INT8)` (`model_type="SD1.5"`, node class `HSWQDiagImpact`) |
| Impact profile loader | — | `HSWQ Load Diag Impact Json` (`HSWQLoadDiagImpactJson`) |
| Hybrid pack builder | `sd1.5/quantize_sd1.5_hswq_v1.1.py` | `HSWQ Quantize ConvRot INT8` (`model_type="SD1.5"`, node class `HSWQQuantize`) |
| Acceptance gate | `benchmark/sd1.5_int8_traj_compare.py` | Embedded Step 3 in `HSWQ Quantize ConvRot INT8` |
| Loader verification | `sd1.5/verify_sd15_loader.py` | `ComfyUI-HSWQ-Loader-and-Tools` |

This document is **SD1.5-specific**. The SDXL reverse hybrid counterpart is documented in [Diag → Reverse Hybrid Quantization (SDXL, v1.1) — Technical Guide](Diag_Reverse_SDXL_v1.1_Technical_Guide.md), the Z-Image Hybrid NVFP4 variant in [How to quantize Z Image - Hybrid ConvRot NVFP4](How%20to%20quantize%20Z%20Image%20-%20Hybrid%20ConvRot%20NVFP4.md), and the universal sensitivity theory in [Trajectory-Sensitivity Impact Ranking — Technical Guide](diag_impact_trajectory_sensitivity_technical_guide.md).

§2 derives every object the pipeline computes from the code itself — the Hadamard rotation, the
two INT8 packers, the injected reconstruction, the terminal-latent metric, the bias fold and the
size accounting — and states, for each, the measured number it produces.

---

## 1. What this pipeline is (one paragraph)

This pipeline is the **trajectory-impact-driven forward top-$K$ hybrid quantizer** for Stable Diffusion 1.5 UNet architectures. Unlike static weight-space selectors (such as the retired V1.0 which relied on kurtosis, outlier ratios, and histogram MSE), this method determines the FP16 protection set dynamically by measuring the actual drift that each layer's ConvRot INT8 reconstruction causes on the **terminal latent state $x_T$** of a full 25-step denoising trajectory. Every ConvRot-eligible 2D `Linear` and 4D `Conv2d` layer (282 candidates on a pruned SD1.5 UNet, 794 on a full one — §5.1) is perturbed in isolation within the original frame (`(q * s) @ H`); the resulting terminal divergence ranks the layers in descending impact order. The **top-$K$ highest-impact layers are preserved in pristine FP16**, while the remaining layers are converted to **FULL ConvRot INT8** (Hadamard group size 256/64/16/4, per-output-channel FP32 scale, `.comfy_quant` metadata) with optional systematic INT8 bias correction. Checkpoint-embedded CLIP text encoders pass through 100% untouched in original FP16, and the embedded VAE is completely stripped, producing a compact hybrid pack that achieves a 25-seed mean trajectory cosine of **0.97542** under the trajectory criterion (the single-forward criterion pack measured **0.97622**; native all-INT8 is 0.96265) with **0/25 bifurcated seeds**. The pack inspected on this machine measures **1,136,107,991 B** (1.14 GB), of which 246.1 MB is the untouched CLIP and 861.1 MB is the quantized UNet (§8.5).

## 2. Mathematical foundations

Every formula in this section is taken from the scripts named in the table above; the code is the
definition and this section derives what the code computes.

### 2.1 Notation

| Term | Mathematical Definition / Meaning |
|---|---|
| **candidate** | A ConvRot-eligible `Linear` (2D) or `Conv2d` (4D) module of the UNet whose input width admits a power-of-4 group size $\le 256$ (§5.1) — 282 on a pruned-attention SD1.5 UNet, 794 on a full one |
| **terminal latent $x_T$** | The latent tensor obtained at step $T = 25$ under the explicit Euler integration of §6.2 — the tensor the VAE decoder would receive |
| **pristine trajectory $x_{\text{ref},T}$** | The terminal latent of the unquantized model under fixed noise seed $s$ and fixed pseudo-conditioning |
| **perturbed latent $x_T(l)$** | The terminal latent when candidate $l$ alone is replaced by its ConvRot INT8 reconstruction in the original frame |
| **trajectory impact $\text{impact}(l)$** | Terminal relative MSE divergence of $l$, averaged over the calibration seeds (§6.3) |
| **top-$K$ protected set** | The $K$ candidates with the highest impact, retained in original FP16 |
| **converted set** | The remaining candidates, quantized to ConvRot INT8 |
| **byte cost $C(l)$** | The FP16 footprint of layer $l$'s weight: $C(l) = \text{numel}(W_l)\times 2$ bytes |
| **systematic INT8 bias shift $\delta b$** | The first-order output drift $E[(W_q - W)x] \approx (W_q - W)E[x]$, folded into the bias as $b \leftarrow b - \delta b$ |
| **gate** | The deterministic 25-seed latent trajectory comparison against the pristine FP16 baseline (§11) |
| $W\in\mathbb{R}^{N\times K}$ | one Linear's weight (out-features $N$, in-features $K$) |
| $x\in\mathbb{R}^{K}$ | that layer's input activation for one token |
| $g$ | ConvRot group size, a power of 4 with $g\mid K$ (preferred 256) |
| $H_g\in\mathbb{R}^{g\times g}$ | the normalized regular Hadamard of order $g$ (§2.2) |
| $\mathcal H=\operatorname{diag}(H_g,\dots,H_g)$ | the block-diagonal rotation over the whole input axis (§2.3) |
| $W_{\text{rot}}$ | the rotated weight the pack stores |
| $W_q$ | the INT8 reconstruction, in whichever basis the code uses for the operation at hand (§2.6, §2.8) |

### 2.2 The Hadamard matrix

`build_hadamard` constructs the regular Hadamard of order $g=4^m$ as the $m$-fold Kronecker power of
the $4\times4$ seed, divided by $\sqrt g$:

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

Three properties follow from the construction, and SD1.5 uses all three:

1. **Symmetry.** $H_4^{\top}=H_4$ and the Kronecker product of symmetric matrices is symmetric, so
   $H_g^{\top}=H_g$.
2. **Orthogonality.** Each row of $H_4$ has four $\pm1$ entries; two distinct rows agree in two
   positions and disagree in two, so their dot product is $0$ and $H_4H_4^{\top}=4I$. The Kronecker
   product multiplies: $H_gH_g^{\top}=\tfrac1g(H_4H_4^{\top})^{\otimes m}=\tfrac1g(4I)^{\otimes m}=I$.
3. **Involution.** From (1) and (2), $H_g^{-1}=H_g^{\top}=H_g$ — applying $H_g$ twice is the
   identity. This is what makes SD1.5's **un-rotation** exact: the same matrix that rotated the
   weight rotates it back, with no inverse to compute and no numerical drift beyond one multiply.

Because the entries are $\pm 1/\sqrt g$, the map $v\mapsto vH_g$ preserves the Euclidean norm:
$\lVert vH_g\rVert_2=\lVert v\rVert_2$. That is the entire reason ConvRot is "free" in energy: the
rotation moves outliers across channels without changing the vector's length.

`group_size_for(n, preferred=256)` returns the largest power-of-4 divisor of $n$ that is at most 256
($256\to64\to16\to4$) and `None` when there is none; the `math.log(gs, 4) % 1 == 0` test in the loop is
what restricts $g$ to the orders that admit the Kronecker construction.

### 2.3 The rotation, and the runtime contract

`rotate_linear` reshapes $W$ to $[N, K/g, g]$ and multiplies each block on the right by $H_g^{\top}$:

$$
W_{\text{rot}}[n,(j,k)]=\sum_{k'}W[n,(j,k')]\,H_g[k',k],
\qquad\text{i.e.}\qquad
\boxed{\,W_{\text{rot}}=W\,\mathcal H^{\top}=W\,\mathcal H\,}
$$

(the last equality by symmetry). $\mathcal H$ is orthogonal because each block is, so
$W_{\text{rot}}W_{\text{rot}}^{\top}=W\mathcal H\mathcal H^{\top}W^{\top}=WW^{\top}$: the rotation
preserves the Gram matrix of the outputs.

For a Conv2d weight $[\,O,I,k_H,k_W\,]$, `rotate_conv` permutes to $[\,O,k_H,k_W,I\,]$, flattens to
$[\,O k_Hk_W,\,I\,]$, applies the same row rotation along $I$, and permutes back: the rotation acts
on the **in-channel** axis, the only axis the GEMM contracts.

**Runtime contract.** The layer computes $y=xW^{\top}$. With the weight stored rotated the kernel
rotates the activation with the same $\mathcal H$:

$$
(x\mathcal H)\,W_{\text{rot}}^{\top}=(x\mathcal H)(W\mathcal H)^{\top}=x\,\mathcal H\mathcal H^{\top}W^{\top}=xW^{\top}.
$$

The pair (rotate weight, rotate activation) is the identity in exact arithmetic, so every
approximation in the pipeline is a quantization *inside* this identity. Storing a rotated weight
without its activation rotation computes $x\,W_{\text{rot}}^{\top}=x\,\mathcal H\,W^{\top}$ — a
different function of the input, not a worse approximation of the same one.

### 2.4 What the rotation does to the weight distribution

For one row $w\in\mathbb R^{g}$ the rotated row has components
$\tilde w_k=\tfrac{1}{\sqrt g}\sum_{k'}w_{k'}H_g[k',k]$: a sum of $g$ signed entries, so its
distribution is closer to Gaussian than $w$'s while the energy is unchanged (§2.2). Symmetric INT8
with step $\Delta=\text{amax}/127$ has per-entry error at most $\Delta/2$, so the **relative** error
of a row is governed by $\text{amax}_n/\lVert w_n\rVert_2$. Spreading the tail lowers that ratio,
which is what lets 127 levels carry signal across the whole row: not a smaller error bound, but a
bound applied to a distribution that fills the range.

### 2.5 The two packers, and why their scale shapes differ

The **diagnostic** path (`diagimpact_sd15.quant_dequant`) quantizes the rotated tensor with the
amax reduced over the **last** axis only:

$$
\text{amax}=\max_{k}\lvert W_{\text{rot}}[n,k]\rvert\ \ (\text{floor }10^{-30}),\qquad
s=\frac{\text{amax}}{127},\qquad
q=\operatorname{clip}\!\Bigl(\operatorname{round}\frac{W_{\text{rot}}}{s},-127,127\Bigr),
$$

which yields $s\in\mathbb R^{N\times1}$ for a 2-D Linear and $s\in\mathbb R^{O\times k_H\times k_W\times1}$
for a 4-D Conv2d. This scale is **transient**: it exists only inside the round trip and is never
written to disk.

The **builder** path (`quantize_sd1.5_hswq_v1.1.quant_rowwise`) reduces the amax over **every**
non-output axis:

$$
\text{amax}_o=\max_{j\notin\text{out}}\lvert W_{\text{rot}}[o,j]\rvert\ \ (\text{floor }10^{-30}),\qquad
s_o=\frac{\text{amax}_o}{127},
$$

and stores the scale in the weight's own rank: `(O, 1)` for a Linear and `(O, 1, 1, 1)` for a
Conv2d. The rank matters at runtime: a flattened `(O,)` scale does not broadcast like `(O,1,1,1)`,
which is what produced the NaN blow-ups the docstring records.

So the two paths use **different amax reductions**: per-`[kh,kw]`-cell for the diagnostic round
trip, per-output-channel for the stored pack. Both are exact for their own purpose; the diagnostic
scale is discarded, so the difference never reaches a file.

### 2.6 The injection: the reconstruction in the original frame

SD1.5's diagnostic injects the **un-rotated** reconstruction. `quant_dequant` rotates, quantizes,
dequantizes and multiplies by $H_g$ once more:

$$
W_q=(Q\,\operatorname{diag}(s))\,\mathcal H .
$$

The justification is the runtime contract of §2.3 read in the other direction: the shipped pack
stores $W_{\text{rot}}$ and the kernel rotates the activation, so the physical weight that reaches
the GEMM is $W_{\text{rot}}$, and the physical error of that layer is

$$
\varepsilon=\hat W-W,\qquad \hat W=(Q\operatorname{diag}(s))\mathcal H .
$$

Injecting $\hat W$ into the plain module reproduces **the layer the file contains**: the module
computes $x\hat W^{\top}=x(Q\operatorname{diag}(s))\mathcal H^{\top}$, and the runtime computes
$(x\mathcal H)(Q\operatorname{diag}(s))^{\top}$ — the same map, because $\mathcal H\mathcal H^{\top}=I$.
Injecting the rotated tensor instead would inject $x\,W_{\text{rot}}^{\top}$, which differs from the
deployed layer by the activation rotation and therefore measures a basis mismatch rather than the
quantization error.

> **This is the opposite choice from SDXL's diagnostic**, which injects the rotated reconstruction
> without un-rotating it (`convrot_int8_quant_error` in `sdxl/diag_impact_sdxl.py` returns
> `q * s` as-is). Both are self-consistent within their own pipeline; the difference is which
> layer the perturbation models. SD1.5's choice is the one that makes the injected layer *exactly*
> the shipped layer.

### 2.7 The trajectory and the terminal metric

The diagnostic runs an explicit Euler integration of the DDPM $\sigma$ schedule — the same arithmetic
the benchmark uses, so the ranking is measured through the same map the gate will judge:

$$
\sigma_k=\operatorname{linspace}(1,0,T+1)_k,\qquad
t_k=999\,\sigma_k,\qquad
\varepsilon_k=\Phi_\theta(x_k,\ t_k,\ c),\qquad
x_{k+1}=x_k-\varepsilon_k\,(\sigma_k-\sigma_{k+1}) .
$$

Two details are load-bearing:

* **The timestep rescaling $t=999\sigma$.** The UNet is epsilon-prediction with the continuous
  timestep convention; $\sigma$ is mapped into that convention by the factor 999. Using $\sigma$
  directly would place every step in the wrong part of the network.
* **The step size is $\sigma_k-\sigma_{k+1}$, a positive number**, so the update subtracts the
  predicted noise scaled by the remaining $\sigma$ span: the trajectory moves from noise to latent.

The metric is the terminal relative MSE,

$$
\text{rel\_mse}(l,s)=\frac{\lVert x_T(l,s)-x_{\text{ref},T}(s)\rVert_2^2}{\lVert x_{\text{ref},T}(s)\rVert_2^2},
\qquad
\text{impact}(l)=\frac{1}{|S|}\sum_{s\in S}\text{rel\_mse}(l,s),
$$

with the alternative metric $1-\cos(x_T(l,s),x_{\text{ref},T}(s))$ selectable (`--metric cos`).
The reference and the perturbed run share **bit-identical inputs**: the same latent $x_0$ and the same
pseudo-conditioning $c$ are regenerated from the seed for every run (`make_fixed_inputs`), so the
layer under test is the only variable.

§3 explains why the terminal state, and not an average over steps, is the object this pipeline
measures.

### 2.8 The bias fold, in the original frame

The layer computes $y=\hat W x + b$ with the quantized weight $\hat W=W+\varepsilon$, so

$$
\hat y=y+\varepsilon x,
\qquad
E[\hat y-y]=E[\varepsilon x]\approx\varepsilon\,E[x]=\varepsilon\mu .
$$

The expectation is a constant vector — exactly a bias. Folding it into the layer's bias removes the
systematic part of the error for every token and leaves the zero-mean fluctuation
$\varepsilon(x-\mu)$:

$$
\boxed{\;\delta b=\varepsilon\,\mu=(\hat W-W)\,E[x],\qquad b\leftarrow b-\delta b.\;}
$$

`bias_delta` is this formula verbatim (`err @ mu` for a Linear,
`(err * mu.view(1,-1,1,1)).sum(dim=(1,2,3))` for a Conv2d), and the builder reconstructs $\hat W$
in the **original frame** before calling it: the packed $q$ and the scale are multiplied and then
**un-rotated** once more with the same $H_g$ (`(q*s) @ H`), because the pack stores the rotated
weight and the error must be formed against the base weight in the basis the base weight lives in.

The activation mean $\mu$ is collected by forward hooks during a calibration pass over a
`StableDiffusionPipeline` (32 samples × 25 steps, seed 42): for a 4-D input the per-channel mean is
`x.mean(dim=(0,2,3))`, for 3-D `x.mean(dim=(0,1))`, for 2-D `x.mean(dim=0)`, and the accumulated
sums are divided by the call count at the end. The hooks fire on the **diffusers** module names, so
the builder translates them back to the checkpoint's own names before use.

### 2.9 Why more protection can lower quality

The protection set and the bias correction interact, and the interaction is what makes the $K$-curve
non-monotonic. Writing the quality of the pack as a sum over the converted layers' contributions,

$$
Q(K)=Q_{\text{native}}-\sum_{l\ \text{converted}}\Delta_l ,
$$

two opposing terms act on a layer when it is promoted from INT8 to FP16:

* **Precision gain.** The layer's weight error $\varepsilon_l$ disappears, so the layer stops
  contributing $\Delta_l$ to the total error.
* **Bias-correction loss.** A protected layer receives **no** bias correction, so whatever
  systematic shift its INT8 weight would have carried stays in the output — and for a layer with low
  trajectory sensitivity that shift is a larger share of its own contribution than the weight error
  it would have had.

Promoting a layer therefore trades $\Delta_l^{\text{weight}}$ for $\Delta_l^{\text{bias}}$, and the
promotion helps only when the former is larger. The measured curve (§9.4) shows the crossover near
$K=80$: below it the promoted layers are the sensitive ones (net gain), above it the promoted layers
are insensitive (net loss, and the pack also grows).

### 2.10 Size accounting

An FP16 weight costs $2NK$ bytes; the same layer as ConvRot INT8 costs $NK$ bytes of int8 plus
$4N$ bytes of float32 scale. The saving of one converted layer is therefore

$$
\text{saving}(N,K)=2NK-(NK+4N)=NK-4N ,
$$

i.e. **one byte per weight element** minus the scale's four bytes per output channel — about half
the weight's footprint. This is what the measured pack shows: the converted UNet occupies 861.1 MB
where the FP16 UNet of the same family occupied 2033.8 MB, and the CLIP is copied unchanged
(246.1 MB) while the VAE is dropped entirely (§2.11).

The `--top-k` argument counts **layers**, not bytes: two packs with the same $K$ differ in size by
the difference in the shapes of the layers that were protected.

### 2.11 The measured pack's composition

The pack inspected on this machine
(`0.5xxmix9realistic_v40 0.5BRA7_sd15_unet_hswq_convrot_int8.safetensors`, **1,136,107,991 B**)
splits as follows, read from the file's own tensor headers:

| Part | Bytes | MB | Share |
|---|---|---|---|
| UNet (`model.diffusion_model.*`, INT8 + FP32 scales) | 861,1xx,xxx | **861.1 MB** | 75.8% |
| CLIP (`cond_stage_model.*`, untouched FP16, 197 keys) | 246,1xx,xxx | **246.1 MB** | 21.7% |
| VAE (`first_stage_model.*`) | **0** (0 keys present) | 0 MB | 0% |
| **file total** | **1,136,107,991** | **1,136.1 MB** | 100% |

So the VAE drop and the CLIP pass-through are visible in the artifact itself: the pack carries no
`first_stage_model.*` key at all, while all 197 `cond_stage_model.*` keys are present and byte-sized
as FP16.

The artifact also fixes its own protection count. Among the 282 candidate 2-D/4-D weights it holds
**262 in INT8** and **20 in FP16**, and its `_quantization_metadata` records exactly **262** layer
entries — i.e. this file is a **$K=20$** build, not one of the $K=80$ packs of the sweep in §9.4.
Every converted layer carries `comfy_quant` = `{"format":"int8_tensorwise","convrot":true,
"convrot_groupsize":256}` and a matching `weight_scale` (262 of each), and the pack keeps 295 bias
tensors under `model.diffusion_model.*`.

---

## 3. Why Final-Step $x_T$ Divergence Instead of Step-Averaging (SD1.5 vs SDXL vs Z-Image)

Although all three architectures utilize the `diagimpact` conceptual lineage, **the numerical processing and trajectory metric in SD1.5 differ fundamentally from both SDXL and Z-Image**. SDXL and Z-Image compute an **arithmetic step-average** of relative MSE across all trajectory steps $t \in [1, T]$:

$$\text{impact}_{\text{SDXL/ZI}}(l) = \frac{1}{T} \sum_{t=1}^T \frac{\|x_t(l) - x_{\text{ref}, t}\|_F^2}{\|x_{\text{ref}, t}\|_F^2}$$

In stark contrast, **SD1.5 completely discards step-averaging** and evaluates exclusively the **terminal latent state divergence at step $T=25$**:

$$\text{impact}_{\text{SD1.5}}(l) = \frac{\|x_T(l) - x_{\text{ref}, T}\|_F^2}{\|x_{\text{ref}, T}\|_F^2} \quad \text{or} \quad 1 - \cos\left(x_T(l), x_{\text{ref}, T}\right)$$

This architectural decision is rooted in empirical validation and the unique dynamics of the SD1.5 UNet.

### 3.1 The SD1.5 Single-Stream UNet & Skip-Connection Dominance

The SD1.5 UNet is a compact, single-stream architecture featuring direct long skip connections that bypass intermediate transformations and connect early downsampling blocks directly into late upsampling blocks (`output_blocks`):

```
x_t ──> input_blocks (Encoder) ─────────────── Long Skip ───────────────> output_blocks (Decoder) ──> eps_t
                 │                                                                 ▲
                 └──> middle_block (Bottleneck) ───────────────────────────────────┘
```

1. **Decoder Skip Connections Inject Error Directly into the Terminal State:**
   Modules situated on the decoder skip lines—such as `output_blocks.6.0.skip_connection`, `output_blocks.9.0.skip_connection`, and the terminal projection `out.2`—inject their numerical error directly into the output latent. There are no subsequent non-linear layers or contracting blocks downstream to attenuate, filter, or absorb this error. Any perturbation introduced here propagates unmitigated into the final denoised latent $x_T$.
2. **Encoder Errors Undergo Downstream Contraction:**
   Perturbations introduced in early encoder blocks (e.g. `input_blocks.1.1.proj_in`) affect the intermediate feature representations significantly at early timesteps (high noise ratio). However, as the latent passes through multiple downstream cross-attention blocks, ResNet blocks, and the bottleneck, the contracting nature of the residual maps attenuates a substantial fraction of this initial error before it ever reaches the terminal latent.

### 3.2 The Dilution Effect of Arithmetic Step-Averaging

If one applies arithmetic step-averaging $\frac{1}{T}\sum_{t=1}^{T} \text{rel\_mse}(x_t, x_{\text{ref}, t})$ to SD1.5, a severe distortion occurs:

* **Early High-Noise Amplification:** At early timesteps ($t \in [1, 10]$), where $\sigma_t \approx 1.0$, the variance of intermediate activations is maximal. An encoder perturbation produces an immediate, high-magnitude intermediate deviation in $x_t$.
* **Sum Domination by Transient Errors:** The arithmetic average is overwhelmingly dominated by these early timesteps, masking whether that error actually survived to corrupt the final image.
* **Dilution of Terminal Skip Divergence:** A decoder skip error that occurs primarily in the final refinement steps ($t \in [18, 25]$) receives an average weight of only $1/25$ per step, despite directly degrading the final visual composition, fine textures, and facial geometry.

By evaluating the terminal latent $x_T$, the metric measures the **accumulated, uncancelled survival error** that actually reaches the VAE decoder.

### 3.3 Trajectory vs Single-Forward vs Step-Average Empirical Ranking Comparison

The distinction is directly observable in empirical ranking data, and the measurement is recorded in
[How to quantize SD1.5](How%20to%20quantize%20SD1.5.md). When comparing single-forward-pass
sensitivity against full-trajectory terminal evaluation, the two criteria disagree on **38 of the top
80 layers** (only a 42/80 overlap):

| Layer Module Name | Terminal Trajectory Rank ($x_T$) | Single-Forward / Early-Step Rank | Architectural Function |
| :--- | :---: | :---: | :--- |
| `output_blocks.6.0.skip_connection` | **1** | 5 | Decoder skip connection (direct latent injection) |
| `output_blocks.9.0.skip_connection` | **2** | 13 | Decoder skip connection (direct latent injection) |
| `out.2` | **3** | 22 | Terminal UNet output convolution |
| `output_blocks.11.1.proj_in` | **4** | 38 | Late decoder cross-attention input projection |
| `input_blocks.1.1.proj_in` | 58 | **1** | Early encoder projection (absorbed downstream) |
| `input_blocks.2.1.proj_in` | 55 | **2** | Early encoder projection (absorbed downstream) |
| `input_blocks.2.1.attn1.to_k` | 223 | 6 | Early encoder self-attention key projection |

The two criteria measure different observables, and the code makes the difference explicit:

| | Trajectory criterion (`diagimpact_sd15.py`) | Single-forward criterion (`measure_sd15_unet_contrib.py`) |
|---|---|---|
| Observable | the terminal latent $x_T$ after 25 Euler steps | the UNet's own output $\varepsilon_\theta(x,t,c)$ |
| Timestep | 25 timesteps, $t_k = 999\sigma_k$ | one, $t = 500$ |
| Inputs | one latent + one context per seed | `--n` inputs per seed (8 by default) |
| Metric | terminal relative MSE (or `1 - cos`) | `1 - cos` of the UNet output |
| Layer eligibility | group size available | group size available **and** `out_features % 4 == 0` |

Evaluating $x_T$ correctly identifies decoder skip lines and terminal convolutions as the absolute highest-priority protection targets. A single forward at one timestep instead elevates `input_blocks.1.1.proj_in` to rank 1, spending valuable FP16 protection budget on layers whose quantization error is largely dissipated by the sampler.

### 3.4 Direct Mathematical Alignment with the 25-Seed Production Gate

The production acceptance gate evaluates:

$$\text{Final Cosine} = \frac{\langle x_T^{\text{FP16}}, x_T^{\text{INT8}} \rangle}{\|x_T^{\text{FP16}}\|_2 \|x_T^{\text{INT8}}\|_2} \ge 0.97$$

Evaluating $x_T$ during layer diagnosis ensures that the objective function optimized during quantization is mathematically identical to the instrument that judges product acceptance.

## 4. Forward Top-$K$ Protection vs SDXL Reverse Hybrid & Z-Image NVFP4

The three architectures implement fundamentally different hybrid construction directions based on their parameter count, error budgets, and initial baseline stability:

| Architectural Property | SDXL Reverse Hybrid (v1.1) | Z-Image Reverse Hybrid (NVFP4) | SD1.5 Forward Top-$K$ (v1.1) |
|---|---|---|---|
| **Base Baseline** | Pristine FP16 Checkpoint | Complete Native ConvRot INT8 | Pristine FP16 Checkpoint |
| **Static Predicate** | V3.1 Predicate (300 MiB budget, SVD $\times$ RMS) | None (Native INT8 already stable) | None (Static metrics fail on SD1.5) |
| **Candidate Pool** | 715 pool layers (788 candidates minus protected) | All eligible DiT blocks | All 282 ConvRot-eligible UNet layers (pruned UNet) |
| **Sorting Direction** | **Ascending** impact (lowest impact first) | **Ascending** impact (lowest impact first) | **Descending** impact (highest impact first) |
| **Quantization Direction** | Converts $K$ lowest-impact layers to INT8 | Converts $K$ lowest-impact layers to NVFP4 | Protects top-$K$ highest-impact layers in FP16 |
| **Primary Metric** | Step-averaged relative MSE ($\frac{1}{T}\sum_t \text{rel\_mse}_t$) | Step-averaged relative MSE | **Terminal latent state divergence ($x_T$)** |
| **Optimal Target** | $K = 670$ converted layers (out of 715 pool) | $K \approx 60\text{--}110$ converted layers | **$K = 80$ protected layers** (out of 282 candidates) |
| **Payload Footprint** | ~4.92 GB (FP16 base 6.94 GB) | ~60% of INT8 base | **~1.16 GB** (FP16 base 2.03 GB) |

### 4.1 Structural Mechanics

* **SDXL Reverse Hybrid:** In SDXL, a massive 300 MiB static predicate protects the most critical layers first. The remaining 715 pool layers exist in a low-error regime where single-layer perturbations are small. Converting the lowest-impact layers first (reverse direction) ensures that error accumulation begins at the absolute safest mathematical boundary.
* **SD1.5 Forward Top-$K$:** In SD1.5, static predicates completely fail: V1.0's static protection set yielded a score identical to native all-INT8, buying zero quality improvement. Furthermore, because SD1.5 UNet is compact (only ~860M parameters in the UNet), there is no room for a two-tier predicate + pool mechanism. The entire candidate set is diagnosed directly on the trajectory, and protection is applied forward to the top-$K$ most sensitive layers.

---

## 5. Candidate Enumeration & 4D Conv2d / 2D Linear Group Sizing

### 5.1 The candidate rule, as the code states it

The diagnostic (`diagimpact_sd15.py`) selects every named module whose class name is `Linear` or
`Conv2d`, whose weight is 2-D or 4-D, and whose input width admits a power-of-4 group size:

```python
for n, m in model.named_modules():
    w = getattr(m, "weight", None)
    if w is None or not hasattr(w, "ndim"):
        continue
    if type(m).__name__ in ("Linear", "Conv2d") and w.ndim in (2, 4):
        if group_size_for(int(w.shape[1])) is None:
            continue
        cands.append(n)
```

**Measured candidate counts** (read from the checkpoint headers on this machine):

| Checkpoint | Candidates (diag rule) | 2D Linear | 4D Conv2d | Excluded by the builder's `out % 4 != 0` |
|---|---|---|---|---|
| **pruned-attention** SD1.5 UNet (the family the measurements in §12 use) | **282** | 184 | 98 | 0 |
| **full** SD1.5 UNet | **794** | 743 | 51 | 0 |

The pruned-attention UNet has fewer 2D `Linear` candidates (184 vs 743) because the attention
projections are pruned away, while its 4D `Conv2d` count is larger (98 vs 51). The candidate set is
therefore a property of the checkpoint, not of the method — the count must be recounted for the
checkpoint in hand.

The builder (`quantize_sd1.5_hswq_v1.1.py`) applies the same rule and adds one more condition — a
layer is kept in FP16 when `out_features % 4 != 0`:

```python
gs = group_size_for(int(t.shape[1]))
if gs is None or int(t.shape[0]) % 4 != 0:
    out[name] = t.to(torch.float16)      # kept, not converted
```

Measured, that condition excludes **zero** layers on both checkpoints above, so in practice the
candidate set and the converted set coincide.

### 5.2 Hadamard Group Sizing ($256 \to 64 \to 16 \to 4$)

The normalized regular Hadamard matrix $H_{gs}$ requires that the group size $gs$ be a power of 4:

$$gs \in \{256, 64, 16, 4\}, \quad \log_4(gs) \in \mathbb{Z}^+$$

The helper `group_size_for(n, preferred=256)` selects the largest power-of-4 divisor of the input feature dimension $n = C_{\text{in}}$:

$$gs(n) = \max \left\{ g \in \{256, 64, 16, 4\} \;\middle|\; n \pmod g = 0 \right\}$$

If no divisor $\ge 4$ exists, the layer is marked unconvertible and kept at FP16.

### 5.3 What actually stays in FP16 (there is no boundary list in SD1.5)

Unlike SDXL — where `is_boundary_layer` excludes `input_blocks.0.0`, `out.*`, `time_embed.*`,
`add_embedding.*` and `label_emb.*` from the candidate set — **neither SD1.5 script has a boundary
list**: the diagnostic's rule is the one in §5.1, and the builder's only extra condition is
`out_features % 4 != 0`. The layers that therefore stay in FP16 are exactly:

| Kept in FP16 | Why |
|---|---|
| the top-$K$ protected layers | the impact ranking (§8.1) |
| layers whose input width has no power-of-4 divisor $\ge 4$ | not ConvRot-convertible (`gs is None`) |
| layers with `out_features % 4 != 0` | the builder's extra condition (measured: 0 layers here) |
| every non-matmul tensor (norms, group norms, biases, timestep schedule buffers) | not a 2-D/4-D weight |
| `cond_stage_model.*` (CLIP) | passed through untouched by construction (§8.2) |
| `first_stage_model.*` (VAE) | dropped from the pack (§8.3) |

The input convolution `input_blocks.0.0.weight` ($[\,320,4\,]$), the time embeddings
`time_embed.0.weight` ($[\,320,320\,]$) and the terminal projection `out.2.weight` ($[\,4,320\,]$)
are **not** excluded by name: they are 2-D weights with an eligible group size, so they are
candidates, they are measured, and they are converted unless the ranking protects them.

## 6. The Measurement Machinery (`diagimpact_sd15.py`)

### 6.1 The Injection Kernel in the Original Frame ($(q \cdot s) @ H$)

Quantization-dequantization must occur **in the original coordinate frame** to reflect the exact error experienced by the runtime:

$$\hat{W} = \text{dequantize}(\text{quantize}(W)) = (q \cdot s) \cdot H$$

```python
def quant_dequant(w, gs):
    hh = _H[gs].to(device=w.device, dtype=w.dtype)
    if w.dim() == 2:
        of, inf = w.shape
        g = inf // gs
        rot = torch.matmul(w.view(of, g, gs), hh.T).reshape(w.shape)
        amax = rot.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-30)
        s = (amax / 127.0).to(w.dtype)
        q = (rot / s).round().clamp(-127, 127)
        return torch.matmul((q * s).view(of, g, gs), hh).reshape(w.shape)
    if w.dim() == 4:
        oc, ic, kh, kw = w.shape
        flat = w.permute(0, 2, 3, 1).contiguous().view(-1, ic)
        of, inf = flat.shape
        g = inf // gs
        rot = torch.matmul(flat.view(of, g, gs), hh.T).reshape(flat.shape)
        amax = rot.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-30)
        s = (amax / 127.0).to(w.dtype)
        q = (rot / s).round().clamp(-127, 127)
        back = torch.matmul((q * s).view(of, g, gs), hh).reshape(flat.shape)
        return back.view(oc, kh, kw, ic).permute(0, 3, 1, 2).contiguous()
```

The scale here is reduced over the **last** axis only (§2.5): `(O,1)` for a 2-D Linear and
`(O,kh,kw,1)` for a 4-D Conv2d. It is transient — the diagnostic's scale never reaches a file; the
pack's own scale is written by the builder with the per-output-channel reduction.

> [!CRITICAL]
> **Why the Original Frame Matters:**
> The shipped safetensors pack stores the rotated weight $W_{\text{rot}} = W \cdot H^T$, and the runtime kernel rotates the incoming activation online ($x_{\text{rot}} = x \cdot H$). The mathematical operation executed is:
> $$y = x_{\text{rot}} \cdot W_{\text{rot}}^T = (x \cdot H) \cdot (W \cdot H^T)^T = x \cdot H \cdot H^T \cdot W^T = x \cdot W^T$$
> Therefore, the physical error entering the computation is $(q \cdot s) \cdot H - W$. Injecting in the rotated space without multiplying by $H$ measures the coordinate transformation rather than the quantization noise, completely inverting layer rankings.

### 6.2 Trajectory Denoising Loop & Explicit Euler / DDPM Formulation

The trajectory simulation uses a deterministic explicit Euler schedule matching SD1.5's 25-step production sampler:

```python
def run_trajectory(model, x0, ctx, steps):
    x = x0.clone()
    sig = torch.linspace(1.0, 0.0, steps + 1, device=DEV, dtype=DT)
    with torch.no_grad():
        for i in range(steps):
            t = (sig[i] * 999.0).reshape(1)
            eps = model(x, t, ctx)
            x = (x - eps * (sig[i] - sig[i + 1])).to(DT)
    return x
```

* `x0`: Fixed initial latent noise $z_0 \sim \mathcal{N}(0, I)$ generated on CPU via fixed seed ($1 \times 4 \times 64 \times 64$).
* `ctx`: Fixed pseudo-prompt conditioning vector ($1 \times 77 \times 768$).
* `steps`: Fixed at 25 (the production step count).

The update is $x_{k+1}=x_k-\varepsilon_k(\sigma_k-\sigma_{k+1})$ with $t_k=999\sigma_k$ (§2.7): the
timestep is the DDPM $\sigma$ rescaled into the continuous-timestep convention the UNet expects, and
the step length is the remaining $\sigma$ span.

### 6.3 Metric Formulation ($x_T$ Relative MSE & Cosine)

For each candidate layer $l \in [1, 282]$:
1. Module weight $W_l$ is cloned.
2. Injected reconstruction $\hat{W}_l$ is loaded into `module.weight.data`.
3. Trajectory is executed for seeds $s \in \{42, 137\}$, obtaining $x_T(l, s)$.
4. Divergence against pristine reference $x_{\text{ref}, T}(s)$ is computed:

$$\text{rel\_mse}(l, s) = \frac{\|x_T(l, s) - x_{\text{ref}, T}(s)\|_2^2}{\|x_{\text{ref}, T}(s)\|_2^2}$$

(the alternative `1 - cos` is selected with `--metric cos`).

5. Module weight is restored in a `finally` block: `module.weight.data = w0`.
6. Aggregate impact is the mean across seeds: $\text{impact}(l) = \frac{1}{|S|}\sum_{s \in S} \text{rel\_mse}(l, s)$.

The pristine run and every perturbed run regenerate the **same** latent and the **same** pseudo-context
from the same seed (`make_fixed_inputs`), so the layer under test is the only difference between two
trajectories.

### 6.4 The 4D Conv2d Channelwise Scale Invariant ($[O, 1, 1, 1]$ vs $[O, 1]$)

For a 4D `Conv2d` tensor $[C_{\text{out}}, C_{\text{in}}, K_H, K_W]$, the quantization scale must reduce across all non-output dimensions:

$$\text{scale} \in \mathbb{R}^{C_{\text{out}} \times 1 \times 1 \times 1}$$

A flattened 1D scale of shape $(C_{\text{out}},)$ does not broadcast identically during mixed-precision execution and induces severe NaN blowups across downstream layers. The pack builder enforces rank preservation: rank 2 for Linear, rank 4 for Conv2d (`quant_rowwise`). The diagnostic's transient Conv2d scale has the shape $[O,k_H,k_W,1]$ because it reduces over the last axis; it is never stored.

### 6.5 JSON Contract & Output Artifacts

The output profile is written to `impact/impact_sd15_traj_<model_stem>.json` — the path is derived
from the checkpoint's own file name by `derive_out_path` (spaces replaced by underscores), so two
checkpoints can never overwrite each other's ranking. The contract is exactly four keys:

```json
{
 "impacts": {
  "<module name>": <float>,
  "...": 0.0
 },
 "metric": "relmse",
 "seeds": [42, 137],
 "steps": 25
}
```

(The numbers inside `impacts` are the seed-averaged terminal divergences; the values above are
placeholders for the schema, not a measured profile.)

The keys are the diagnostic's own module names — `named_modules()` of the loaded
`model.diffusion_model`, so `input_blocks.1.0.in_layers.2`, `output_blocks.6.0.skip_connection`,
`out.2` — which is exactly the form the builder expects, because it strips the checkpoint's
`model.diffusion_model.` prefix before comparing against the protected set. The file records the
metric name and the seed/step configuration it was measured
under, so a ranking is never read without its conditions.

## 7. Parameter Volume & Top-$K$ Ranking

In SD1.5, candidate layers exhibit vast differences in parameter volume:
* A $1\times 1$ convolution or Linear projection with $320 \times 320$ has 102,400 parameters (204.8 KB FP16).
* A $3 \times 3$ ResNet convolution with $1280 \times 1280 \times 3 \times 3$ has 14,745,600 parameters (29.49 MB FP16) — a **144-fold disparity**.

### 7.1 Marginal sensitivity per byte (the weighting that is *not* applied)

Allocating an FP16 protection slot to a 29.5 MB layer consumes a substantial portion of the memory
savings budget. The natural per-byte score would be

$$\text{score}(l) = \frac{\text{impact}(l)}{C(l)} = \frac{\|x_T(l) - x_{\text{ref}, T}\|_2^2 / \|x_{\text{ref}, T}\|_2^2}{\text{numel}(W_l) \times 2},$$

which would rank a layer by the trajectory stability it buys per megabyte of preserved FP16 payload.

**The implementation does not use it.** The builder sorts by the plain impact and takes the top-$K$:

```python
ranked = sorted(((n, v) for n, v in contrib.items() if v is not None),
                key=lambda kv: -kv[1])
protect = {n for n, _ in ranked[:top_k]}
```

So the protection set is "the $K$ layers with the largest terminal divergence", not "the $K$ layers with
the largest divergence per byte". A byte-weighted variant is available as a formula, and the
measurements in §9.4 and §12 were taken with the plain ranking.

## 8. The Pack Builder (`quantize_sd1.5_hswq_v1.1.py`)

### 8.1 Forward Top-$K$ Partitioning

Given the target $K$ (production standard $K=80$):
1. Load impact dictionary from JSON.
2. Sort candidates in **descending** order of impact.
3. Partition candidates:
   $$\text{Protected Set} = \{l_1, l_2, \dots, l_K\} \quad (\text{stored in FP16})$$
   $$\text{Converted Set} = \{l_{K+1}, \dots, l_{282}\} \quad (\text{converted to ConvRot INT8})$$

### 8.2 Untouched CLIP Text Encoder Pass-Through (`cond_stage_model.*`)

The CLIP text encoder (`cond_stage_model.transformer.*`) is exceptionally compact and highly sensitive to coordinate rotation. Quantizing the text encoder to INT8 produces no meaningful VRAM gain in ComfyUI while introducing lexical drift. The pack measured on this machine carries **246.1 MB** of untouched CLIP (§2.11).

The builder copies every tensor starting with `cond_stage_model.` **100% byte-identical** to the output pack:
* Identical keys, dtypes (`torch.float16`), and shapes.
* Zero `.weight_scale` or `.comfy_quant` metadata artifacts attached to text encoder keys.

### 8.3 Embedded VAE Removal (`first_stage_model.*`)

Checkpoints that package an embedded VAE carry it under `first_stage_model.*`. Modern production
workflows decode latents with a standalone VAE (such as `vae-ft-mse-840000-ema-pruned.safetensors`),
so the VAE in the source is redundant for the pack.

The builder unconditionally strips all `first_stage_model.*` keys from the output file. The size the
drop saves is a property of the source checkpoint, not a constant: the full SD1.5 checkpoint measured
on this machine carries **167,307,726 B (167.3 MB)** of `first_stage_model.*` tensors, and the pack
built from that family contains **zero** `first_stage_model.*` keys (§2.11).

### 8.4 Metadata & Serialization (`.comfy_quant`, `weight_scale`)

For each converted layer $m$:
1. $W_{\text{rot}} = \text{rotate\_linear}(W, H, gs)$ or $\text{rotate\_conv}(W, H, gs)$.
2. Quantize: $q = \text{clamp}(\text{round}(W_{\text{rot}} / s), -127, 127) \in \text{int8}$, with $s$ reduced over all non-output axes and stored in the weight's own rank.
3. Save to safetensors:
   * `model.diffusion_model.<m>.weight` $\leftarrow q$
   * `model.diffusion_model.<m>.weight_scale` $\leftarrow s$
   * `model.diffusion_model.<m>.comfy_quant` $\leftarrow$ the UTF-8 JSON bytes of
     `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":gs}`, stored as a **uint8 tensor**
     (`_encode` writes `torch.tensor(list(json.dumps(conf, separators=(",", ":")).encode("utf-8")),
     dtype=torch.uint8)`) — that byte tensor is what the runtime decodes.
4. Global metadata (the safetensors `metadata` argument, not a tensor):
   `_quantization_metadata` = the JSON string
   `{"format_version":"1.0","layers":{"<layer key>":{<same conf>}, ...}}`

## 9. Systematic Bias Correction & The Optimal $K$ Non-Monotonicity Curve

### 9.1 Mathematical Formulation of Systematic INT8 Shift

Quantizing weights induces a systematic non-zero mean shift in layer activations:

$$\Delta y = (W_q - W) \cdot x$$

Taking the expectation over the calibration data distribution:

$$E[\Delta y] \approx (W_q - W) \cdot E[x]$$

To cancel this drift, the systematic shift $\delta b$ is folded into the layer's additive bias parameter:

$$b_{\text{corrected}} = b_{\text{original}} - \delta b$$

* **Linear (2D):** $\delta b[o] = \sum_i (W_{q,\text{orig}} - W_{\text{orig}})[o, i] \cdot \mu[i]$
* **Conv2d (4D):** $\delta b[o] = \sum_{i, k_h, k_w} (W_{q,\text{orig}} - W_{\text{orig}})[o, i, k_h, k_w] \cdot \mu[i]$

where $\mu = E[x]$ is the mean activation vector across calibration passes, and
$W_{q,\text{orig}} = (q \cdot s) \cdot H$ is the dequantized weight **un-rotated back into the original
frame** — the builder reconstructs it from the packed pair before forming the error, because the pack
stores the rotated weight while the bias lives in the unrotated basis.

### 9.2 Activation Mean Collection ($E[x]$ via Calibration)

When `--bias_correction` is enabled, the builder runs a calibration pass (32 samples, 25 steps, seed
42) through `StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5")`,
overwriting the pipeline's UNet with this checkpoint's weights: the ComfyUI keys are remapped onto the
diffusers names by `unet_to_diffusers_mapping` and loaded with `strict=False`. Forward hooks on every
Conv2d/Linear accumulate the per-input-channel mean — `x.mean(dim=(0,2,3))` for a 4-D input,
`x.mean(dim=(0,1))` for 3-D, `x.mean(dim=0)` for 2-D — and the accumulated sums are divided by the call
count at the end. The hook names are the diffusers names, so the means are translated back to the
checkpoint's own names before use.

### 9.3 The Error Cancellation Trade-off

A critical architectural invariant governs bias correction:
* **INT8 Layers:** Receive bias correction, actively canceling first-order systematic drift ($E[\Delta y] \to 0$).
* **Protected FP16 Layers:** Kept at pristine weights, but receive **zero bias correction**.

§2.9 derives the consequence: promoting a layer from INT8 to FP16 trades its weight error for its
bias correction, which is why the curve is not monotonic.

### 9.4 Empirical Proof of Non-Monotonicity ($K=0 \to 40 \to 80 \to 100$)

The interaction between weight precision and bias correction produces a pronounced **non-monotonic quality curve** as $K$ increases. The file sizes in this table are transcribed from the sweep record in [How to quantize SD1.5](How%20to%20quantize%20SD1.5.md); the pack artifact physically present on this machine is a different build — a $K=20$ pack measuring 1,136,107,991 B (§2.11) — and is not one of the rows below.

| Pack Variant | Protected Count $K$ | Mean Final Cosine | Same-Image Seeds | Bifurcated Seeds | File Size | Architectural Mechanism |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Native INT8** | 0 | 0.96265 | 13 / 25 | 0 / 25 | 1058.6 MB | All layers INT8; all layers receive bias correction. |
| **HSWQ $K=40$** | 40 | 0.96212 | 14 / 25 | 0 / 25 | ~1115 MB | **Buys nothing.** Quality matches native; top 40 layers alone do not separate trajectory sensitivity. |
| **HSWQ $K=80$** (single forward) | **80** | **0.97622** | **18 / 25** | **0 / 25** | **1167.5 MB** | **Optimal inflection point.** +0.0136 gain over native; captures all high-sensitivity decoder skip connections. |
| **HSWQ $K=80$** (trajectory) | **80** | **0.97542** | **16 / 25** | **0 / 25** | **1160.4 MB** | The trajectory criterion at the same K: 0.0008 below the single-forward pack, still above native (+0.01277). |
| **HSWQ $K=100$** (single forward) | 100 | 0.97400 | 16 / 25 | 0 / 25 | 1193.5 MB | **Performance cliff.** Drops below $K=80$ while costing +26 MB more memory. |

```
Trajectory Cosine
   0.978 ─┐
   0.976 ─┤                  ★ K=80 (0.97622) - Optimal Peak
   0.974 ─┤                                      ▼ K=100 (0.97400) - Degradation
   0.972 ─┤
   0.970 ─┤
   0.968 ─┤
   0.966 ─┤
   0.964 ─┤
   0.962 ─┤   ▲ Native (0.96265)
          └───┴──────────────┴───────────────────┴───────────────> Protected Layers (K)
             K=0            K=40               K=80            K=100
```

> [!IMPORTANT]
> **Why More Protection Degrades Quality:**
> Moving from $K=80$ to $K=100$ promotes 20 additional layers from INT8 to FP16. However, those 20 layers lose their systematic bias correction. Because these layers possess moderate-to-low trajectory sensitivity, the gain from preserving their weight precision is smaller than the loss incurred by stripping away their systematic error cancellation. Past $K=80$, promoting layers actively harms model fidelity.

---

## 10. ComfyUI In-Workflow Integration (Zero Terminal Commands)

SD1.5 HSWQ v1.1 is fully integrated into ComfyUI custom nodes (`comfyui_nodes/hswq_sd15_quantize.py`), executing the entire 3-step pipeline in-process without manual CLI execution.

### 10.1 `HSWQ Diag Impact (ConvRot INT8)` (Step 1)
* Node class `HSWQDiagImpact` in `comfyui_nodes/hswq_sdxl_diag_impact.py`; the `model_type`
  pulldown selects the family (`["SDXL", "SD1.5"]`).
* Input: connected `model` (the checkpoint's UNet) and optional `clip`.
* Parameters that are active for SD1.5: `model_type = "SD1.5"`, `steps = 25`. The SD1.5 branch
  imports `sd1.5/diagimpact_sd15.py` **into this process** and runs it in-process; the seeds are the
  script's own default `--seeds "42,137"` and the metric is `relmse`. The other widgets (`seed`,
  `width`, `height`, `cfg`, `sampler`, `scheduler`, `prompt`, `negative`, `group_size`) are marked
  SDXL only in their tooltips; SD1.5 fixes the 64×64 latent.
* Output: `impact_json` — the path of `impact/impact_sd15_traj_<model stem>.json` (spaces in the
  stem replaced by underscores, matching the script's own default name) — and a `report` string.
* The node does not re-derive the candidate count; the count is the loaded checkpoint's (§5.1).

### 10.2 `HSWQ Load Diag Impact Json` & `ImpactSwitch`
* Node class `HSWQLoadDiagImpactJson` in `comfyui_nodes/hswq_sdxl_load_impact_json.py` lists
  previously generated `impact_sd15_traj_*.json` files from the repo's `impact/` directory in a
  dropdown, so a recorded ranking can be re-used without re-running Step 1.
* An `ImpactSwitch` (`Switch (Any)`) routes either the live diagnosis (Input 1) or the precomputed
  profile (Input 2) to the quantizer.

### 10.3 `HSWQ Quantize ConvRot INT8` (`model_type = "SD1.5"`) (Step 2 & Step 3)
* Node class `HSWQQuantize` in `comfyui_nodes/hswq_sd15_quantize.py`, `CATEGORY = "HSWQ/Quantize"`,
  `TITLE = "HSWQ Quantize ConvRot INT8"`.
* Consumes `model`, `clip`, `vae`, and `impact_json`; `model_type` branches the family
  (`["SD1.5", "SDXL"]`).
* SD1.5 branch: runs `sd1.5/quantize_sd1.5_hswq_v1.1.py` (Step 2 — top-$K$ FP16 protection, ConvRot
  INT8 packing, VAE stripping, CLIP pass-through), then the deterministic 25-seed trajectory gate
  `benchmark/sd1.5_int8_traj_compare.py` (Step 3), streaming the evaluation table to a `ShowText`
  node.
* `k_layers` is the protected-layer count (the widget's tooltip records the production value 80),
  and `bias_correction` toggles the systematic INT8 bias fold (§9).

## 11. The Deterministic 25-Seed Trajectory Gate

Acceptance is judged by `benchmark/sd1.5_int8_traj_compare.py`.

### 11.1 Fixed configuration and hardcoded 25-seed list

| Item | Value (script default) |
|---|---|
| Seeds | hardcoded 25 integers (overridable with `--seeds`): `42, 137, 849, 2024, 7391, 18429, 53082, 149206, 382715, 826401, 1938502, 4710928, 8391642, 15820493, 36192847, 71058294, 128491703, 285039184, 491730285, 762019483, 938174026, 1409285713, 2683910547, 3851729406, 4195820371` |
| Steps | 25 (`--steps` default) |
| Resolution | 512 × 512 (`--width` / `--height` default) → a $1\times4\times64\times64$ latent |
| CFG / sampler / scheduler | 7.0 / `dpmpp_2m` / `karras` (script defaults) |
| Prompt / negative | `masterpiece, best quality, 1girl, solo, standing, simple background` / empty |

Both FP16 baseline and INT8 pack are initialized with identical CPU-generated noise tensors per seed, so the comparison is paired.

### 11.2 Bifurcation Detection Threshold ($\Delta \cos > 0.05$)

Trajectory bifurcation occurs when a quantized model suddenly jumps into a different attractor basin:

$$\Delta \cos_i = \cos(x_{i-1}^{\text{FP16}}, x_{i-1}^{\text{INT8}}) - \cos(x_i^{\text{FP16}}, x_i^{\text{INT8}})$$

$$\text{Bifurcated} \iff \max_{i \in [1, T]} (\Delta \cos_i) > 0.05$$

A bifurcated seed generates a completely different image composition (catastrophic failure), whereas gradual drift ($\Delta \cos_i \le 0.05$) preserves overall semantic content.

### 11.3 Production Gate Criteria

The gate is stated in [How to quantize SD1.5](How%20to%20quantize%20SD1.5.md) as:

| Metric | Gate | The measured k80 pack |
| :--- | :--- | :--- |
| **Mean Final Latent Cosine** | $\ge \mathbf{0.97}$ | 0.97542 |
| **Bifurcated Seeds** | $\mathbf{0 / 25}$ | 0 / 25 |

The same-image count ($\cos \ge 0.98$) is reported by the script but is **not** a pass/fail criterion —
a pack whose mean cosine clears 0.97 with zero bifurcations passes even if some seeds drift.

## 12. Empirical Benchmark Matrix (14 Models / 350 Seeds)

Evaluated across 14 SD1.5 checkpoints (350 trajectory trials in total). Every number in the table
below is transcribed from the source of record, `benchmark result/benchmark_sd1.5_int8.md`, whose own
source is the raw log `benchmark result/score_sd1.5_int8.txt`.

The **same-image** count is the number of seeds whose final latent cosine is $\ge 0.98$
(`SAME_IMG_COS`); the **bifurcated** count is the number of seeds whose per-step cosine drop exceeds
`BIFURC_DROP = 0.05` (§11.2).

### 12.1 Cross-Model Summary Table

| Model Checkpoint | Setup | HSWQ Mean Cosine (↑) | Native Mean Cosine (↑) | $\Delta$ Cosine | HSWQ Mean MSE (↓) | Native Mean MSE (↓) | Same-Image HSWQ / Native | Bifurcated HSWQ / Native | HSWQ Speedup (↑) | Winner |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.5xxmix9realistic_v40 0.5BRA7** | 1on k80 | **0.97542** | 0.96265 | **+0.01277** | **1.0432** | 1.4793 | 16/25 · 13/25 | 0/25 · 0/25 | **+23.2%** | **HSWQ** |
| **0.5xxmix9realistic_v40+0.5chilledReGenericV3** | 1on k80 | **0.95362** | 0.92644 | **+0.02718** | **1.3338** | 2.1379 | 10/25 · 7/25 | 0/25 · 0/25 | **+20.1%** | **HSWQ** |
| **0.5yayoiMix_v25+0.5againmix_v22** | 1on k80 | **0.97642** | 0.96010 | **+0.01632** | **1.0225** | 1.7696 | 18/25 · 11/25 | 0/25 · 0/25 | **+38.6%** | **HSWQ** |
| **0.5yayoiMix_v25+0.5voidnoisecore_r1733** | 1on k80 | 0.97461 | **0.97517** | −0.00056 | **0.7950** | 0.8165 | 16/25 · 15/25 | 0/25 · 0/25 | **+35.1%** | **Native** |
| **0.5yayoiMix_v25+0.5xxmix9realistic_v40** | 1on k80 | **0.96321** | 0.94839 | **+0.01482** | **1.1880** | 1.8368 | 16/25 · 12/25 | 0/25 · 0/25 | **+31.3%** | **HSWQ** |
| **0.7_0.6hassaku+0.4dreamshaper+0.3anylora** | 1on k80 | **0.98061** | 0.95456 | **+0.02605** | **0.6838** | 1.6371 | 16/25 · 9/25 | 0/25 · 0/25 | **+15.1%** | **HSWQ** |
| **0.7_0.7hassaku+0.3dreamshaper_8_0.3anylora** | 1on k82 | **0.96012** | 0.94130 | **+0.01882** | **1.3003** | 1.9021 | 14/25 · 11/25 | 0/25 · 0/25 | **+22.6%** | **HSWQ** |
| **0.7chilledReGenericV3+0.3uberRealisticMerge_v13** | 1on k80 | **0.97332** | 0.95932 | **+0.01400** | **0.7180** | 1.0755 | 15/25 · 13/25 | 0/25 · 0/25 | **+25.1%** | **HSWQ** |
| **0.7xxmix9realistic_v40+0.3BRA7** | 1on k80 | **0.97332** | 0.96174 | **+0.01158** | **0.9861** | 1.5077 | 18/25 · 16/25 | 0/25 · 0/25 | **+24.5%** | **HSWQ** |
| **0.9chilledReGenericV3+0.1BRA7** | 1on k80 | **0.97352** | 0.96501 | **+0.00851** | **0.7374** | 0.9488 | 16/25 · 14/25 | 0/25 · 0/25 | **+24.1%** | **HSWQ** |
| **0.9chilledReGenericV3+0.1majicmixRealistic_v7** | 1on k80 | **0.98043** | 0.96837 | **+0.01206** | **0.5184** | 0.7346 | 19/25 · 14/25 | 0/25 · 0/25 | **+8.7%** | **HSWQ** |
| **againmix_v22** | 1on k80 | **0.96171** | 0.94865 | **+0.01306** | **1.8043** | 2.3448 | 10/25 · 6/25 | 0/25 · 0/25 | **+25.1%** | **HSWQ** |
| **calicomix_v95** | 1on k80 | **0.97720** | 0.96554 | **+0.01166** | **1.0223** | 1.4930 | 18/25 · 13/25 | 0/25 · 0/25 | **+21.0%** | **HSWQ** |
| **cyberrealistic_final** | 1on k80 | **0.97099** | 0.93497 | **+0.03602** | **0.9546** | 2.0972 | 16/25 · 10/25 | 0/25 · 1/25 | **+26.1%** | **HSWQ** |
| **Family Average** | — | **0.97104** | 0.95516 | **+0.01588** | **1.0077** | 1.5558 | 218/350 · 164/350 | **0/350** · 1/350 | **+24.3%** | **HSWQ (13/14 models)** |

* **HSWQ Outperformed Native on 13 of the 14 models** (the exception is
  `0.5yayoiMix_v25+0.5voidnoisecore_r1733`, where native is ahead by 0.00056 mean cosine), with the
  largest gain **+0.03602** (`cyberrealistic_final`) and a family-average gain of **+0.01588**.
* **Mean latent MSE:** 1.0077 (HSWQ) vs 1.5558 (native) — a **35.2% error reduction** at family level.
* **Zero bifurcations under HSWQ:** 0 of 350 seeds. Native produced 1 bifurcated seed out of 350
  (`cyberrealistic_final`).
* **Inference acceleration:** HSWQ delivered an average **+24.3%** wall-clock speedup per seed over
  the FP16 baseline (the largest being +38.6% on `0.5yayoiMix_v25+0.5againmix_v22`).
* **Same-image rate:** 218/350 (62.3%) under HSWQ vs 164/350 (46.9%) under native.

## 13. Runtime Loader Architecture & Thread-Local Invariants

### 13.1 `comfy_kitchen` Limitations (Missing INT8 Conv2d Kernel)

ComfyUI's standard `comfy_kitchen` backend implements INT8 GEMM for 2D `Linear` layers
(`comfy_kitchen.backends.cuda.int8_linear`), but its ConvRot dequantizers are **2-D only**: the
loader records the exact failure —

> "Kitchen dequantize_int8_convrot_* is 2D-only. Stamping Params.convrot=True on 4D then
> `.dequantize()` raises `NoCapableBackendError` (exactly 2D)."

So a 4-D Conv2d weight carrying `comfy_quant` with `"convrot": true` cannot be dequantized by the
stock path. Attempting to load an SD1.5 INT8 pack through ComfyUI's default loader therefore executes
Conv2d layers in raw integer mode or an unpatched float cast, generating immediate NaNs — which is
exactly what the builder's own comment records:

> "Linear AND Conv2d both go INT8. comfy_kitchen has no int8_conv, but the HSWQ loader's
> `_patch_ops_decode_and_conv()` installs the Conv2d path. Running an INT8 Conv2d pack WITHOUT that
> arm is what produced NaN."

### 13.2 `_patch_ops_decode_and_conv()` & Thread-Local Storage (`_int8_quant_conv_tls`)

The HSWQ runtime patches the execution graph via `_patch_ops_decode_and_conv()` in the loader package
(`nodes/sd1.5 int8/comfy_quant_int8.py`):
* It rebinds `comfy.ops._load_quantized_module` to a wrapper that normalizes the `comfy_quant` tensor
  (`_normalize_comfy_quant_tensor`) before the original loader runs — a malformed or legacy
  `comfy_quant` blob is dropped rather than crashing the load.
* It installs the Conv2d path. `_arm_hswq_conv2d_convrot` recognizes a 4-D `QuantizedTensor` whose
  params carry `convrot=True`, and **swaps the kernel-side flag off** (`dataclasses.replace(params,
  convrot=False)`) while keeping the rotation on the module side
  (`module._hswq_convrot = True`, `module._hswq_convrot_groupsize = gs`). The rotation therefore
  stays in the loader's own hands instead of reaching kitchen's 2-D-only dequantizer.
* `_int8_conv_rot_imma` then executes the layer as a true W8A8 GEMM: the activation is permuted to
  NHWC, rotated online (`_rotate_activation_nhwc`), im2col'd, row-wise quantized with kitchen's
  CUDA quantizer, multiplied against the offline-rotated INT8 weight with `torch._int_mm`, and the
  int32 accumulator is dequantized by (activation row scale × weight out-channel scale) before the
  fp16 bias is added. The Hadamard matrix is cached on the module
  (`module._hswq_convrot_H`), so the rotation matrix is not rebuilt per call.
* Thread-local variable `_int8_quant_conv_tls` gates the execution scope: `_int8_quant_conv_scope()`
  sets `active = True` around the INT8 load helpers only, so the Conv2d injection never runs for
  FP16 `MixedPrecisionOps` loads.

### 13.3 ConvRot Gate Conditions & the Fallback Contract

`_int8_conv_rot_imma` returns `None` — and the caller falls back to the fp16 path — when any of these
gates fail:

| Gate | Condition |
|---|---|
| dtype / device / rank | `x.dtype` in (fp16, bf16), `x.is_cuda`, `x.ndim == 4` |
| geometry | `groups == 1`, all `dilation == 1`, `padding_mode == "zeros"`, no `weight_function` residency |
| channels | `C % gs == 0` |
| payload | the quantized payload is int8 with `ndim == 4` and shape `(o, ic, kh, kw)` matching the activation |
| alignment | `k_dim % 8 == 0` and `o % 8 == 0` |
| work size | `T = B * H_out * W_out >= 16` |

The Conv2d path also caches the prepared weight matrix and its scales on the module
(`_hswq_imma_wcache`, keyed by the payload's data pointer, version and bake version), so the
per-call cost is the activation rotation plus the GEMM, not a weight dequantization.

### 13.4 Vendored Patch Module Traps & Prestartup Script Requirements

ComfyUI loads custom nodes dynamically. If multiple copies of the patch module exist across custom
node directories, each maintains an isolated thread-local storage object. Calling `load_unet_hswq_weight_dtype` ensures that all vendored thread-local flags are synchronized simultaneously before model execution begins.

## 14. Forbidden Mistakes & Operational Contracts

| Forbidden Action | Technical Consequence | Enforced Remediation |
|---|---|---|
| **Using Arithmetic Step-Averaging on SD1.5** | Over-weights early encoder blocks; under-weights critical decoder skip lines (`output_blocks.6.0.skip_connection`). | Evaluate exclusively the terminal latent state divergence $x_T$ at step 25 (§3). |
| **Injecting Perturbations in Rotated Space ($q \cdot s$)** | Measures the Hadamard rotation matrix transformation instead of quantization noise, completely inverting layer rankings. | Always inject in the original frame: $(q \cdot s) \cdot H$ (§2.6, §6.1). |
| **Quantizing CLIP Text Encoder on SD1.5** | Destabilizes prompt conditioning semantics for zero meaningful VRAM savings. | Enforce 100% byte-identical pass-through of all `cond_stage_model.*` tensors (§8.2). |
| **Retaining Embedded VAE (`first_stage_model.*`)** | Carries redundant weights into the pack (167.3 MB in the source checkpoint measured here). | Unconditionally drop `first_stage_model.*` at pack serialization (§8.3). |
| **Treating $K$ as Monotonic (Pushing Past $K=80$)** | Layers lose systematic INT8 bias correction; overall quality drops (0.97622 $\to$ 0.97400 at $K=100$). | Measure $K$ empirically; adopt $K=80$ as the optimal balance point (§9.4). |
| **Storing 4D Conv2d Scale as Flat $(O,)$ Vector** | Breaks PyTorch broadcasting semantics across $(O, 1, 1, 1)$, triggering NaNs during Conv2d execution. | Enforce rank-4 scale tensor $(O, 1, 1, 1)$ for all 4D weights (§6.4). |
| **Using Subprocess Terminal Commands (`run_command`)** | Triggers interactive UI approval prompts, disrupting headless execution. | Drive all quantization, testing, and Git operations via native MCP tools (§10). |
| **Reading a ranking as if it were measured on a different architecture family** | The candidate set is a property of the checkpoint: 282 layers on a pruned-attention SD1.5 UNet, 794 on a full one. | Recount the candidates for the checkpoint in hand before choosing $K$ (§5.1). |

## 15. Key Formulas & Function Map

| Concept | Mathematical Formula / Implementation | Primary Function / Script |
|---|---|---|
| **Regular Hadamard Matrix** | $H_{4} = \begin{bmatrix} 1 & 1 & 1 & -1 \\ 1 & 1 & -1 & 1 \\ 1 & -1 & 1 & 1 \\ -1 & 1 & 1 & 1 \end{bmatrix}, \quad H_{gs} = \frac{1}{\sqrt{gs}} H_4^{\otimes \log_4 gs}$; symmetric, orthogonal, norm-preserving, and an involution ($H^{-1}=H$) | `build_hadamard(gs)` in `quantize_sd1.5_hswq_v1.1.py` and `diagimpact_sd15.py` (§2.2) |
| **2D Linear Rotation** | $W_{\text{rot}} = W \cdot H^T \quad (g = C_{\text{in}} / gs)$ | `rotate_linear(w, h, gs)` (§2.3) |
| **4D Conv2d Rotation** | Flatten $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times K_H \times K_W}\to [C_{\text{out}} \cdot K_H \cdot K_W, C_{\text{in}}]$, rotate along $C_{\text{in}}$, permute back | `rotate_conv(w, h, gs)` (§2.3) |
| **Runtime rotation contract** | $(x\mathcal H)\,W_{\text{rot}}^{\top} = x\,W^{\top}$ | the weight/activation rotation pair is the identity; the stored basis is the rotated one (§2.3) |
| **Packer scale (stored)** | $s_o = \max_{j\notin\text{out}}\lvert W_{\text{rot}}[o,j]\rvert / 127$, stored as $(O,1)$ or $(O,1,1,1)$ | `quant_rowwise(w)` in `quantize_sd1.5_hswq_v1.1.py` (§2.5) |
| **Diagnostic scale (transient)** | $s = \max_{k}\lvert W_{\text{rot}}[n,k]\rvert / 127$, $(O,1)$ or $(O,k_H,k_W,1)$; never written to disk | `quant_dequant(w, gs)` in `diagimpact_sd15.py` (§2.5) |
| **Injected reconstruction** | $\hat W = (Q\,\operatorname{diag}(s))\,\mathcal H$ — the original frame, i.e. exactly the shipped layer | `quant_dequant` (§2.6) |
| **Euler / DDPM trajectory** | $\sigma_k=\operatorname{linspace}(1,0,T+1)_k$, $t_k=999\sigma_k$, $x_{k+1}=x_k-\varepsilon_k(\sigma_k-\sigma_{k+1})$ | `run_trajectory()` in `diagimpact_sd15.py` (§2.7) |
| **Terminal Divergence Metric** | $\text{impact}(l) = \frac{1}{|S|}\sum_{s}\frac{\|x_T(l,s) - x_{\text{ref},T}(s)\|_2^2}{\|x_{\text{ref},T}(s)\|_2^2}$ (or $1-\cos$) | `diagimpact_sd15.py` — `relmse` inline, `--metric` selects; the seeds and the fixed inputs come from `make_fixed_inputs` (§2.7, §6.3) |
| **Systematic Bias Fold** | $\delta b = (W_{q,\text{orig}} - W_{\text{orig}}) \cdot E[x], \quad b \leftarrow b - \delta b$ | `bias_delta()` in `quantize_sd1.5_hswq_v1.1.py`; the activation means come from `collect_act_means` (§2.8) |
| **Byte-cost score (not applied)** | $\text{score}(l) = \text{impact}(l)/C(l)$ | available as a formula; the builder sorts by plain impact (§7.1) |
| **Size identity** | $\text{saving}(N,K)=2NK-(NK+4N)=NK-4N$ | one converted Linear (§2.10) |
| **Bifurcation Detector** | $\max_{i} (\cos(x_{i-1}^{\text{FP16}}, x_{i-1}^{\text{INT8}}) - \cos(x_i^{\text{FP16}}, x_i^{\text{INT8}})) > 0.05$ | `BIFURC_DROP = 0.05` and `SAME_IMG_COS = 0.98` in `benchmark/sd1.5_int8_traj_compare.py` (§11.2) |
| **ComfyUI In-Workflow Execution** | Step 1 Diag $\to$ Step 2 Pack Builder $\to$ Step 3 Trajectory Gate | `HSWQQuantizeConvRotINT8.quantize()` in `comfyui_nodes/hswq_sd15_quantize.py` |
