# Hybrid-Sensitivity-Weighted-Quantization (HSWQ)

<p align="center">
  <img src="https://raw.githubusercontent.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/main/icon.png" width="128">
</p>

High-fidelity **ConvRot INT8** (SDXL, Krea2, SD1.5, MOSS-Image), **Hybrid ConvRot NVFP4** (Z Image Turbo) and **Hybrid ConvRot W4A8** (Flux1, Qwen Image) quantization for diffusion models. HSWQ uses **sensitivity** and **importance** analysis instead of naive uniform cast. SD1.5 ships as a **trajectory-impact hybrid**: a measured per-layer trajectory impact ranks every ConvRot-eligible layer, the top-K stay FP16, and the rest go ConvRot INT8 (UNet only - CLIP untouched, VAE dropped).

## Supported Models

- **ConvRot INT8 (SDXL, reverse hybrid):** FP16 checkpoint as the only input; a per-layer **trajectory-impact** measurement (`sdxl/diag_impact_sdxl.py`) ranks the layers left in the measurement pool, then the **k lowest-impact layers** are packed as **FULL ConvRot INT8** while **every other layer stays FP16** (`sdxl/gen_reverse_int8_sdxl.py`; the one-command driver `sdxl/auto_reverse_int8_sdxl.py` selects this converter by default, `--legacy-gen` selects `sdxl/gen_reverse_int8_sdxl_v1.1.py`, which uses the artifact-era boundary set). The production pipeline does not measure every eligible layer: the V3.1 selector protects **77 matmul layers** at FP16 on the reference checkpoint (73 non-boundary + 4 boundary), so the impact measurement covers the remaining pool (715 of 788 eligible layers). The ranking is measured on the actual sampling trajectory, so it captures the nonlinear error amplification that static weight-space saliency cannot represent. Guide: [How to quantize SDXL](md/How%20to%20quantize%20SDXL.md). Technical details: [Diag → Reverse Hybrid Quantization (SDXL, v1.1) — Technical Guide](md/Diag_Reverse_SDXL_v1.1_Technical_Guide.md).
- **ConvRot INT8 (SD1.5, trajectory-impact hybrid):** A measured per-layer **trajectory impact** (`sd1.5/diagimpact_sd15.py`) ranks every ConvRot-eligible layer: hold the rest pristine, replace ONE layer by its ConvRot INT8 reconstruction in the original frame, run the same 25-step trajectory, record `rel_mse` against the pristine run. The **top-K** stay FP16 and the rest go ConvRot INT8 (`sd1.5/quantize_sd1.5_hswq_v1.1.py`, with optional INT8-only bias correction). **CLIP is not quantized** and the **VAE is dropped**. **K is not a method constant**: it is chosen per checkpoint by sweeping the protected count and taking the point where the mean stops paying for the extra bytes (the run tag carries that count as `k<N>`, e.g. `k80`). Both ends of that curve fail - a smaller set scores the same as native (the protection buys nothing) and a larger one scores *lower* while costing more, because a protected layer keeps its FP16 weights but loses the INT8 bias correction that cancels its systematic error. The retired **HSWQ V1.0** selector (`archives/quantize_sd1.5_hswq_v1.0.py`) ranked protection from static weight-space statistics and its protection set scored the same as native - the defect was the criterion, not the quantizer. Guide: [How to quantize SD1.5](md/How%20to%20quantize%20SD1.5.md). Technical details: [Diag Impact → Forward Top-K Hybrid Quantization (SD1.5, v1.1) — Technical Guide](md/Diag_Impact_SD1.5_v1.1_Technical_Guide.md).
- **ConvRot INT8 (Krea2):** Full HSWQ pipeline with structure blacklist protection (`first.`, `last.`, `mod.`, `norm`, `projector`, `tmlp`, `txtmlp`, `tproj`, `txtfusion`, `bias`) and data-driven 4-axis composite ranking (`Krea2/hswq_convrot_int8_krea2_v1.5.py`). For checkpoints where native ConvRot INT8 already reaches mean latent trajectory cosine $\ge 0.95$, native ConvRot INT8 is directly recommended. Guide: [How to quantize Krea2 ConvRot INT8](md/How%20to%20quantize%20Krea2.md).
- **Krea2 Hybrid ConvRot NVFP4:** **Development cancelled.** 4-bit precision (NVFP4) cannot maintain structural fidelity on Krea2 SingleStreamDiT; the measured 10-seed runs reached mean final latent trajectory cosine **0.92592** (native NVFP4 **0.89619**) on `moodyKrea2Mix_v70BF16` and **0.92238** (native **0.85489**) on `moodyCutieMixKrea2_v30`, with HSWQ bifurcations of 1/10 and 0/10 against the native packs' 3/10 and 7/10 - i.e. the native 4-bit packs fall below 0.90 and the HSWQ protection still does not close the gap. Those artifacts were withdrawn from this repository when the line was cancelled (commit `3e04b45`). Krea2 is supported strictly in **ConvRot INT8** only.
- **Z Image INT8 (HSWQ):** **Development and public release ended.** For Z Image, **native ConvRot INT8** already reaches roughly **SSIM > 0.99** in general, so a separate HSWQ Z Image 8-bit line is no longer developed or published. Use native ConvRot INT8 for Z Image 8-bit; HSWQ INT8 work continues for **SDXL**, **SD1.5** and **MOSS-Image**. Guide: [How to quantize Z Image](md/How%20to%20quantize%20Z%20Image.md).
- **Z Image Hybrid ConvRot NVFP4:** Built from a complete **native ConvRot INT8** UNet via the **reverse method** - layers are converted to NVFP4 in ascending order of per-layer impact (lowest-impact first). Unlike the conventional "protect top-important layers" approach, this stays in the low-error regime where single-layer ranking is valid. The number of NVFP4 layers varies per model (search the layer count; the run tag carries it as `nv<k>`, e.g. `nv99`, `nv100`). Calibrated with `input_scale = amax / 2688` in **TC (W4A4)** mode. Scripts: `Z_Image/diag_impact.py`, `Z_Image/gen_reverse_nvfp4.py`, `Z_Image/calib_input_scale_nvfp4.py`, `benchmark/zi_convrot_nvfp4_traj_compare.py`. Guide: [How to quantize Z Image - Hybrid ConvRot NVFP4](md/How%20to%20quantize%20Z%20Image%20-%20Hybrid%20ConvRot%20NVFP4.md). Technical details: [Reverse-Method Hybrid ConvRot NVFP4 (Z Image) — Technical Guide](md/ZImage_Hybrid_ConvRot_NVFP4_Technical_Guide.md).
- **Qwen Image Hybrid ConvRot W4A8:** Built from a complete **native ConvRot INT8** pack via the **reverse method** - the lowest-impact layers move first into ConvRot W4A8, and the remaining converted layers stay ConvRot INT8, so one file carries both formats. The W4A8 layer is `asym_w4a8_int8`: 4-bit codebook codes with a per-group (16) relative scale, a per-out-channel scale and a 16-entry codebook, ConvRot group size 256. Six shape-critical tensors (`img_in`, `txt_in`, `time_text_embed.timestep_embedder.linear_1`, `time_text_embed.timestep_embedder.linear_2`, `norm_out.linear`, `proj_out`) are never re-encoded to 4 bits: they stay **ConvRot INT8 in the pack**, and `img_in` / `proj_out` would otherwise halve the patch width the detector reads. `k` is not a method constant - it is chosen per checkpoint by searching the curve, and a run records its size as a `rNNN` tag, so `r600` is the run that moved 600 layers (measured: mean final cosine **0.98122**, min 0.92915, 0/25 bifurcated, mean latent MSE 0.0397 against the native all-W4A8 pack's 0.90523 with 3/25 bifurcations). A CUDA GPU with **48 GB or more VRAM** is recommended (the reference DiT is 38.05 GiB in bfloat16). Scripts: `Qwen_Image/diag_impact.py`, `Qwen_Image/gen_reverse_w4a8.py`, `benchmark/qwen_image_w4a8_traj_compare.py`. Guide: [How to quantize Qwen Image - Hybrid ConvRot W4A8](md/How%20to%20quantize%20Qwen%20Image%20-%20Hybrid%20ConvRot%20W4A8.md). Technical details: [Qwen Image Hybrid ConvRot W4A8 — Technical Guide](md/QwenImage_Hybrid_ConvRot_W4A8_Technical_Guide.md).
- **Flux1 Hybrid ConvRot W4A8:** Built from a complete **native ConvRot INT8** pack via the **reverse method** - the lowest-impact layers move first into ConvRot W4A8, and the remaining converted layers stay ConvRot INT8, so one file carries both formats. The W4A8 layer is `asym_w4a8_int8`: 4-bit codes with a per-group (16) scale, a per-out-channel scale and a 16-entry codebook, ConvRot group size 256. Boundary layers (`img_in`, `txt_in`, `vector_in`, `time_in`, `guidance_in`, `final_layer`, `*_mod`, `modulation`, `norm`) are never re-encoded to 4 bits: they stay ConvRot INT8 in the hybrid, at the width the FLUX detector reads (`img_in`, `txt_in`, `vector_in.in_layer` would otherwise be halved by the nibble packing). `k` is not a method constant - it is chosen per checkpoint by searching the curve. ComfyUI core reads the format, so the pack loads in **Load Diffusion Model** / **UNetLoader**; **LoRA** on a 4-bit pack needs the HSWQ loader, because 16 code levels round a LoRA delta away and the loader adds it as a factorised residual after the GEMM. Scripts: `Flux1/diag_impact.py`, `Flux1/gen_reverse_w4a8.py`, `benchmark/flux1_convrot_w4a8_traj_compare.py`. Guide: [How to quantize Flux1 - Hybrid ConvRot W4A8](md/How%20to%20quantize%20Flux1%20-%20Hybrid%20ConvRot%20W4A8.md). Technical details: [Flux1 Hybrid ConvRot W4A8 — Technical Guide](md/Flux1_Hybrid_ConvRot_W4A8_Technical_Guide.md).
- **ConvRot INT8 (MOSS-Image, HSWQ v1.0):** The **HSWQ v1.0** converter (`moss/hswq_convrot_int8_moss_v1.0.py`) is the main line for this family; `moss/native_convert_int8_moss.py` is the plain all-INT8 baseline it builds on. Model detection is the MOSS-Image signature (`shared_block_modulation.weight` + `layers.0.proj.ffn_up_gate.weight`, fatal on failure), and there is **no structure blacklist**: every ConvRot-eligible DiT Linear is packed (185 2-D weights and 0 4-D weights on the reference checkpoint). **`--keep_sensitive M` is required** - without it the converter packs exactly the layers the native converter packs and writes the same all-INT8 pack, so nothing is protected; with it the top M layers of the DualMonitor $E[x^2]$ × HistMSE composite ranking stay in their original dtype and the pack carries **185 − min(M, 185)** INT8 layers. `M` is a per-checkpoint search value, not a method constant, and no sweep of `M` is recorded for this family yet. Card 1 bias correction (`--bias_correction`) does apply here: 16 of the 185 layers carry bias (`no_bias=169`). Measured all-INT8 reference (native, and HSWQ v1.0 with `--keep_sensitive` omitted): 10,164,663,992 B → 5,088,552,570 B (≈ 50 % of the FP16 base), 25-seed trajectory gate mean final cosine **0.97779**, min 0.92547, 0/25 bifurcated. Guide: [How to quantize MOSS-Image](md/How%20to%20quantize%20MOSS-Image.md). Technical details: [HSWQ ConvRot INT8 (MOSS-Image, v1.0) — Technical Guide](md/MOSS_ConvRot_INT8_HSWQ_Technical_Guide.md). Technical details (v1.1 reverse): [HSWQ ConvRot INT8 (MOSS-Image, v1.1 Reverse) — Technical Guide](md/MOSS_ConvRot_INT8_HSWQ_v1.1_Reverse_Technical_Guide.md).
- **ConvRot INT8 (Text Encoder / ControlNet / Model Patch, individually built):** A separate **per-model track** for the families where the universal engine does not apply - each standard has one weight layout, so there is nothing to re-measure per checkpoint. The protection set comes from a measured **aggregate contribution** (per-block, float64), the threshold from the size/quality balance, and the kept tensors are stored FP16. Published as finished packs on Hugging Face (see below). Guide: [How to quantize Text Encoder, ControlNet and SAM 3 / 3.1](md/How%20to%20quantize%20Text%20Encoder%20and%20ControlNet.md).

**Technical details - active**

- **diag → forward top-K hybrid (SD1.5, v1.1):** [md/Diag_Impact_SD1.5_v1.1_Technical_Guide.md](md/Diag_Impact_SD1.5_v1.1_Technical_Guide.md) - the SD1.5 per-layer trajectory impact measured on terminal latent divergence ($x_T$ at step 25) without step-averaging, forward top-K FP16 protection, parameter byte-cost weighting, systematic INT8 bias correction, untouched CLIP pass-through, and embedded VAE removal; validated by the deterministic 25-seed trajectory gate.
- **diag → reverse hybrid (SDXL, v1.1):** [md/Diag_Reverse_SDXL_v1.1_Technical_Guide.md](md/Diag_Reverse_SDXL_v1.1_Technical_Guide.md) - the SDXL V3.1 selector (DualMonitor + V4 weighted-histogram MSE + full SVD, fixed 300 MiB FP16 protection) extended with the reverse step: per-layer ConvRot INT8 impact is measured on the production sampler, the k lowest-impact layers of the remaining pool are converted while every other layer (the protected set included) stays FP16; validated by the deterministic 25-seed latent-trajectory gate.
- **V5 histogram cosine:** [md/HSWQ_V5_Hybrid_SVD_RMS_Cosine_Technical_Guide.md](md/HSWQ_V5_Hybrid_SVD_RMS_Cosine_Technical_Guide.md) - Stage-3 amax search with the same SVD×RMS hybrid importance as V4, but **cosine similarity loss** on the importance-weighted magnitude histogram (not weighted MSE); includes a full MSE↔cosine mathematical comparison for quantization fidelity.

**Technical details - development ended (retained as technical assets)**

- **FP8:** [md/HSWQ_ Hybrid Sensitivity Weighted Quantization.md](md/HSWQ_%20Hybrid%20Sensitivity%20Weighted%20Quantization.md) - **FP8 development has ended**; this document is retained as a technical asset.
- **INT8 FP16-protect / pack overview:** [md/HSWQ_INT8_SDXL_Technical_Guide.md](md/HSWQ_INT8_SDXL_Technical_Guide.md) - **development ended**; this document is retained as a technical asset (static FP16-protect / pack path).

**ComfyUI Loader:** All HSWQ packs load with the custom node [ComfyUI-HSWQ-Loader-and-Tools](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools). Note: **model patches** (the Qwen-Image DiffSynth suite, the Z-Image Fun ControlNets) go in `models/model_patches/` and load with the **HSWQ Model Patch Loader** - the ComfyUI `ModelPatchLoader` cannot read the INT8 layout. ControlNets go in `models/controlnet/`.

**VAE:** the SDXL and SD1.5 ConvRot INT8 packs do not embed a VAE. The checkpoint-embedded VAE (`first_stage_model.*`) is removed at conversion, so decode with a separate VAE. The SD1.5 CLIP is copied through unchanged - same keys, same dtypes, no quantization artifacts.

**Quantized packs (Hugging Face):**
  - [ControlNet-models-ConvRot-INT8](https://huggingface.co/ussoewwin/ControlNet-models-ConvRot-INT8) - ConvRot INT8 ControlNets and model patches: Illustrious-XL (anytest A/B), SDXL 1.0 (union-pro-max), FLUX.1-dev (Union Pro 2.0), Qwen-Image-2512 (Fun Union 2602), Qwen-Image (Inpainting), and the Qwen-Image DiffSynth canny / depth / inpaint suite. Each pack lists its exact size, SHA256, the required ComfyUI directory and the measured gate.
  - [Clip-files-HSWQ-ConvRot-INT8](https://huggingface.co/ussoewwin/Clip-files-HSWQ-ConvRot-INT8) - ConvRot INT8 text-encoder packs (CLIP-L, CLIP-SAE ViT-L/14, Long-ViT-L, ViT-L-BEST, CLIP-ViT-bigG, CLIP-ViT-H, Flan-T5-XXL, Josiefied-Qwen3-0.6B).
  - [qwen3_4b_8b_abliterated_fp16_convrot_int8](https://huggingface.co/ussoewwin/qwen3_4b_8b_abliterated_fp16_convrot_int8) - Qwen3-4B, Qwen3-8B, Qwen3-VL-4B-Thinking.
  - [SAM3.1-HSWQ-ConvRot-INT8](https://huggingface.co/ussoewwin/SAM3.1-HSWQ-ConvRot-INT8) - SAM 3.1 Multiplex.

<p align="center">
  <img src="https://raw.githubusercontent.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/main/logo.png" width="400">
</p>

---

## Installation & Setup

```bash
# 1. Install PyTorch (CUDA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# 2. Install dependencies & quantization backend
pip install -r requirements.txt
pip install -U comfy_kitchen
pip install diffusers accelerate scikit-image
```

---

## How to quantize

> **ComfyUI Node Integration:** Progressive support for direct in-graph quantization inside ComfyUI via custom nodes (`comfyui_nodes/`) is currently underway. Support is available for **HSWQ Quantize ConvRot INT8** (`HSWQ Quantize ConvRot INT8`), **ConvRot INT8** (`Native ConvRot INT8 Quantize`, `model_type`: Z Image / Qwen Image / Krea2 / SDXL / SD1.5 / MOSS-Image), and additional model architectures / quantization formats will be rolled out sequentially.

- **SDXL (ConvRot INT8, reverse hybrid):** [How to quantize SDXL](md/How%20to%20quantize%20SDXL.md)
- **SD1.5 (ConvRot INT8, trajectory-impact hybrid):** [How to quantize SD1.5](md/How%20to%20quantize%20SD1.5.md) - the guide also records why the retired V1.0 selector failed, the trajectory-vs-single-forward ranking difference (38 of the top 80 layers disagree), and the loader trap in three parts. Full in-workflow ComfyUI node support is available via `HSWQ Diag Impact (ConvRot INT8)` + `HSWQ Load Diag Impact Json` + `HSWQ Quantize ConvRot INT8`.
- **Krea2 (ConvRot INT8):** [How to quantize Krea2 ConvRot INT8](md/How%20to%20quantize%20Krea2.md) - CLI (`Krea2/hswq_convrot_int8_krea2_v1.5.py`) and ComfyUI custom node (`Native ConvRot INT8 Quantize`, `model_type = "Krea2"`).
- **Z Image (ConvRot INT8):** [How to quantize Z Image](md/How%20to%20quantize%20Z%20Image.md) - CLI and ComfyUI custom node (`Native ConvRot INT8 Quantize`) quantization guide for the **general** ConvRot INT8 quantization method.
- **Z Image (Hybrid ConvRot NVFP4, reverse method):** [How to quantize Z Image - Hybrid ConvRot NVFP4](md/How%20to%20quantize%20Z%20Image%20-%20Hybrid%20ConvRot%20NVFP4.md) - CLI (`Z_Image/diag_impact.py`, `Z_Image/gen_reverse_nvfp4.py`, `Z_Image/calib_input_scale_nvfp4.py`)
- **Qwen Image (ConvRot INT8 / Hybrid ConvRot W4A8):** [How to quantize Qwen Image - Hybrid ConvRot W4A8](md/How%20to%20quantize%20Qwen%20Image%20-%20Hybrid%20ConvRot%20W4A8.md) - CLI (`Qwen_Image/native_convert_int8_convrot_qwen.py`, `Qwen_Image/gen_reverse_w4a8.py`) and ComfyUI custom node (`Native ConvRot INT8 Quantize`, `model_type = "Qwen Image"`).
- **Flux1 (ConvRot INT8 / Hybrid ConvRot W4A8):** [How to quantize Flux1 - Hybrid ConvRot W4A8](md/How%20to%20quantize%20Flux1%20-%20Hybrid%20ConvRot%20W4A8.md) - CLI (`Flux1/native_convert_int8_convrot_flux.py`, `Flux1/gen_reverse_w4a8.py`) and ComfyUI custom node (`Native ConvRot INT8 Quantize`, `model_type = "Flux1"`).
- **MOSS-Image (ConvRot INT8, HSWQ v1.0):** [How to quantize MOSS-Image](md/How%20to%20quantize%20MOSS-Image.md) - CLI (`moss/hswq_convrot_int8_moss_v1.0.py`, `--keep_sensitive` required; `moss/native_convert_int8_moss.py` is the all-INT8 baseline) and ComfyUI custom node (`Native ConvRot INT8 Quantize`, `model_type = "MOSS-Image"`).
- **Text Encoder / ControlNet / Model Patch (individually built, per-model track):** [How to quantize Text Encoder, ControlNet and SAM 3 / 3.1](md/How%20to%20quantize%20Text%20Encoder%20and%20ControlNet.md) - the **per-model track**, outside the HSWQ universal engine: each model's protection set comes from a measured aggregate contribution (Rules 1-8), verified through the loader the runtime uses on a fixed 256-item set. Carries the finished text-encoder, ControlNet and model-patch packs with their measured gates, and the finished-pack inventory (family / runtime object / directory / SHA256).
- **ControlNet & SAM 3 / 3.1 (ConvRot INT8):** [How to quantize Text Encoder, ControlNet and SAM 3 / 3.1](md/How%20to%20quantize%20Text%20Encoder%20and%20ControlNet.md) - ComfyUI custom node (`TE / ControlNet ConvRot INT8 Quantize`, `HSWQ SAM3 Loader`) in-graph quantization guide for ControlNet / ControlNet Union / Model Patch models and Segment Anything foundation models (SAM 3 / SAM 3.1 Multiplex).

---

## Architecture

1. **Dual Monitor System** - During calibration, two metrics are collected:
   - **Sensitivity** (output variance): layers that hurt image quality most if corrupted → kept in FP16 when selected by HSWQ. The **ConvRot INT8 (SDXL) reverse hybrid** does not use this static path: its FP16 set is the complement of the k lowest-impact layers measured directly on the sampling trajectory.
   - **Importance:** V1 uses per-channel input mean-abs; V4 uses per-element SVD leverage × RMS magnitude hybrid → weights of the weighted histogram.
   **Technical details:** [Dual Monitor System - Technical Guide](md/Dual_Monitor_System_Technical_Guide.md).

2. **Rigorous grid / pack simulation**
   - **ConvRot INT8 (SDXL reverse hybrid):** each candidate layer's ConvRot INT8 reconstruction is injected on the FP16 baseline and propagated through the production sampler; the resulting trajectory drift ranks the layers. The k lowest-impact layers are packed (`rotate → per-channel INT8`); the rest stay FP16. Technical details: [Diag → Reverse Hybrid Quantization (SDXL, v1.1) — Technical Guide](md/Diag_Reverse_SDXL_v1.1_Technical_Guide.md).
   - **ConvRot INT8 (SD1.5 trajectory-impact hybrid):** each candidate layer's ConvRot INT8 reconstruction in the original frame is injected on the FP16 baseline; terminal latent divergence $x_T$ at step 25 ranks the layers. The top-K highest-impact layers stay FP16; the rest convert to ConvRot INT8 with systematic bias correction. Technical details: [Diag Impact → Forward Top-K Hybrid Quantization (SD1.5, v1.1) — Technical Guide](md/Diag_Impact_SD1.5_v1.1_Technical_Guide.md).

3. **Weighted Histogram Optimization** - Finds parameters that minimize quantization error using an importance-weighted histogram (not a plain frequency histogram).
   - **V1 / Fast:** per-channel importance (activation mean-abs) drives the histogram. **Technical details:** [Weighted Histogram MSE - Technical Guide](md/Weighted_Histogram_MSE_Technical_Guide.md).
   - **V4 (SVD × RMS hybrid, MSE):** per-element importance blends **SVD structural leverage** \(L(i,j)=(U_i\cdot\sigma)^2\cdot(V_j)^2\) with **RMS magnitude**; \(\alpha\) tilts toward SVD on heavy-tailed layers (retained as technical asset). **Technical details:** [HSWQ V4 SVD-RMS - Technical Guide](md/HSWQ_V4_Hybrid_SVD_RMS_Technical_Guide.md).
   - **V5 (SVD × RMS hybrid, cosine):** same hybrid importance family as V4; Stage-3 objective is **importance-weighted cosine loss** \(L=1-\langle x,q\rangle_H/(\|x\|_H\|q\|_H)\) against the physical FP8 E4M3 quantize-dequantize map (scale-invariant angular fidelity; reduces absolute-tail blackmail of \(\Delta^*\)). Source: `histogram/weighted_histogram_cosine_v5.py`. **Technical details:** [HSWQ V5 SVD-RMS Cosine - Technical Guide](md/HSWQ_V5_Hybrid_SVD_RMS_Cosine_Technical_Guide.md).
4. **Trajectory-Sensitivity Impact Ranking** - Ranks each layer by the divergence its
   quantization error actually causes after propagating through the full model and sampler
   (dynamical importance, replacing static weight-space saliency).
   - **Reverse method (SDXL ConvRot INT8):** the FP16 checkpoint is the only input; each candidate
     layer's ConvRot INT8 error is injected one at a time and the production sampler is run, so the
     ranking follows the real sampling trajectory. The k lowest-impact layers are packed as ConvRot
     INT8 and the rest stay FP16.
   - **Forward method (SD1.5 ConvRot INT8):** the FP16 checkpoint is the only input; each candidate layer's ConvRot INT8 reconstruction in the original frame is injected one at a time and evaluated on terminal latent divergence ($x_T$ at step 25) without step-averaging (which dilutes critical decoder skip errors). The top-K highest-impact layers stay in FP16, and the remaining layers convert to ConvRot INT8 with systematic bias correction.
   - **Reverse method (Z Image Hybrid ConvRot NVFP4):** start from the complete native ConvRot INT8 UNet
     (error ≈ 0) and convert layers to NVFP4 in ascending impact order; single-layer ranking stays
     valid in the low-error additivity regime.
   - **Universal theory:** error interaction (Taylor cross terms, error cancellation), nonlinear
     amplification (Lyapunov-style growth), marginal effects, and Shapley-style attribution -
     why per-layer static measures (histogram MSE / cosine / SVD) cannot predict joint quantization
     error; applies to any iterative sampling system, not a specific model. Sources:
     `sdxl/diag_impact_sdxl.py` (SDXL), `sd1.5/diagimpact_sd15.py` (SD1.5), `Z_Image/diag_impact.py` (Z Image). **Technical details:**
     [Trajectory-Sensitivity Impact Ranking -
     Technical Guide](md/diag_impact_trajectory_sensitivity_technical_guide.md).

---

## Recommended Parameters

- **Samples:** 32 (recommended) - number of calibration samples (**same for FP8 and ConvRot INT8**).
- **Steps:** 25 - number of inference steps per sample during calibration (**same for FP8 and ConvRot INT8**).
- **ConvRot group size (SDXL reverse hybrid):** power of 4 (default 256 from the script CLI; drops to the largest power-of-4 divisor per layer).
- **ConvRot group size (SD1.5 trajectory-impact hybrid):** 256 (power-of-4 Hadamard rotation across 2D Linear and 4D Conv2d).
- **Trajectory steps (SDXL reverse hybrid gate):** 25 steps x 25 random seeds (same as the validation benchmark).
- **Trajectory steps (SD1.5 trajectory impact & gate):** 25 steps (seed 42 for Step 1 diagnosis; deterministic 25-seed set for Step 3 gate validation).
- **Top-K protection count (SD1.5):** sweep K around 80 (e.g. K=80 on the reference checkpoint, which protects ~108.9 MB in FP16 - the measured difference between the 1167.5 MB HSWQ pack and the 1058.6 MB native INT8 pack - for the critical decoder skip connections and attention heads).

---

## Benchmark (Reference)

| Model | Metric | Score | File size | Compatibility |
| :--- | :--- | :--- | :--- | :--- |
| Original FP16 | 25-seed trajectory cosine mean | 1.000 | 100% | High |
| Native ConvRot INT8 (all convertible layers) | 25-seed trajectory cosine mean | 0.94584–0.95516 measured family averages (SDXL 0.95204, SD1.5 0.95516, Krea2 0.94584); Z Image native INT8 measured separately | ~50–52% of the FP16 base | High |
| **HSWQ ConvRot INT8 (SDXL, reverse hybrid)** | 25-seed trajectory cosine mean | **0.96920** family average over 20 models (native 0.95204), model range 0.94184–0.98860, **1/500 bifurcated (0.2%)** | **71%** (4,923,161,506 B of a 6.94 GB FP16 base, k=597) | **High** (ComfyUI INT8) |
| **HSWQ ConvRot INT8 (SD1.5, trajectory impact)** | 25-seed trajectory cosine mean | **0.97104** family average over 14 models (native 0.95516); reference pack at K=80 scores **0.97542** on the trajectory criterion and **0.97622** on the single-forward criterion (native 0.96265), **0/25 bifurcated** | **57%** (1167.5 MB vs 2033.8 MB) | **High** (ComfyUI INT8) |
| **HSWQ ConvRot INT8 (Krea2)** | 25-seed trajectory cosine mean | **0.96740** family average over 8 models (native 0.94584), model range 0.95397–0.97671, **3/200 bifurcated (1.5%)** | **~55%** (HSWQ keeps BF16-sensitive layers; the native pack reaches ~50%) | **High** (ComfyUI INT8) |
| **Z Image Hybrid ConvRot NVFP4** | 20-seed trajectory cosine mean | **0.96025–0.97366** over 11 checkpoints (native NVFP4 0.90049–0.94680), **0/20 bifurcated** on every checkpoint (native 4/220) | **39%** (4.8 GB hybrid vs a 12.3 GB FP16 base; the pack is (208 − k) INT8 + k NVFP4) | **High** (ComfyUI NVFP4) |

File size is reduced by **29–61%** vs FP16, depending on the family and the precision mix of the pack.

Two conditions of the table above are worth stating explicitly, because they limit how the numbers compare:

- The Z Image row is **20-seed** and the seeds come in two different sets, its `attention mode` is recorded as `sdpa` on one checkpoint only and no GEMM mode is recorded, so it is **not directly comparable** with the 25-seed gate used by the other families.
- The native ConvRot INT8 row lists the measured family averages of the same three 25-seed benchmarks as the HSWQ rows above (SDXL, SD1.5, Krea2). The native Z Image INT8 measurement uses a different protocol (latent MSE / SSIM on the decoded image view), so it is reported separately rather than folded into that row.

**Benchmark reports:**
- **SDXL (ConvRot INT8):** [trajectory (25 seeds)](benchmark%20result/benchmark_sdxl_int8.md)
- **SD1.5 (ConvRot INT8):** [trajectory (25 seeds)](benchmark%20result/benchmark_sd1.5_int8.md)
- **Krea2 (ConvRot INT8):** [trajectory (25 seeds)](benchmark%20result/benchmark_krea2_int8.md)
- **Z Image (Hybrid ConvRot NVFP4):** [trajectory (20 seeds)](benchmark%20result/benchmark_zi_nvfp4.md)
- **Z Image (ConvRot INT8):** [latent MSE / SSIM](benchmark%20result/benchmark_zi_int8.md)
- **Flux1 (Hybrid ConvRot W4A8):** [trajectory (25 seeds)](benchmark%20result/benchmark_flux1_w4a8.md)
- **Qwen Image (Hybrid ConvRot W4A8):** [trajectory (25 seeds)](benchmark%20result/benchmark_qwen_image_w4a8.md)
- **MOSS-Image (ConvRot INT8):** [trajectory (25 seeds)](benchmark%20result/benchmark_moss_int8.md)

---

## Security

A pack is audited for a backdoor before it is published, and the audit works on the model
the pack is quantized from, because a pack cannot carry behaviour its source does not
carry: the tensors are compared against the model the pack declares to be built on, every
difference is traced to the edit that model itself makes, and the result is searched for
any input that changes how it behaves.

The published verdicts are split by the evidence that closes them:

- **Closed at weight level** - the pack is a byte-identical re-quantization of its source, and
  the source itself shows no added material across every tensor.
- **Behavioural probes only** - the weight level is not closed. These verdicts rest on
  behavioural probes, and the probe itself has a measured blind spot: it detected **0 of 28**
  LoRA-planted triggers and flagged the clean base in **20 of 28** cases, so a "none detected"
  result in this class carries lower evidential weight and does not establish the absence of a
  backdoor.

The measurements behind that are in [md/backdoor/Backdoor_Audit_Verdicts.md](md/backdoor/Backdoor_Audit_Verdicts.md).

## Changelog

Version history and release notes are in [CHANGELOG.md](CHANGELOG.md).

---

## Base Repositories

This project is built upon the following repositories:

| Repository | In-repo path | Upstream |
| :--- | :--- | :--- |
| **[ComfyUI](https://github.com/Comfy-Org/ComfyUI)** | `ComfyUI-master/` | [@Comfy-Org](https://github.com/Comfy-Org) - The most powerful and modular diffusion model GUI, API and backend with a graph/nodes interface. |
