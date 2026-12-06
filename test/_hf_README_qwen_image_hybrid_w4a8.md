---
license: other
base_model:
- Qwen/Qwen-Image-Edit
- Qwen/Qwen-Image-Edit-2511
tags:
- image-to-image
- image-editing
- qwen-image
- qwen-image-edit
- abliterated
- quantized
- w4a8
- int4
- int8
- convrot
- asym_w4a8_int8
- hswq
- comfyui
pipeline_tag: image-to-image
---

# Hybrid-Sensitivity-Weighted-Quantization (HSWQ) — Qwen Image Edit Hybrid ConvRot W4A8

<p align="center">
  <img src="https://raw.githubusercontent.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/main/icon.png" width="128">
</p>

High-fidelity **Reverse-Method Hybrid ConvRot W4A8** (`asym_w4a8_int8` + `int8_tensorwise`) quantization for **Qwen-Image-Edit** diffusion models. Built from a complete **ConvRot INT8** pack via per-layer **trajectory-impact** ranking (`Qwen_Image/diag_impact.py` → `Qwen_Image/gen_reverse_w4a8.py`), moving the lowest-impact layers first into 4-bit ConvRot W4A8 while keeping sensitivity-critical layers in ConvRot INT8 and shape-critical boundary tensors in their original precision.

- **Technical repository:** [https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)
- **How to quantize (Qwen Image Edit Hybrid ConvRot W4A8):** [md/How to quantize Qwen Image Edit - Hybrid ConvRot W4A8.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/How%20to%20quantize%20Qwen%20Image%20Edit%20-%20Hybrid%20ConvRot%20W4A8.md)
- **Technical guide:** [md/QwenImageEdit_Hybrid_ConvRot_W4A8_Technical_Guide.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/QwenImageEdit_Hybrid_ConvRot_W4A8_Technical_Guide.md)
- **Benchmark results (25 seeds):** [benchmark result/benchmark_qwen_image_w4a8.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/benchmark%20result/benchmark_qwen_image_w4a8.md)
- **Companion text encoder (Qwen2.5-VL-7B HSWQ ConvRot INT8):** [ussoewwin/Qwen2.5-VL-7B-Instruct-abliterated](https://huggingface.co/ussoewwin/Qwen2.5-VL-7B-Instruct-abliterated)
- **ComfyUI Loader & Tools:** [ComfyUI-HSWQ-Loader-and-Tools](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools)

---

## 📦 Available Models

| Filename | Base Model | Version / Recipe | Quantization | File Size | Baseline Size | License |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `qwen-image-editablitrated-v1.6_hswq_1off_r600_hybrid_convrot_w4a8.safetensors` | [Qwn-Image-Edit-abliterated](https://civitai.red/models/2246542?modelVersionId=2553500) | v1.6-bf16 (`1off`, `r600`) | Hybrid ConvRot W4A8 (`asym_w4a8_int8` + `int8_tensorwise`) | **~14.18 GB** (13.21 GiB) | ~40.86 GB (38.05 GiB BF16) | Civitai Model Terms / Apache-2.0 (Base) |

---

## 🔬 Hybrid Architecture & Precision Layout

The hybrid pack mixes three precision tiers in a single `.safetensors` file:

| Layer Class | Format | Scope |
| :--- | :--- | :--- |
| **W4A8** | `asym_w4a8_int8` (`group_size=16`, `convrot_groupsize=256`, 16-entry Lloyd-Max codebook, INT8 activations) | Lowest-impact layers selected by trajectory-impact ranking (`r600`) |
| **ConvRot INT8 Protect** | `int8_tensorwise` + `convrot` (`convrot_groupsize=256`) | Remaining eligible transformer layers kept in 8-bit |
| **Base Dtype (Untouched)** | Source dtype (BF16 / FP32) | Shape-critical boundary tensors (`img_in`, `txt_in`, `time_text_embed.timestep_embedder.linear_1`, `time_text_embed.timestep_embedder.linear_2`, `norm_out.linear`, `proj_out`) and all 1D tensors |

---

## 📊 Benchmark (25-Seed Latent Trajectory)

Deterministic 25-seed latent-trajectory comparison on `Qwn-Image-Edit-abliterated` (`1off`, `r600`; see [benchmark result/benchmark_qwen_image_w4a8.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/benchmark%20result/benchmark_qwen_image_w4a8.md)):

| Model | Mean Final Cosine (↑) | Min / Max Cosine | Mean Final MSE (↓) | Bifurcated Seeds (↓) | Trajectory Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Original FP16 / BF16 | 1.00000 | — | 0.0000 | 0/25 (0%) | Baseline |
| Native ConvRot W4A8 (All Layers) | 0.90523 | 0.73123 / 0.97081 | 0.1904 | 3/25 (12%) | 0/25 same-image, 22/25 drifted, 3/25 bifurcated |
| **HSWQ Reverse Hybrid W4A8 (`1off`, `r600`)** | **0.98122** (+0.07599) | **0.92915 / 0.99841** | **0.0397** (−79% error) | **0/25 (0%)** | **17/25 same-image, 8/25 drifted (25/25 wins)** |

---

## 🚀 Usage in ComfyUI

1. Place `qwen-image-editablitrated-v1.6_hswq_1off_r600_hybrid_convrot_w4a8.safetensors` into your ComfyUI diffusion models directory:
   ```text
   ComfyUI/models/diffusion_models/
   ```
   *(or `ComfyUI/models/unet/`)*
2. Load the model directly with **`Load Diffusion Model`** (or **`UNetLoader`**): ComfyUI core (`comfy/ops.py` grouped-int8 branch) reads `asym_w4a8_int8` and `int8_tensorwise` metadata natively without requiring manual dequantization.
3. Load the text encoder and VAE separately:
   - **Text Encoder (`CLIPLoader`, type `qwen_image`):** Qwen2.5-VL-7B checkpoint (e.g. [Qwen2.5-VL-7B-Instruct-abliterated](https://huggingface.co/ussoewwin/Qwen2.5-VL-7B-Instruct-abliterated) or `qwen_2.5_vl_7b_fp8_scaled.safetensors`).
   - **VAE (`VAELoader`):** Qwen-Image VAE (`qwen_image_vae.safetensors`).
4. **LoRA Note:** ComfyUI core does not apply float LoRA deltas onto 4-bit packed `asym_w4a8_int8` weights (16 code levels round small deltas away). Apply LoRAs at FP16/BF16 prior to quantization if needed.

---

## 📜 Credits & License

### Base Models & Upstream Terms
These models are derivatives of their respective creators. All credit for model merging, aesthetic tuning, and training belongs to the original creators.
- **Qwn-Image-Edit-abliterated (`v1.6-bf16`)**: Created by [ddpm_jcc](https://civitai.red/user/ddpm_jcc) ([Model Page](https://civitai.red/models/2246542?modelVersionId=2553500)).
  - **Civitai Permissions:** Credit not required (`allowNoCredit: true`), Commercial Use allowed (`Image`, `RentCivit`, `Rent`, `Sell`, `SellMerge`), Derivatives allowed (`allowDerivatives: true`), Different License allowed (`allowDifferentLicense: true`); subject to the respective licenses of merged community LoRAs.
- **Base Architecture**: [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) / [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) (Qwen Team, `Apache-2.0`).

### Quantization Framework
- **HSWQ / ConvRot W4A8 Pipeline**: [Hybrid-Sensitivity-Weighted-Quantization (HSWQ)](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization) (quantization scripts and tooling licensed under `AGPL-3.0`).

---

**Disclaimer:** These models are provided for optimization and research purposes. Please adhere to the original licenses and terms of the base models and merged components.

---

## 📚 Detailed documentation

- [md/How to quantize Qwen Image Edit - Hybrid ConvRot W4A8.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/How%20to%20quantize%20Qwen%20Image%20Edit%20-%20Hybrid%20ConvRot%20W4A8.md)
- [md/QwenImageEdit_Hybrid_ConvRot_W4A8_Technical_Guide.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/QwenImageEdit_Hybrid_ConvRot_W4A8_Technical_Guide.md)
- [benchmark result/benchmark_qwen_image_w4a8.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/benchmark%20result/benchmark_qwen_image_w4a8.md)
