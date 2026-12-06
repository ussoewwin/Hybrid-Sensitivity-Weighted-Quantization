---
license: other
base_model: black-forest-labs/FLUX.1-Krea-dev
tags:
- text-to-image
- krea2
- quantized
- int8
- convrot
- hswq
- comfyui
- photorealistic
pipeline_tag: text-to-image
---

# Hybrid-Sensitivity-Weighted-Quantization (HSWQ) — Krea2 ConvRot INT8

<p align="center">
  <img src="https://raw.githubusercontent.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/main/icon.png" width="128">
</p>

High-fidelity **HSWQ ConvRot INT8** quantization for **Krea2** (`SingleStreamDiT`) diffusion models. Combines fixed structure blacklist protection (`first.`, `last.`, `mod.`, `norm`, `projector`, `tmlp`, `txtmlp`, `tproj`, `txtfusion`, `bias`), float32 preservation, and data-driven 4-axis composite sensitivity ranking (DualMonitor $E[x^2]$ × HistCosine V5 × NVFP4 measured error × SVD Leverage) with FULL ConvRot INT8 (orthogonal Hadamard rotation along input channels, `groupsize=256`, `int8_tensorwise`).

- **Technical details:** [https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)
- **How to quantize (Krea2 ConvRot INT8):** [md/How to quantize Krea2.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/How%20to%20quantize%20Krea2.md)
- **ComfyUI Loader for ConvRot INT8:** [ComfyUI-HSWQ-Loader-and-Tools](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools)
- **Krea2 ConvRot INT8 Benchmark Test Results (published tables):** [benchmark result/benchmark_krea2_int8.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/benchmark%20result/benchmark_krea2_int8.md)

---

## 📦 Available Models

| Filename | Base Model | Version | Quantization | File Size | License |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `moodyKrea2MixUncensoredV8SEGoes_v8se_hswq_128_covrot_int8.safetensors` | [Moody Krea 2 Mix](https://civitai.red/models/2731187?modelVersionId=3353325) | V8SE | HSWQ ConvRot INT8 (`int8_tensorwise`) | ~14.13 GB (13.16 GiB) | Civitai Custom (Credit Req., No Deriv., RentCivit) / FLUX.1-dev NC (Base) |

---

## 📊 Benchmark (Reference)

Deterministic 25-seed latent-trajectory comparison on `moodyKrea2MixUncensoredV8SEGoes_v8se_bf16` (12 steps, 1024×1024, CFG 1.0, `euler` / `simple`; see [benchmark result/benchmark_krea2_int8.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/benchmark%20result/benchmark_krea2_int8.md)):

| Model | Mean Final Cosine (↑) | Mean Final MSE (↓) | Bifurcated Seeds (↓) | Trajectory Verdict |
| :--- | :--- | :--- | :--- | :--- |
| Original BF16 / FP16 | 1.0000 | 0.0000 | 0/25 (0%) | Baseline |
| Native ConvRot INT8 (Full Model) | 0.95265 | 0.1119 | 2/25 (8%) | 7/25 same-image, 16/25 drifted |
| **HSWQ ConvRot INT8 (`1off`)** | **0.97671** | **0.0551** | **0/25 (0%)** | **16/25 same-image, 9/25 drifted** |

---

## 🚀 Usage in ComfyUI

1. Install [ComfyUI-HSWQ-Loader-and-Tools](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools) and ensure `comfy_kitchen` is installed for ConvRot INT8 execution.
2. Place the downloaded `.safetensors` file into your ComfyUI diffusion models directory:
   ```
   ComfyUI/models/diffusion_models/
   ```
   *(or `ComfyUI/models/unet/`)*
3. Load the checkpoint with `Load Diffusion Model` / `UNetLoader` alongside a compatible Krea2 Text Encoder (`Qwen3-VL-4B`, `CLIPType.KREA2`) and Krea2 VAE.

---

## 📜 Credits & License

### Base Models & Upstream Terms
These models are derivatives of their respective creators. All credit for aesthetic tuning and model training belongs to the original creators.
- **Moody Krea 2 Mix (V8SE)**: Created by [catlover1937](https://civitai.red/user/catlover1937) ([Model Page](https://civitai.red/models/2731187?modelVersionId=3353325)).
  - **Civitai Permissions:** Attribution required (`allowNoCredit: false`), Commercial Use limited to `RentCivit` (`allowCommercialUse: RentCivit`), Derivatives disallowed (`allowDerivatives: false`), Different License disallowed (`allowDifferentLicense: false`).
- **Base Architecture:** [black-forest-labs/FLUX.1-Krea-dev](https://huggingface.co/black-forest-labs/FLUX.1-Krea-dev) (`FLUX.1-dev Non-Commercial License`).

### Quantization Framework
- **HSWQ / ConvRot INT8 Pipeline**: [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization) (quantization scripts and tooling licensed under `AGPL-3.0`).

---

**Disclaimer:** These models are provided for optimization and research purposes. Please adhere to the original licenses and non-commercial / creator terms of the base models.

## 📚 Detailed documentation

- [md/How to quantize Krea2.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/How%20to%20quantize%20Krea2.md)
- [benchmark result/benchmark_krea2_int8.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/benchmark%20result/benchmark_krea2_int8.md)
