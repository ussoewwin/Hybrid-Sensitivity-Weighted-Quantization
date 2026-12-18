---
license: other
base_model:
- OpenMOSS-Team/MOSS-Image-Base
tags:
- text-to-image
- moss-image
- moss
- quantized
- int8
- convrot
- hswq
- comfyui
- anime
pipeline_tag: text-to-image
---

# Hybrid-Sensitivity-Weighted-Quantization (HSWQ) — MOSS-Image ConvRot INT8

<p align="center">
  <img src="https://raw.githubusercontent.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/main/icon.png" width="128">
</p>

High-fidelity **HSWQ ConvRot INT8** quantization for **MOSS-Image** diffusion models. Combines FULL ConvRot INT8 (orthogonal Hadamard rotation along input channels, `groupsize=256`, `int8_tensorwise`) with **HSWQ v1.1 trajectory-impact reverse protection** (`moss/diag_impact.py` → `moss/gen_reverse_int8.py`), returning the highest-impact layers to their original BF16/FP16 precision to preserve trajectory fidelity—especially critical on anime-style MOSS-Image checkpoints.

- **Technical repository:** [https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)
- **How to quantize (MOSS-Image ConvRot INT8):** [md/How to quantize MOSS-Image.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/How%20to%20quantize%20MOSS-Image.md)
- **Technical guide:** [md/MOSS_ConvRot_INT8_HSWQ_Technical_Guide.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/MOSS_ConvRot_INT8_HSWQ_Technical_Guide.md)
- **MOSS-Image ConvRot INT8 Benchmark Test Results (published tables):** [benchmark result/benchmark_moss_int8.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/benchmark%20result/benchmark_moss_int8.md)
- **Companion text encoder (Qwen3.5-9B HSWQ ConvRot INT8):** [ussoewwin/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP](https://huggingface.co/ussoewwin/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP)
- **ComfyUI Loader & Tools:** [ComfyUI-HSWQ-Loader-and-Tools](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools)

---

## 📦 Available Models

| Filename | Base Model | Version / Recipe | Quantization | File Size | Baseline Size | SHA256 | License |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `OneObsession_BASE_v2_hswq_1off_r100.safetensors` | [One obsession_MOSS](https://civitai.red/models/3039453?modelVersionId=3515058) | BASE v2 (`1off`, `r100`) | HSWQ v1.1 Reverse ConvRot INT8 (`int8_tensorwise`, 100 layers kept in BF16/FP16) | **~7.84 GB** (7.30 GiB) | ~10.16 GB (9.47 GiB BF16) | `d398bb2e0f315211e90191d3d506cef987f1b87bf7d86ec53162c9129cc579c9` | Civitai Custom (Credit Req., No Deriv., Image/Rent/Sell) / Apache-2.0 (Base) |

---

## 📊 Benchmark (25-Seed Latent Trajectory)

Deterministic 25-seed latent-trajectory comparison on `OneObsession_BASE_v2` (25 steps, 1024×1024, CFG 1.0, `euler` / `simple`; see [`benchmark result/score_moss_int8.txt`](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/benchmark%20result/score_moss_int8.txt)):

| Model | Mean Final Cosine (↑) | Min / Max Cosine | Mean Final MSE (↓) | Bifurcated Seeds (↓) | Avg Wall Time / Seed | Trajectory Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Original FP16 / BF16 | 1.00000 | — | 0.0000 | 0/25 (0%) | 15.67s | Baseline |
| Native ConvRot INT8 (Full Model) | 0.90663 | 0.62502 / 0.99278 | 0.1861 | 4/25 (16%) | 6.82s (+56.5%) | 4/25 same-image, 17/25 drifted, 4/25 bifurcated |
| **HSWQ v1.1 Reverse ConvRot INT8 (`1off`, `r100`)** | **0.95108** (+0.04446) | **0.74043 / 0.99605** | **0.0980** (−47.4% error) | **1/25 (4%)** | **11.68s (+25.4%)** | **5/25 same-image, 19/25 drifted, 1/25 bifurcated (19/25 wins)** |

*Note: Anime-style MOSS-Image checkpoints are substantially more sensitive to uniform INT8 quantization than realistic-photo checkpoints (plain all-INT8 drops to 0.90663 mean cosine with 4/25 bifurcations). HSWQ v1.1 reverse protection (`r100`) lifts mean cosine above 0.95 and cuts latent MSE nearly in half.*

---

## 🚀 Usage in ComfyUI

1. Ensure `comfy_kitchen` is installed for ConvRot INT8 execution (and optionally install [ComfyUI-HSWQ-Loader-and-Tools](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools)).
2. Place `OneObsession_BASE_v2_hswq_1off_r100.safetensors` into your ComfyUI diffusion models directory:
   ```text
   ComfyUI/models/diffusion_models/
   ```
   *(or `ComfyUI/models/unet/`)*
3. Load the checkpoint with the standard **`Load Diffusion Model`** (`UNetLoader`) node: ComfyUI's mixed-precision ops read the `int8_tensorwise` + `convrot` metadata natively without requiring manual dequantization.
4. Load the text encoder and VAE separately (MOSS-Image has no embedded VAE):
   - **Text Encoder (`CLIPLoader`, type `moss_image`):** Qwen3.5-9B checkpoint (e.g. [Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP](https://huggingface.co/ussoewwin/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP)).
   - **VAE (`VAELoader`):** `flux2-vae.safetensors`.

---

## 📜 Credits & License

### Base Models & Upstream Terms
These models are derivatives of their respective creators. All credit for aesthetic tuning, fine-tuning, and model training belongs to the original creators.
- **One obsession_MOSS (`BASE v2`)**: Created by [maxfeifei8](https://civitai.red/user/maxfeifei8) ([Model Page](https://civitai.red/models/3039453?modelVersionId=3515058)).
  - **Civitai Permissions:** Attribution required (`allowNoCredit: false`), Commercial Use allowed (`Image`, `RentCivit`, `Rent`, `Sell`), Derivatives disallowed (`allowDerivatives: false`), Different License disallowed (`allowDifferentLicense: false`).
- **Base Architecture:** [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) (`Apache-2.0`).

### Quantization Framework
- **HSWQ / ConvRot INT8 Pipeline**: [Hybrid-Sensitivity-Weighted-Quantization (HSWQ)](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization) (quantization scripts and tooling licensed under `AGPL-3.0`).

---

**Disclaimer:** These models are provided for optimization and research purposes. Please adhere to the original licenses and creator terms of the base models.

## 📚 Detailed documentation

- [md/How to quantize MOSS-Image.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/How%20to%20quantize%20MOSS-Image.md)
- [md/MOSS_ConvRot_INT8_HSWQ_Technical_Guide.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/MOSS_ConvRot_INT8_HSWQ_Technical_Guide.md)
- [benchmark result/benchmark_moss_int8.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/benchmark%20result/benchmark_moss_int8.md)
