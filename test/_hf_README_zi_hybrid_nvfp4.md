---
license: other
base_model: Tongyi-MAI/Z-Image-Turbo
tags:
- text-to-image
- z-image
- zi
- nunchaku
- svdq
- quantized
- nvfp4
- comfyui
- controlnet
- photorealistic
library_name: nunchaku
---

# Hybrid-Sensitivity-Weighted-Quantization (HSWQ)

<p align="center">
  <img src="https://raw.githubusercontent.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/main/icon.png" width="128">
</p>

High-fidelity Hybrid ConvRot NVFP4 quantization for **Z-Image Turbo** diffusion models. Built from a complete **native ConvRot INT8** UNet via the **reverse method** (converting lowest-impact layers to NVFP4 in ascending order of trajectory impact). This is highly useful for users who need to strictly manage their VRAM resources (~53–58% savings) while maintaining high image fidelity and completely eliminating trajectory bifurcations.

**Technical details:** [https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)

**How to quantize (Z-Image Hybrid NVFP4):** [md/How to quantize Z Image - Hybrid NVFP4.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/How%20to%20quantize%20Z%20Image%20-%20Hybrid%20NVFP4.md)

**ComfyUI Loader for ConvRot NVFP4:** To use these models in ComfyUI, please use this custom node: [ComfyUI-HSWQ-Loader-and-Tools](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools)

**Z Image ConvRot NVFP4 Benchmark Test Results (published tables):** [benchmark result/benchmark_zi_nvfp4.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/benchmark%20result/benchmark_zi_nvfp4.md)

## 📦 Available Models
| Filename | Base Model | Version | License |
| :--- | :--- | :--- | :--- |
| `moodyProMix_zitV13_hswq_hybrid_nv80_convrot_nvfp4.safetensors` | [Moody Pro Mix](https://civitai.red/models/620406?modelVersionId=3025713) | zit v1.3 (nv80) | Civitai Terms (Credit Req., No Deriv., RentCivit) / Apache-2.0 (Base) |
| `moodyProMix_collectorsEdition_hswq_hybrid_nv90_convrot_nvfp4.safetensors` | [Moody Pro Mix](https://civitai.red/models/620406?modelVersionId=3161628) | Collector's Edition (nv90/nv100) | Civitai Terms (Credit Req., No Deriv., RentCivit) / Apache-2.0 (Base) |
| `moodyRealMix_zitV7_hswq_hybrid_nv100_convrot_nvfp4.safetensors` | [Moody Real Mix](https://civitai.red/models/621441?modelVersionId=3005060) | zit v7.0 (nv100) | Civitai Terms (Credit Req., No Deriv., RentCivit) / Apache-2.0 (Base) |
| `moodyRealMix_xhsEdition_hswq_hybrid_nv110_convrot_nvfp4.safetensors` | [Moody Real Mix](https://civitai.red/models/621441?modelVersionId=3092393) | XHS Edition (nv100/nv110) | Civitai Terms (Credit Req., No Deriv., RentCivit) / Apache-2.0 (Base) |
| `darkBeast30BF16INT8_dbzit9DIMRclaw_hswq_hybrid_nv100_convrot_nvfp4.safetensors` | [DarkBeast 7X](https://civitai.red/models/2242173?modelVersionId=2788849) | dbzit9 DIMRclaw (nv100) | Civitai Permissive (No Credit, Full Commercial, Deriv. OK) / Apache-2.0 (Base) |
| `unstableRevolution_V3Fp16_hswq_hybrid_nv90_convrot_nvfp4.safetensors` | [unStable Revolution ZIT](https://civitai.red/models/2193942?modelVersionId=2852808) | v3.0 FP16 (nv90/nv100) | Civitai Terms (No Credit, No Deriv., RentCivit) / Apache-2.0 (Base) |
| `gonzalomoZpop_insta2_hswq_hybrid_nv80_convrot_nvfp4.safetensors` | [GonzaLomo ZPop](https://civitai.red/models/2192562?modelVersionId=2845943) | insta2 (nv80/nv100) | Civitai Permissive (No Credit, Image & RentCivit, Deriv. OK) / Apache-2.0 (Base) |
| `divingZImageTurbo_v70Fp16_hswq_hybrid_nv90_convrot_nvfp4.safetensors` | [Diving-Z-Image Turbo](https://civitai.red/models/2276359?modelVersionId=3126573) | v7.0 FP16 (nv90/nv99) | Civitai Terms (Credit Req., Deriv. OK, RentCivit) / Apache-2.0 (Base) |
| `beyondREALITY_V30_hswq_hybrid_nv100_convrot_nvfp4.safetensors` | [BEYOND REALITY](https://civitai.red/models/1090420?modelVersionId=2648189) | v3.0 (nv100) | Civitai Permissive (No Credit, Full Commercial, Deriv. OK) / Apache-2.0 (Base) |
| `2127ZImageAsianUtopian_v40Turbo_hswq_hybrid_nv100_convrot_nvfp4.safetensors` | [2127 - Z Image Asian Utopian](https://civitai.red/models/2247533?modelVersionId=3146189) | v4.0 Turbo (nv100) | Civitai Terms (Credit Req., Image & RentCivit, No Deriv.) / Apache-2.0 (Base) |
| `copaxTimeless_xplusZ13_hswq_hybrid_nv100_convrot_nvfp4.safetensors` | [Copax TimeLess](https://civitai.red/models/118111?modelVersionId=2587092) | xplus Z13 (nv100) | Civitai Terms (No Credit, Image & RentCivit, No Deriv.) / Apache-2.0 (Base) |
| `unstablebastard_v14_hswq_hybrid_nv100_convrot_nvfp4.safetensors` | [UnstableBastard](https://civitai.red/models/2135695?modelVersionId=3095862) | v1.4 (nv100) | Civitai Terms (Credit Req., No Deriv., RentCivit) / Apache-2.0 (Base) |
| `zimageTurboByStable_2602BF16_hswq_hybrid_nv100_convrot_nvfp4.safetensors` | [Zimage Turbo by Stable Yogi](https://civitai.red/models/2221503?modelVersionId=2668773) | 2602 BF16 (nv99/nv100) | Civitai Terms (Credit Req., Image & RentCivit, No Deriv.) / Apache-2.0 (Base) |

## 📜 Credits & License

### 🏆 Special Acknowledgement
We extend our deepest respect and gratitude to the **Nunchaku Team** for their groundbreaking work on SVDQ quantization and for sharing their models with the community. This collection relies heavily on their research and original implementation.
- **Original Repository:** [nunchaku-tech/nunchaku-sdxl](https://huggingface.co/nunchaku-tech/nunchaku-sdxl)

### Base Models & Upstream Terms
These models are derivatives of their respective creators. All credit for aesthetic tuning and model training belongs to the original creators.
- **Moody Pro Mix**: Created by [catlover1937](https://civitai.red/user/catlover1937) ([Model Page](https://civitai.red/models/620406)) — `allowNoCredit: false`, `allowCommercialUse: RentCivit`, `allowDerivatives: false`, `allowDifferentLicense: true`.
- **Moody Real Mix**: Created by [catlover1937](https://civitai.red/user/catlover1937) ([Model Page](https://civitai.red/models/621441)) — `allowNoCredit: false`, `allowCommercialUse: RentCivit`, `allowDerivatives: false`, `allowDifferentLicense: false`.
- **DarkBeast 7X (`DBZiT9 DIM RClaw`)**: Created by [AiMeASOP](https://civitai.red/user/AiMeASOP) ([Model Page](https://civitai.red/models/2242173?modelVersionId=2788849)) — `allowNoCredit: true`, `allowCommercialUse: Image, RentCivit, Rent, Sell, SellMerge`, `allowDerivatives: true`, `allowDifferentLicense: true`.
- **unStable Revolution ZIT**: Created by [Peli86](https://civitai.red/user/Peli86) ([Model Page](https://civitai.red/models/2193942?modelVersionId=2852808)) — `allowNoCredit: true`, `allowCommercialUse: RentCivit`, `allowDerivatives: false`, `allowDifferentLicense: false`.
- **UnstableBastard**: Created by [BastardOG](https://civitai.red/user/BastardOG) ([Model Page](https://civitai.red/models/2135695?modelVersionId=3095862)) — `allowNoCredit: false`, `allowCommercialUse: RentCivit`, `allowDerivatives: false`, `allowDifferentLicense: false`.
- **GonzaLomo ZPop**: Created by [GBRX](https://civitai.red/user/GBRX) ([Model Page](https://civitai.red/models/2192562?modelVersionId=2845943)) — `allowNoCredit: true`, `allowCommercialUse: Image, RentCivit`, `allowDerivatives: true`, `allowDifferentLicense: true`.
- **Diving-Z-Image Turbo**: Created by [DivingSuit](https://civitai.red/user/DivingSuit) ([Model Page](https://civitai.red/models/2276359?modelVersionId=3126573)) — `allowNoCredit: false`, `allowCommercialUse: RentCivit`, `allowDerivatives: true`, `allowDifferentLicense: false`.
- **BEYOND REALITY**: Created by [Nurburgring](https://civitai.red/user/Nurburgring) ([Model Page](https://civitai.red/models/1090420?modelVersionId=2648189)) — `allowNoCredit: true`, `allowCommercialUse: Image, RentCivit, Rent, Sell, SellMerge`, `allowDerivatives: true`, `allowDifferentLicense: true`.
- **2127 - Z Image Asian Utopian**: Created by [hinablue](https://civitai.red/user/hinablue) ([Model Page](https://civitai.red/models/2247533?modelVersionId=3146189)) — `allowNoCredit: false`, `allowCommercialUse: Image, RentCivit`, `allowDerivatives: false`, `allowDifferentLicense: false`.
- **Copax TimeLess**: Created by [Copax](https://civitai.red/user/Copax) ([Model Page](https://civitai.red/models/118111?modelVersionId=2587092)) — `allowNoCredit: true`, `allowCommercialUse: Image, RentCivit`, `allowDerivatives: false`, `allowDifferentLicense: false`.
- **Zimage Turbo by Stable Yogi**: Created by [Stable_Yogi](https://civitai.red/user/Stable_Yogi) ([Model Page](https://civitai.red/models/2221503?modelVersionId=2668773)) — `allowNoCredit: false`, `allowCommercialUse: Image, RentCivit`, `allowDerivatives: false`, `allowDifferentLicense: false`.
- **Base Architecture:** [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (`Apache-2.0`).

### Quantization Framework
- **HSWQ / ConvRot NVFP4 Pipeline**: [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization) (quantization scripts and tooling licensed under `AGPL-3.0`).

---

**Disclaimer:** These models are provided for optimization and research purposes. Please adhere to the original licenses and creator terms of the base models.

## 🔒 Security

**Backdoor audit.** Each file's audit status - verdict strength, weight coverage, the record behind it,
and the limits of what that measurement can show - is in
[Backdoor Audit Verdicts](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/backdoor/Backdoor_Audit_Verdicts.md). The audit code, the procedure and the raw records are in the same
repository.
