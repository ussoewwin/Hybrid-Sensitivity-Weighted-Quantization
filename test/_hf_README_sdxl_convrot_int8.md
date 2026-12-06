---
license: other
tags:
- text-to-image
- sdxl
- nunchaku
- svdq
- quantized
- int8
- illustrious
- realvisxl
- photorealistic
- comfyui
- controlnet
- anime
- faipl-1.0-sd
- creativeml-openrail-m
library_name: nunchaku
---

# Hybrid-Sensitivity-Weighted-Quantization (HSWQ)

<p align="center">
  <img src="https://raw.githubusercontent.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/main/icon.png" width="128">
</p>

High-fidelity **ConvRot INT8 reverse hybrid** quantization for **SDXL** diffusion models. HSWQ uses per-layer **trajectory-impact** measurement instead of naive uniform cast, converting only the **K lowest-impact layers** to ConvRot INT8 while keeping every other layer at FP16. This is highly useful for users who need to strictly manage their VRAM resources while maintaining maximum image quality.

## 📦 Available Models
Filename convention: `<model>_hswq_1on_re<K>_convrot_int8.safetensors` — reverse hybrid with K lowest-impact layers converted to ConvRot INT8, bias correction ON (`1on`), everything else FP16.

| Filename | Base Model | Version | License |
| :--- | :--- | :--- | :--- |
| `JANKUTrainedChenkinNoobai_v777_hswq_1on_re550_convrot_int8.safetensors` | [JANKU Trained Chenkin & Noobai-Rouwei (Illustrious-XL)](https://civitai.red/models/1277670?modelVersionId=2786084) | v777 | Fair AI Public License 1.0-SD + Civitai Terms |
| `animemix_v80_hswq_1on_re595_convrot_int8.safetensors` | [animemix](https://civitai.red/models/933065?modelVersionId=2290816) | v8.0 | Fair AI Public License 1.0-SD + Civitai Terms |
| `bluePencilXL_v031_hswq_1on_re570_convrot_int8.safetensors` | [blue_pencil-XL](https://civitai.red/models/119012?modelVersionId=157560) | v0.3.1 | CreativeML Open RAIL++-M |
| `epicrealismXL_pureFix_hswq_1on_re570_convrot_int8.safetensors` | [epiCRealism XL](https://civitai.red/models/277058?modelVersionId=2514955) | pureFix | CreativeML Open RAIL++-M + Civitai Terms (Credit Req., No Deriv.) |
| `koronemixIllustrious_v70_hswq_1on_re550_convrot_int8.safetensors` | [koronemix illustrious](https://civitai.red/models/939079?modelVersionId=2151666) | v70 | Fair AI Public License 1.0-SD + Civitai Terms |
| `koronemixVpred_v20_hswq_1on_re550_convrot_int8.safetensors` | [Koronemix Vpred](https://civitai.red/models/1086514?modelVersionId=1916552) | v2.0 | Fair AI Public License 1.0-SD + Civitai Terms |
| `novaAnimeXL_ilV190_hswq_1on_re599_convrot_int8.safetensors` | [Nova Anime XL](https://civitai.red/models/376130?modelVersionId=2940478) | ilV190 | Fair AI Public License 1.0-SD |
| `novaAsianXL_illustriousV70_hswq_1on_re550_convrot_int8.safetensors` | [Nova Asian XL](https://civitai.red/models/641919?modelVersionId=2311249) | v7.0 | Fair AI Public License 1.0-SD |
| `oneObsession_v24_hswq_1on_re572_convrot_int8.safetensors` | [One obsession](https://civitai.red/models/1318945?modelVersionId=3218603) | v24 | Fair AI Public License 1.0-SD + Civitai Terms |
| `prefectIllustriousXL_v8_hswq_1on_re610_convrot_int8.safetensors` | [Prefect illustrious XL](https://civitai.red/models/1224788?modelVersionId=2864868) | v8 | Fair AI Public License 1.0-SD + Civitai Terms (No Deriv.) |
| `realvisxlV30_v30TurboBakedvae_hswq_1on_re650_convrot_int8.safetensors` | [RealVisXL V3.0 (Turbo)](https://civitai.red/models/139562?modelVersionId=361593) | v3.0 Turbo | CreativeML Open RAIL++-M + Civitai Terms |
| `realvisxlV50_v40Bakedvae_hswq_1on_re550_convrot_int8.safetensors` | [RealVisXL V5.0 (Lightning)](https://civitai.red/models/139562?modelVersionId=798204) | v4.0 BakedVAE | CreativeML Open RAIL++-M + Civitai Terms |
| `realvisxlV50_v50Bakedvae_hswq_1on_re550_convrot_int8.safetensors` | [RealVisXL V5.0 (Lightning)](https://civitai.red/models/139562?modelVersionId=789646) | v5.0 BakedVAE | CreativeML Open RAIL++-M + Civitai Terms |
| `unholyDesireMixSinister_v90_hswq_1on_re590_convrot_int8.safetensors` | [Unholy Desire Mix - Sinister](https://civitai.red/models/1307857?modelVersionId=3313575) | v9.0 | Fair AI Public License 1.0-SD |
| `uwazumimixILL_v50_hswq_1on_re720_convrot_int8.safetensors` | [UwazumiMix_ILL](https://civitai.red/models/1590659?modelVersionId=2240703) | v5.0 | Fair AI Public License 1.0-SD + Civitai Terms (No Deriv.) |
| `waiANIPONYXL_v140_hswq_1on_re650_convrot_int8.safetensors` | [WAI-ANI-PONYXL](https://civitai.red/models/404154?modelVersionId=1767402) | v14.0 | CreativeML Open RAIL++-M / Fair AI (Pony) |
| `waiANIPONYXL_v90_hswq_1on_re650_convrot_int8.safetensors` | [WAI-ANI-PONYXL](https://civitai.red/models/404154) | v9.0 | CreativeML Open RAIL++-M / Fair AI (Pony) |
| `waiIllustriousSDXL_v170_hswq_1on_re597_convrot_int8.safetensors` | [WAI-illustrious-SDXL](https://civitai.red/models/827184?modelVersionId=2883731) | v17.0 | Fair AI Public License 1.0-SD |
| `waiREALCN_v150_hswq_1on_re630_convrot_int8.safetensors` | [WAI-REAL_CN](https://civitai.red/models/469902?modelVersionId=2029578) | v15.0 | CreativeML Open RAIL++-M / Fair AI (Pony) |
| `waiREALISM_v10_hswq_1on_re590_convrot_int8.safetensors` | [WAI-REALISM-Illustrious](https://civitai.red/models/2233797?modelVersionId=2514670) | v1.0 | Fair AI Public License 1.0-SD |

## 📜 Credits & License

### 🏆 Special Acknowledgement
We extend our deepest respect and gratitude to the **Nunchaku Team** for their groundbreaking work on SVDQ quantization and for sharing their models with the community. This collection relies heavily on their research and original implementation.
- **Original Repository:** [nunchaku-tech/nunchaku-sdxl](https://huggingface.co/nunchaku-tech/nunchaku-sdxl)

### Base Models & Upstream Terms
These models are derivatives of their respective creators. All credit for aesthetic tuning and model training belongs to the original creators.
- **JANKU Trained Chenkin & Noobai-Rouwei (Illustrious-XL)**: Created by [janxd](https://civitai.red/user/janxd) ([Model Page](https://civitai.red/models/1277670)) — `allowNoCredit: true`, `allowCommercialUse: Image, RentCivit`, `allowDerivatives: false`, `allowDifferentLicense: false`.
- **blue_pencil-XL**: Created by [blue_pen5805](https://civitai.red/user/blue_pen5805) ([Model Page](https://civitai.red/models/119012)) — `allowNoCredit: true`, `allowCommercialUse: Image, RentCivit, Rent, Sell, SellMerge`, `allowDerivatives: true`, `allowDifferentLicense: true`.
- **epiCRealism XL**: Created by [epinikion](https://civitai.red/user/epinikion) ([Model Page](https://civitai.red/models/277058)) — `allowNoCredit: false`, `allowCommercialUse: Image, RentCivit`, `allowDerivatives: false`, `allowDifferentLicense: false`.
- **WAI-illustrious-SDXL / WAI-REAL_CN / WAI-REALISM-Illustrious / WAI-ANI-PONYXL**: Created by [WAI0731](https://civitai.red/user/WAI0731) ([WAI-illustrious](https://civitai.red/models/827184), [WAI-REAL_CN](https://civitai.red/models/469902), [WAI-REALISM-Illustrious](https://civitai.red/models/2233797), [WAI-ANI-PONYXL](https://civitai.red/models/404154)) — `allowNoCredit: true`, `allowCommercialUse: Image, RentCivit` (`Rent` also enabled on WAI-REALISM-Illustrious), `allowDerivatives: true`, `allowDifferentLicense: true`.
- **animemix / koronemix illustrious / Koronemix Vpred**: Created by [koronen](https://civitai.red/user/koronen) ([animemix](https://civitai.red/models/933065), [koronemix illustrious](https://civitai.red/models/939079), [Koronemix Vpred](https://civitai.red/models/1086514)) — `allowNoCredit: false`, `allowCommercialUse: RentCivit`, `allowDerivatives: true`, `allowDifferentLicense: true`.
- **Nova Anime XL / Nova Asian XL**: Created by [Crody](https://civitai.red/user/Crody) ([Nova Anime XL](https://civitai.red/models/376130), [Nova Asian XL](https://civitai.red/models/641919)) — `allowNoCredit: true`, `allowCommercialUse: Image, RentCivit, Rent`, `allowDerivatives: true`, `allowDifferentLicense: true`.
- **Prefect illustrious XL**: Created by [Goofy_Ai](https://civitai.red/user/Goofy_Ai) ([Model Page](https://civitai.red/models/1224788)) — `allowNoCredit: false`, `allowCommercialUse: RentCivit`, `allowDerivatives: false`, `allowDifferentLicense: true`.
- **One obsession**: Created by [maxfeifei8](https://civitai.red/user/maxfeifei8) ([Model Page](https://civitai.red/models/1318945?modelVersionId=3218603)) — `allowNoCredit: false`, `allowCommercialUse: Image, RentCivit`, `allowDerivatives: true`, `allowDifferentLicense: false`.
- **RealVisXL**: Created by [SG_161222](https://civitai.red/user/SG_161222) ([Model Page](https://civitai.red/models/139562)) — `allowNoCredit: false`, `allowCommercialUse: Image, RentCivit, Rent`, `allowDerivatives: true`, `allowDifferentLicense: true`.
- **Unholy Desire Mix - Sinister**: Created by [UnholyDesiresStudio](https://civitai.red/user/UnholyDesiresStudio) ([Model Page](https://civitai.red/models/1307857)) — `allowNoCredit: true`, `allowCommercialUse: Image, RentCivit, Rent, Sell, SellMerge`, `allowDerivatives: true`, `allowDifferentLicense: true`.
- **UwazumiMix_ILL**: Created by [UWAZUMI](https://civitai.red/user/UWAZUMI) ([Model Page](https://civitai.red/models/1590659)) — `allowNoCredit: false`, `allowCommercialUse: RentCivit`, `allowDerivatives: false`, `allowDifferentLicense: false`.
- **Base Architectures:** [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (`CreativeML Open RAIL++-M`) and [OnomaAIResearch/Illustrious-xl-early-release-v0](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0) (`Fair AI Public License 1.0-SD`).

### Quantization Framework
- **HSWQ / ConvRot INT8 Pipeline**: [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization) (quantization scripts and tooling licensed under `AGPL-3.0`).

---

**Disclaimer:** These models are provided for optimization and research purposes. Please adhere to the original licenses and creator terms of the base models.

## 📚 Detailed documentation

- [md/How to quantize SDXL.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/How%20to%20quantize%20SDXL.md)
- [md/Diag_Reverse_SDXL_v1.1_Technical_Guide.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/Diag_Reverse_SDXL_v1.1_Technical_Guide.md)
- [benchmark result/benchmark_sdxl_int8.md](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/benchmark%20result/benchmark_sdxl_int8.md)

## 🔒 Security

**Backdoor audit.** Each file's audit status - verdict strength, weight coverage, the record behind it,
and the limits of what that measurement can show - is in
[Backdoor Audit Verdicts](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization/blob/main/md/backdoor/Backdoor_Audit_Verdicts.md). The audit code, the procedure and the raw records are in the same
repository.
