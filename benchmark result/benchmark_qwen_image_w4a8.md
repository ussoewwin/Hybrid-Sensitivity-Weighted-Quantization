# Qwen Image Edit ConvRot W4A8 Benchmark Test Results

Deterministic per-step latent trajectory divergence benchmark comparing **FP16 reference** vs **HSWQ Reverse Hybrid ConvRot W4A8** vs **Native ConvRot W4A8** on the Qwen Image Edit architecture.

**Source:** `benchmark result/qwen-image-w4a8.txt`
**Evaluation Script:** `benchmark/qwen_image_edit_w4a8_traj_compare.py` (25-seed deterministic trajectory analysis)

**Column labels from the score log:**

| Label | Meaning |
|-------|---------|
| `1on` | Bias correction **ON** (`--bias_correction`, Card 1) |
| `1off` | Bias correction **OFF** |
| `Qwn-Image-Edit-abliterated 1off r600` | Reverse hybrid pack with bias correction **OFF**. `r600` is the run tag recorded in the score log; neither the log nor this repository defines it, and no K value is recorded for this run, so none is asserted here. |
| `native convrot w4a8` | Native all-W4A8 pack: every eligible layer packed `asym_w4a8_int8`, no protection |

---

## 1. Summary Comparison (HSWQ Reverse Hybrid W4A8 vs Native ConvRot W4A8)

### Cross-Model Overview

| Model | Setup | Bias | HSWQ Mean Cosine (↑) | Native Mean Cosine (↑) | Δ Cosine | HSWQ Mean MSE (↓) | Native Mean MSE (↓) | HSWQ Bifurcated (↓) | Native Bifurcated (↓) | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwn-Image-Edit-abliterated** | r600 | 1off | **0.98122** | 0.90523 | **+0.07599** | **0.0397** | 0.1904 | **0/25 (0%)** | 3/25 (12%) | **HSWQ** |

**Winner** = better on both mean cosine and mean MSE.

---

## 2. Detailed Results per Model

### 2.1. Qwn-Image-Edit-abliterated (1off r600)

#### Metric Overview
| Metric / Property | HSWQ Reverse Hybrid W4A8 | Native ConvRot W4A8 | Advantage |
| :--- | :--- | :--- | :--- |
| **Bias correction** | 1off | — | — |
| **Mean Final Cosine** (↑ better) | **0.98122** | 0.90523 | **+0.07599** |
| **Min Final Cosine** (↑ better) | **0.92915** | 0.73123 | **+0.19792** |
| **Max Final Cosine** (↑ better) | **0.99841** | 0.97081 | **+0.02760** |
| **Mean Final Latent MSE** (↓ better) | **0.0397** | 0.1904 | **-0.1507 (79% error reduction)** |
| **Bifurcated Seeds Rate** (↓ better) | **0/25 (0%)** | 3/25 (12%) | **HSWQ eliminates bifurcations** |
| **Trajectory Verdict** | 17/25 same-image, 8/25 drifted | 0/25 same-image, 22/25 drifted, 3/25 bifurcated | **HSWQ preserves trajectory structure** |

#### Side-by-Side per Seed (Qwn-Image-Edit-abliterated)
| Seed | HSWQ Cosine | Native Cosine | Δ Cosine (↑ better) | HSWQ MSE | Native MSE | Δ MSE (↓ better) | HSWQ Verdict | Native Verdict | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | **0.99351** | 0.93698 | +0.05653 | **0.0123** | 0.1136 | -0.1013 | same-image | drifted (different image) | **HSWQ** |
| **137** | **0.99607** | 0.95767 | +0.03840 | **0.0080** | 0.0893 | -0.0813 | same-image | drifted (different image) | **HSWQ** |
| **849** | **0.92915** | 0.83530 | +0.09385 | **0.1452** | 0.3267 | -0.1815 | drifted (different image) | drifted (different image) | **HSWQ** |
| **2024** | **0.98987** | 0.91406 | +0.07581 | **0.0253** | 0.2070 | -0.1817 | same-image | drifted (different image) | **HSWQ** |
| **7391** | **0.98579** | 0.86521 | +0.12058 | **0.0269** | 0.2485 | -0.2216 | same-image | drifted (different image) | **HSWQ** |
| **18429** | **0.98800** | 0.96226 | +0.02574 | **0.0455** | 0.1195 | -0.0740 | same-image | drifted (different image) | **HSWQ** |
| **53082** | **0.99415** | 0.85247 | +0.14168 | **0.0137** | 0.3404 | -0.3267 | same-image | drifted (different image) | **HSWQ** |
| **149206** | **0.99188** | 0.96776 | +0.02412 | **0.0228** | 0.0844 | -0.0617 | same-image | drifted (different image) | **HSWQ** |
| **382715** | **0.99086** | 0.96895 | +0.02191 | **0.0167** | 0.0562 | -0.0395 | same-image | drifted (different image) | **HSWQ** |
| **826401** | **0.99687** | 0.97066 | +0.02621 | **0.0066** | 0.0596 | -0.0531 | same-image | drifted (different image) | **HSWQ** |
| **1938502** | **0.99680** | 0.97081 | +0.02599 | **0.0092** | 0.0780 | -0.0688 | same-image | drifted (different image) | **HSWQ** |
| **4710928** | **0.94084** | 0.91477 | +0.02607 | **0.1428** | 0.1972 | -0.0544 | drifted (different image) | drifted (different image) | **HSWQ** |
| **8391642** | **0.99841** | 0.92321 | +0.07520 | **0.0055** | 0.2366 | -0.2311 | same-image | drifted (different image) | **HSWQ** |
| **15820493** | **0.97546** | 0.93798 | +0.03748 | **0.0437** | 0.1085 | -0.0648 | drifted (different image) | drifted (different image) | **HSWQ** |
| **36192847** | **0.96906** | 0.90466 | +0.06440 | **0.0517** | 0.1553 | -0.1036 | drifted (different image) | drifted (different image) | **HSWQ** |
| **71058294** | **0.98088** | 0.77083 | +0.21005 | **0.0366** | 0.4006 | -0.3640 | same-image | bifurcated @step 24 | **HSWQ** |
| **128491703** | **0.95445** | 0.84972 | +0.10473 | **0.0886** | 0.2869 | -0.1983 | drifted (different image) | drifted (different image) | **HSWQ** |
| **285039184** | **0.99743** | 0.86609 | +0.13134 | **0.0041** | 0.1985 | -0.1944 | same-image | bifurcated @step 24 | **HSWQ** |
| **491730285** | **0.95278** | 0.90711 | +0.04567 | **0.1097** | 0.2154 | -0.1057 | drifted (different image) | drifted (different image) | **HSWQ** |
| **762019483** | **0.99732** | 0.92166 | +0.07566 | **0.0061** | 0.1676 | -0.1615 | same-image | drifted (different image) | **HSWQ** |
| **938174026** | **0.96745** | 0.92698 | +0.04047 | **0.0595** | 0.1325 | -0.0730 | drifted (different image) | drifted (different image) | **HSWQ** |
| **1409285713** | **0.99372** | 0.90921 | +0.08451 | **0.0113** | 0.1557 | -0.1444 | same-image | drifted (different image) | **HSWQ** |
| **2683910547** | **0.99307** | 0.92531 | +0.06776 | **0.0198** | 0.1874 | -0.1676 | same-image | drifted (different image) | **HSWQ** |
| **3851729406** | **0.96379** | 0.73123 | +0.23256 | **0.0615** | 0.4402 | -0.3787 | drifted (different image) | bifurcated @step 24 | **HSWQ** |
| **4195820371** | **0.99289** | 0.93992 | +0.05297 | **0.0203** | 0.1546 | -0.1343 | same-image | drifted (different image) | **HSWQ** |
| **Mean** | **0.98122** | **0.90523** | **+0.07599** | **0.0397** | **0.1904** | **-0.1507** | **0/25 Bifurcated** | **3/25 Bifurcated** | **HSWQ (25/25)** |

---

## 3. Key Findings and Trajectory Analysis

1. **Bifurcations:** across the 25 seed evaluations per arm, Native ConvRot W4A8 produces 3 bifurcated seeds (`71058294`, `285039184`, `3851729406`, each `bifurcated @step 24`) while HSWQ Reverse Hybrid W4A8 produces 0/25. HSWQ raises the same-image count to 17/25 against 0/25 for Native.
2. **Cosine gain:** the mean final cosine is 0.98122 for HSWQ vs 0.90523 for Native (+0.07599 gain). HSWQ is ahead on mean cosine and on mean MSE in 25/25 seeds.
3. **Latent MSE reduction:** mean final latent MSE is 0.0397 (HSWQ) vs 0.1904 (Native), about 79% lower error; the hybrid is lower on every one of the 25 seeds.
4. **Worst-case robustness:** the minimum per-seed cosine is 0.92915 (HSWQ) vs 0.73123 (Native), both observed on seed `3851729406`, where Native bifurcates and HSWQ stays coherent at 0.96379.
5. **Bias correction:** this pack is benchmarked with bias correction **OFF** (`1off`) — the `--bias_correction` Card 1 path was not applied to the hybrid, and the native pack carries no bias correction by construction. The numbers in this report are therefore the uncorrected-transfer result for both arms; they say nothing about the ON configuration.
6. **Protocol:** the score log records the seed list and the per-seed results only. Wall time per seed, step count, resolution, cfg, sampler, scheduler and attention mode are **not** written in it, because the comparator's `PROTOCOL` block was added after this run. The verdict index reaches `@step 24`, which is the last comparison index of a 25-step trajectory, and the comparator's default `--steps` is 25; the run's own step count is nevertheless not recorded here.

---

## 4. Metric Definitions

- **Final Cosine (final-cos):** cosine similarity between the final denoised latent of the FP16 reference and the quantized model. Closer to 1.0 means identical composition, lighting and semantic fidelity.
- **Final MSE (final-mse):** mean squared error of the final latent tensor against the FP16 reference.
- **Max Step Drop (max-drop):** maximum single-step cosine drop between consecutive sampling steps, quantifying sudden trajectory instability.
- **Bifurcated:** max-step-drop > 0.05 on any single step; a sudden trajectory jump into a different picture attractor basin, not gradual degradation.
- **Verdict:**
  - `same-image`: per-seed final cosine ≥ 0.98, producing virtually indistinguishable generation.
  - `drifted (different image)`: gradual, continuous deviation across steps while maintaining coherent compositional structure.
  - `bifurcated @step N`: discontinuous trajectory jump at step N.
- **Bias correction:** `1on` = bias correction ON (Card 1), `1off` = bias correction OFF. Taken verbatim from each run tag in `qwen-image-w4a8.txt`.
- **Setup tags:** `r600` = the run tag, taken verbatim from `qwen-image-w4a8.txt`. The tag is not defined in the log or elsewhere in this repository: the SDXL report defines `reNNN` as an impact-analysis re-estimation round, while the Flux1 report reads `r170` as K = 170, so the letter alone does not determine a K. No K value is recorded for this run.
- **Protocol:** 25 fixed random seeds from the standard seed set. The step count, resolution, cfg, sampler and scheduler of this run are not written in the score log; the script defaults are 25 steps, 1024×1024, cfg 1.0, euler / simple. See [How to quantize Qwen Image Edit](../md/How%20to%20quantize%20Qwen%20Image%20Edit.md).
