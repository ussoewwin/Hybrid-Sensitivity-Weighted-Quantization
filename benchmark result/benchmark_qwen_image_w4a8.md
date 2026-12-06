# Qwen Image Edit ConvRot W4A8 Benchmark Test Results

Deterministic per-step latent trajectory divergence benchmark comparing **FP16 reference** vs **HSWQ Reverse Hybrid ConvRot W4A8** vs **Native ConvRot W4A8** on the Qwen Image Edit architecture.

**Source:** `benchmark result/qwen-image-w4a8.txt`
**Evaluation Script:** `benchmark/qwen_image_edit_w4a8_traj_compare.py` (25-seed deterministic trajectory analysis)

**Column labels from the score log:**

| Label | Meaning |
|-------|---------|
| `Qwn-Image-Edit-abliterated 1off r600` | Reverse hybrid pack: the K = 600 lowest-impact layers moved to ConvRot W4A8, the remaining converted layers stay ConvRot INT8 |
| `native convrot w4a8` | Native all-W4A8 pack: every eligible layer packed `asym_w4a8_int8`, no protection |

---

## 1. Summary Comparison (HSWQ Reverse Hybrid W4A8 vs Native ConvRot W4A8)

### Cross-Model Overview

| Model | Setup | HSWQ Mean Cosine (↑) | Native Mean Cosine (↑) | Δ Cosine | HSWQ Mean MSE (↓) | Native Mean MSE (↓) | HSWQ Bifurcated (↓) | Native Bifurcated (↓) | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwn-Image-Edit-abliterated** | r600 | **0.98122** | 0.90523 | **+0.07599** | **0.0397** | 0.1904 | **0/25 (0%)** | 3/25 (12%) | **HSWQ** |

**Winner** = better on both mean cosine and mean MSE.

---

## 2. Detailed Results per Model

### 2.1. Qwn-Image-Edit-abliterated (r600)

#### Metric Overview
| Metric / Property | HSWQ Reverse Hybrid W4A8 | Native ConvRot W4A8 | Advantage |
| :--- | :--- | :--- | :--- |
| **Mean Final Cosine** (↑ better) | **0.98122** | 0.90523 | **+0.07599** |
| **Min Final Cosine** (↑ better) | **0.92915** | 0.73123 | **+0.19792** |
| **Max Final Cosine** (↑ better) | **0.99841** | 0.97081 | **+0.02760** |
| **Mean Final Latent MSE** (↓ better) | **0.0397** | 0.1904 | **-0.1507 (79.1% error reduction)** |
| **Bifurcated Seeds Rate** (↓ better) | **0/25 (0%)** | 3/25 (12%) | **HSWQ eliminates bifurcations** |
| **Trajectory Verdict** | 17/25 same-image, 8 drifted, 0 bifurcated | 0/25 same-image, 22 drifted, 3 bifurcated | **HSWQ preserves trajectory structure** |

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

## 3. What the Numbers Support, and What They Do Not

1. **Bifurcation elimination.** 0/25 for the hybrid against 3/25 for the native pack on the same seed set: `71058294` (0.77083), `285039184` (0.86609) and `3851729406` (0.73123), each reported as `bifurcated @step 24`. The hybrid stays coherent on all three (0.98088, 0.99743, 0.96379) and on `762019483`, which is the seed that bifurcates in the FLUX.1 native pack.
2. **Mean cosine separation.** +0.07599 mean final cosine, with the minimum also higher (0.92915 against 0.73123) and the maximum higher (0.99841 against 0.97081). The hybrid wins the per-seed comparison on **25/25** seeds, so the ordering is not carried by a few easy seeds.
3. **Latent MSE.** Mean final latent MSE 0.0397 against 0.1904, a **79.1 %** reduction, and the hybrid is lower on **25/25** seeds; the largest single-seed reduction is `3851729406` (-0.3787) and the smallest is `382715` (-0.0395).
4. **Same-image count.** 17/25 for the hybrid against 0/25 for the native pack. The remaining hybrid seeds are `drifted`, none bifurcated: at these settings a 4-bit DiT drifts, and the pipeline's claim is that it drifts **without** crossing a discontinuity.
5. **The gate margin.** 0.98122 clears the 0.95 mean threshold by 0.03122 with zero bifurcated seeds, i.e. both conditions of the acceptance rule hold, and the margin is described by the two numbers together, never by the mean alone.
6. **What this run does not record.** The score log carries the seed list, the per-seed cosines and MSEs, the verdicts and nothing else: wall time per seed, step count, resolution, cfg, sampler, scheduler and attention mode are **not** written in it (the comparator's `PROTOCOL` block was not printed when this run happened). The verdict index reaches `@step 24`, which is the last comparison index of a 25-step trajectory, and the default `--steps` of the comparator is 25; the run's own step count is nevertheless **not recorded** and this report does not attribute one to it.
7. **What the numbers are not.** They are **not** an image-quality claim. A trajectory cosine measures whether two runs produced the same latent; two noise fields would also correlate highly. Picture judgement is made by decoding and looking, never from this table.
