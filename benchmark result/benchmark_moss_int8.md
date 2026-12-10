# MOSS-Image ConvRot INT8 Benchmark Test Results

Deterministic per-step latent trajectory divergence benchmark comparing **FP16 reference** vs **HSWQ ConvRot INT8** vs **Native ConvRot INT8** on the MOSS-Image architecture family.

**Source:** `benchmark result/score_moss_int8.txt`  
**Evaluation Script:** `benchmark/moss_int8_traj_compare.py` (25-seed deterministic trajectory analysis)

**Column labels from the score log:**

| Label | Meaning |
|-------|---------|
| `1on` | Bias correction **ON** (`--bias_correction`) |
| `1off` | Bias correction **OFF** |
| `s+N` | `--keep_sensitive N`: the top N highest-error DiT weights are reverted to their original dtype by the DualMonitor × HistMSE composite ranking (picks from the pool of INT8-quantized layers) |

---

## 1. Summary Comparison (HSWQ ConvRot INT8 vs Native ConvRot INT8)

### Cross-Model Overview

| Model | Setup | Bias | HSWQ Mean Cosine (↑) | Native Mean Cosine (↑) | Δ Cosine | HSWQ Mean MSE (↓) | Native Mean MSE (↓) | HSWQ Bifurcated (↓) | Native Bifurcated (↓) | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Moody-Moss-Mix-V7.1** | s+32 | 1off | **0.99040** | 0.98573 | **+.00467** | **0.0192** | 0.0286 | **0/25 (0%)** | **0/25 (0%)** | **HSWQ** |
| **Dirty-MossV2** | s+30 | 1off | **0.95047** | 0.92978 | **+.02069** | **0.0996** | 0.1410 | **1/25 (4%)** | 2/25 (8%) | **HSWQ** |

**Winner** = better on both mean cosine and mean MSE.

---

## 2. Detailed Results per Model

### 2.1. Moody-Moss-Mix-V7.1 (1off s+32)

#### Metric Overview
| Metric / Property | HSWQ ConvRot INT8 | Native ConvRot INT8 (Full Model) | Advantage |
| :--- | :--- | :--- | :--- |
| **Bias correction** | 1off | — | — |
| **Mean Final Cosine** (↑ better) | **0.99040** | 0.98573 | **+.00467** |
| **Min Final Cosine** (↑ better) | **0.95654** | 0.92045 | **+.03609** |
| **Max Final Cosine** (↑ better) | **0.99964** | 0.99923 | **+.00041** |
| **Mean Final Latent MSE** (↓ better) | **0.0192** | 0.0286 | **−0.0093 (32.7% error reduction)** |
| **Bifurcated Seeds Rate** (↓ better) | **0/25 (0%)** | **0/25 (0%)** | **No bifurcations in either arm** |
| **Trajectory Verdict** | 21/25 same-image, 4/25 drifted | 21/25 same-image, 4/25 drifted | **Tie on verdicts; HSWQ wins 16/25 per-seed comparisons** |

#### Side-by-Side per Seed (Moody-Moss-Mix-V7.1)
| Seed | HSWQ Cosine | Native Cosine | Δ Cosine (↑ better) | HSWQ MSE | Native MSE | Δ MSE (↓ better) | HSWQ Verdict | Native Verdict | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | **0.99514** | 0.99176 | +.00338 | **0.0098** | 0.0165 | +0.0068 | same-image | same-image | **HSWQ** |
| **1337** | **0.96940** | 0.92045 | +.04895 | **0.0611** | 0.1589 | +0.0978 | drifted (different image) | drifted (different image) | **HSWQ** |
| **2024** | 0.97459 | **0.99650** | −.02191 | 0.0510 | **0.0070** | −0.0439 | drifted (different image) | same-image | **Native** |
| **8888** | 0.99888 | **0.99894** | −.00006 | 0.0023 | **0.0021** | −0.0001 | same-image | same-image | **Native** |
| **12345** | **0.98958** | 0.98703 | +.00255 | **0.0209** | 0.0260 | +0.0051 | same-image | same-image | **HSWQ** |
| **45678** | 0.99428 | **0.99561** | −.00133 | 0.0115 | **0.0088** | −0.0027 | same-image | same-image | **Native** |
| **98765** | 0.99918 | **0.99923** | −.00005 | 0.0017 | **0.0016** | −0.0001 | same-image | same-image | **Native** |
| **102030** | 0.99517 | **0.99594** | −.00077 | 0.0097 | **0.0081** | −0.0015 | same-image | same-image | **Native** |
| **246810** | **0.99964** | 0.99917 | +.00047 | **0.0007** | 0.0017 | +0.0009 | same-image | same-image | **HSWQ** |
| **314159** | **0.99028** | 0.98422 | +.00606 | **0.0195** | 0.0316 | +0.0122 | same-image | same-image | **HSWQ** |
| **555555** | **0.99841** | 0.99840 | +.00001 | **0.0032** | 0.0032 | +0.0000 | same-image | same-image | **HSWQ** |
| **777777** | 0.99183 | **0.99709** | −.00526 | 0.0164 | **0.0058** | −0.0105 | same-image | same-image | **Native** |
| **849201** | **0.99328** | 0.94127 | +.05201 | **0.0135** | 0.1174 | +0.1039 | same-image | drifted (different image) | **HSWQ** |
| **1048576** | **0.99920** | 0.99871 | +.00049 | **0.0016** | 0.0026 | +0.0010 | same-image | same-image | **HSWQ** |
| **2847193** | **0.99375** | 0.98135 | +.01240 | **0.0125** | 0.0373 | +0.0248 | same-image | same-image | **HSWQ** |
| **5928104** | **0.99936** | 0.99837 | +.00099 | **0.0013** | 0.0033 | +0.0020 | same-image | same-image | **HSWQ** |
| **7182818** | **0.99591** | 0.98543 | +.01048 | **0.0082** | 0.0292 | +0.0210 | same-image | same-image | **HSWQ** |
| **9999999** | **0.95661** | 0.95453 | +.00208 | **0.0867** | 0.0906 | +0.0038 | drifted (different image) | drifted (different image) | **HSWQ** |
| **14285714** | **0.99474** | 0.99446 | +.00028 | **0.0106** | 0.0111 | +0.0005 | same-image | same-image | **HSWQ** |
| **27182818** | **0.99958** | 0.99263 | +.00695 | **0.0009** | 0.0147 | +0.0139 | same-image | same-image | **HSWQ** |
| **48151623** | 0.99152 | **0.99485** | −.00333 | 0.0170 | **0.0103** | −0.0067 | same-image | same-image | **Native** |
| **67391024** | 0.99221 | **0.99849** | −.00628 | 0.0156 | **0.0030** | −0.0126 | same-image | same-image | **Native** |
| **83910294** | **0.99845** | 0.99693 | +.00152 | **0.0031** | 0.0062 | +0.0030 | same-image | same-image | **HSWQ** |
| **105829104** | **0.95654** | 0.94559 | +.01095 | **0.0868** | 0.1096 | +0.0228 | drifted (different image) | drifted (different image) | **HSWQ** |
| **204858291** | 0.99250 | **0.99634** | −.00384 | 0.0150 | **0.0073** | −0.0077 | same-image | same-image | **Native** |
| **Mean** | **0.99040** | 0.98573 | **+.00467** | **0.0192** | 0.0286 | **+0.0093** | **0/25 Bifurcated** | **0/25 Bifurcated** | **HSWQ (16/25)** |

### 2.2. Dirty-MossV2 (1off s+30)

#### Metric Overview
| Metric / Property | HSWQ ConvRot INT8 | Native ConvRot INT8 (Full Model) | Advantage |
| :--- | :--- | :--- | :--- |
| **Bias correction** | 1off | — | — |
| **Mean Final Cosine** (↑ better) | **0.95047** | 0.92978 | **+.02069** |
| **Min Final Cosine** (↑ better) | 0.70612 | **0.72743** | **−.02131** |
| **Max Final Cosine** (↑ better) | 0.99831 | **0.99898** | **−.00067** |
| **Mean Final Latent MSE** (↓ better) | **0.0996** | 0.1410 | **−0.0415 (29.4% error reduction)** |
| **Bifurcated Seeds Rate** (↓ better) | **1/25 (4%)** | 2/25 (8%) | **HSWQ 1/25 vs Native 2/25** |
| **Trajectory Verdict** | 10/25 same-image, 14/25 drifted, 1/25 bifurcated | 7/25 same-image, 16/25 drifted, 2/25 bifurcated | **HSWQ wins 15/25 per-seed comparisons** |

#### Side-by-Side per Seed (Dirty-MossV2)
| Seed | HSWQ Cosine | Native Cosine | Δ Cosine (↑ better) | HSWQ MSE | Native MSE | Δ MSE (↓ better) | HSWQ Verdict | Native Verdict | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | 0.70612 | **0.72743** | −.02131 | 0.5996 | **0.5564** | −0.0432 | bifurcated @step 23 | bifurcated @step 23 | **Native** |
| **1337** | **0.90774** | 0.89711 | +.01063 | **0.1835** | 0.2044 | +0.0209 | drifted (different image) | drifted (different image) | **HSWQ** |
| **2024** | **0.98414** | 0.97995 | +.00419 | **0.0317** | 0.0400 | +0.0084 | same-image | drifted (different image) | **HSWQ** |
| **8888** | **0.88755** | 0.73215 | +.15540 | **0.2243** | 0.5391 | +0.3148 | drifted (different image) | bifurcated @step 23 | **HSWQ** |
| **12345** | 0.96716 | **0.98260** | −.01544 | 0.0654 | **0.0348** | −0.0306 | drifted (different image) | same-image | **Native** |
| **45678** | **0.99209** | 0.90458 | +.08751 | **0.0158** | 0.1922 | +0.1764 | same-image | drifted (different image) | **HSWQ** |
| **98765** | 0.93560 | **0.93775** | −.00215 | 0.1291 | **0.1247** | −0.0044 | drifted (different image) | drifted (different image) | **Native** |
| **102030** | **0.97727** | 0.85347 | +.12380 | **0.0454** | 0.2916 | +0.2462 | drifted (different image) | drifted (different image) | **HSWQ** |
| **246810** | 0.98846 | **0.99177** | −.00331 | 0.0231 | **0.0164** | −0.0066 | same-image | same-image | **Native** |
| **314159** | **0.96977** | 0.95356 | +.01621 | **0.0605** | 0.0931 | +0.0325 | drifted (different image) | drifted (different image) | **HSWQ** |
| **555555** | **0.90009** | 0.88534 | +.01475 | **0.2015** | 0.2318 | +0.0303 | drifted (different image) | drifted (different image) | **HSWQ** |
| **777777** | 0.93097 | **0.93170** | −.00073 | 0.1372 | **0.1359** | −0.0013 | drifted (different image) | drifted (different image) | **Native** |
| **849201** | 0.99831 | **0.99898** | −.00067 | 0.0034 | **0.0021** | −0.0013 | same-image | same-image | **Native** |
| **1048576** | 0.97394 | **0.97530** | −.00136 | 0.0522 | **0.0495** | −0.0027 | drifted (different image) | drifted (different image) | **Native** |
| **2847193** | **0.98128** | 0.94809 | +.03319 | **0.0373** | 0.1041 | +0.0668 | same-image | drifted (different image) | **HSWQ** |
| **5928104** | **0.99251** | 0.98459 | +.00792 | **0.0150** | 0.0308 | +0.0158 | same-image | same-image | **HSWQ** |
| **7182818** | 0.90367 | **0.91216** | −.00849 | 0.1949 | **0.1761** | −0.0188 | drifted (different image) | drifted (different image) | **Native** |
| **9999999** | **0.99693** | 0.99673 | +.00020 | **0.0061** | 0.0066 | +0.0004 | same-image | same-image | **HSWQ** |
| **14285714** | 0.95223 | **0.98612** | −.03389 | 0.0954 | **0.0278** | −0.0677 | drifted (different image) | same-image | **Native** |
| **27182818** | **0.95249** | 0.84916 | +.10333 | **0.0947** | 0.2997 | +0.2050 | drifted (different image) | drifted (different image) | **HSWQ** |
| **48151623** | **0.94557** | 0.92976 | +.01581 | **0.1089** | 0.1411 | +0.0322 | drifted (different image) | drifted (different image) | **HSWQ** |
| **67391024** | **0.98327** | 0.97485 | +.00842 | **0.0335** | 0.0503 | +0.0168 | same-image | drifted (different image) | **HSWQ** |
| **83910294** | 0.99366 | **0.99793** | −.00427 | 0.0127 | **0.0041** | −0.0085 | same-image | same-image | **Native** |
| **105829104** | **0.95792** | 0.95064 | +.00728 | **0.0843** | 0.0988 | +0.0145 | drifted (different image) | drifted (different image) | **HSWQ** |
| **204858291** | **0.98297** | 0.96268 | +.02029 | **0.0340** | 0.0747 | +0.0407 | same-image | drifted (different image) | **HSWQ** |
| **Mean** | **0.95047** | 0.92978 | **+.02069** | **0.0996** | 0.1410 | **+0.0415** | **1/25 Bifurcated** | 2/25 Bifurcated | **HSWQ (15/25)** |

---

## 3. Key Findings and Trajectory Analysis

1. **Bifurcations (Moody-Moss-Mix-V7.1):**
   Across the 50 seed evaluations (25 per arm), neither arm produces a bifurcated seed — HSWQ ConvRot INT8 0/25 and Native ConvRot INT8 0/25. The same-image seed count is 21/25 in both arms.
2. **Consistent cosine gain (Moody-Moss-Mix-V7.1):**
   The mean final cosine is 0.99040 for HSWQ vs 0.98573 for Native (+.00467); HSWQ is ahead on both cosine and MSE in 16 of 25 seeds, Native wins 9, and no seed is mixed.
3. **Latent MSE reduction (Moody-Moss-Mix-V7.1):**
   Mean final latent MSE is 0.0192 (HSWQ) vs 0.0286 (Native), about 33% lower error on average.
4. **Worst-case robustness (Moody-Moss-Mix-V7.1):**
   The worst seed is 0.95654 (HSWQ, seed 105829104) vs 0.92045 (Native, seed 1337). The drifted-seed set moves from {1337, 849201, 9999999, 105829104} (Native) to {1337, 2024, 9999999, 105829104} (HSWQ): seed 849201 returns to the same-image side (0.94127 → 0.99328) while seed 2024 drifts (0.99650 → 0.97459).
5. **Setup (Moody-Moss-Mix-V7.1):**
   The checkpoint was benchmarked with bias correction **OFF** (`1off`) and `--keep_sensitive 32` (`s+32`); the run tags match the pack `Moody-Moss-Mix-V7.1_hswq_r128_1off_s32_convrot_int8.safetensors` (5,657,523,266 B) in the ComfyUI models folder.
6. **Speed (Moody-Moss-Mix-V7.1):**
   Average wall time per seed from the score log: FP16 15.90 s vs 8.44 s for the HSWQ pack (+46.9%) and 7.03 s for the native pack (+55.7%); the native baseline stays the faster arm.
7. **Gate (Moody-Moss-Mix-V7.1):**
   Both arms record `GATE: mean >= 0.95 AND 0/25 bifurcated -> PASS` in the score log.

8. **Bifurcations (Dirty-MossV2):**
    HSWQ ConvRot INT8 records 1/25 bifurcated (seed 42, max-step-drop 0.0610 at step 23) and Native ConvRot INT8 2/25 (seed 42 at 0.0569 and seed 8888 at 0.0563, both at step 23). The same-image seed count is 10/25 (HSWQ) against 7/25 (Native).
9. **Consistent cosine gain (Dirty-MossV2):**
    The mean final cosine is 0.95047 for HSWQ vs 0.92978 for Native (+.02069); HSWQ is ahead on both cosine and MSE in 15 of 25 seeds, Native wins 10, and no seed is mixed.
10. **Latent MSE reduction (Dirty-MossV2):**
    Mean final latent MSE is 0.0996 (HSWQ) vs 0.1410 (Native), 29.4% lower error on average.
11. **Worst-case robustness (Dirty-MossV2):**
    The worst seed is 42 in both arms — 0.70612 (HSWQ) against 0.72743 (Native) — so the minimum (0.72743 vs 0.70612) and the maximum (0.99898 vs 0.99831) are the two metrics where Native is ahead.
12. **Setup (Dirty-MossV2):**
    The checkpoint was benchmarked with bias correction **OFF** (`1off`) and `--keep_sensitive 30` (`s+30`), taken verbatim from the HSWQ run tag in `score_moss_int8.txt`. The log records no pack file name or size for this checkpoint.
13. **Speed (Dirty-MossV2):**
    Average wall time per seed from the score log: FP16 30.67 s vs 15.76 s for the HSWQ pack (+48.6%) and 13.10 s for the native pack (+57.3%); the native baseline stays the faster arm.
14. **Gate (Dirty-MossV2):**
    Both arms record `GATE: mean >= 0.95 AND 0/25 bifurcated -> FAIL` in the score log. HSWQ clears the mean threshold (0.95047) but has 1/25 bifurcated; Native is below the mean threshold (0.92978) and has 2/25 bifurcated.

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
- **Bias correction:** `1on` = bias correction ON (`--bias_correction`), `1off` = bias correction OFF. Taken verbatim from the HSWQ run tag in `score_moss_int8.txt`.
- **Setup tags:** `s+N` = `--keep_sensitive N` (the top N highest-error DiT weights are reverted to their original dtype by the DualMonitor × HistMSE composite ranking; picks from the pool of INT8-quantized layers). Taken verbatim from the HSWQ run tag in `score_moss_int8.txt`.
- **Protocol:** 25 seeds as recorded in `score_moss_int8.txt` — 42, 1337, 2024, 8888, 12345, 45678, 98765, 102030, 246810, 314159, 555555, 777777, 849201, 1048576, 2847193, 5928104, 7182818, 9999999, 14285714, 27182818, 48151623, 67391024, 83910294, 105829104, 204858291. The score log does not record the step count or sampler settings; the script defaults are 25 steps, 1024×1024, cfg 1.0, euler / simple. See [How to quantize MOSS-Image.md](../md/How%20to%20quantize%20MOSS-Image.md).
