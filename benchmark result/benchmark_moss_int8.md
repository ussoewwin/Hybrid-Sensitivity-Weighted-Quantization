# MOSS-Image ConvRot INT8 Benchmark Test Results

Deterministic per-step latent trajectory divergence benchmark comparing **FP16 reference** vs **HSWQ ConvRot INT8** vs **Native ConvRot INT8** on the MOSS-Image architecture family.

**Source:** `benchmark result/score_moss_int8.txt`  
**Evaluation Script:** `benchmark/moss_int8_traj_compare.py` (25-seed deterministic trajectory analysis)

**Column labels from the score log:**

| Label | Meaning |
|-------|---------|
| `1on` | Bias correction **ON** (`--bias_correction`) |
| `1off` | Bias correction **OFF** |
| `s+N` | HSWQ v1.0 `--keep_sensitive N`: the top N highest-error DiT weights are reverted to their original dtype by the DualMonitor × HistMSE composite ranking (picks from the pool of INT8-quantized layers) |
| `rN` | HSWQ trajectory-impact reverse (K = N): the top N highest trajectory-impact layers are reverted from ConvRot INT8 to their original bf16/fp16 dtype by `moss/gen_reverse_int8.py` (equivalently `--impact <json>` + `--keep_sensitive N` on the converter). The ranking source depends on the arm: `moss/diag_impact.py` (weight-only, `moss/hswq_convrot_int8_moss_v1.1.py`) for the v1.1 arms, `moss/diag_impact_v2.py` (W8A8, `moss/hswq_convrot_int8_moss_v1.2.py`) for the v1.2 arms (`r80` on OneObsession_BASE_v2, `r30` on Dirty-MossV3) |

This report mixes HSWQ v1.0 arms (`s+N`, DualMonitor × HistMSE composite protection) with trajectory-impact reverse arms (`rN`: the top N highest-impact layers reverted to bf16/fp16; the `r80` (OneObsession_BASE_v2) and `r30` (Dirty-MossV3) arms are the v1.2 W8A8 ranking, the v1.1 `rN` label was the weight-only ranking).

---

## 1. Summary Comparison (HSWQ ConvRot INT8 vs Native ConvRot INT8)

### Cross-Model Overview

| Model | Setup | Bias | HSWQ Mean Cosine (↑) | Native Mean Cosine (↑) | Δ Cosine | HSWQ Mean MSE (↓) | Native Mean MSE (↓) | HSWQ Bifurcated (↓) | Native Bifurcated (↓) | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Moody-Moss-Mix-V7.1** | s+32 | 1off | **0.99040** | 0.98573 | **+.00467** | **0.0192** | 0.0286 | **0/25 (0%)** | **0/25 (0%)** | **HSWQ** |
| **Dirty-MossV2** | s+30 | 1off | **0.95047** | 0.92978 | **+.02069** | **0.0996** | 0.1410 | **1/25 (4%)** | 2/25 (8%) | **HSWQ** |
| **MOSS Image 2.5D sft bf16 mix** | s+10 | 1off | **0.99005** | 0.98957 | **+.00047** | **0.0199** | 0.0208 | **0/25 (0%)** | **0/25 (0%)** | **HSWQ** |
| **Moody-Vivid-Mix-V3** | s+23 | 1off | **0.97689** | 0.96271 | **+.01418** | **0.0462** | 0.0738 | **0/25 (0%)** | 2/25 (8%) | **HSWQ** |
| **1111_hina_MOSSImage_R4** | s+30 | 1off | **0.97345** | 0.96817 | **+.00528** | **0.0537** | 0.0649 | 1/25 (4%) | 1/25 (4%) | **HSWQ** |
| **juggernaut_moss_v1** | s+20 | 1off | **0.97225** | 0.96406 | **+.00818** | **0.0559** | 0.0727 | 1/25 (4%) | **0/25 (0%)** | **HSWQ** |
| **kromoss v1.0** | s+30 | 1off | **0.98256** | 0.97813 | **+.00443** | **0.0350** | 0.0440 | **0/25 (0%)** | **0/25 (0%)** | **HSWQ** |
| **OneObsession_BASE_v2** | r80 | 1off | **0.95377** | 0.90663 | **+.04714** | **0.0923** | 0.1861 | **1/25 (4%)** | 4/25 (16%) | **HSWQ** |
| **Dirty-MossV3** | r30 | 1off | **0.96653** | 0.95725 | **+.00928** | **0.0670** | 0.0852 | **0/25 (0%)** | 0/25 (0%) | **HSWQ** |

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

### 2.3. MOSS Image 2.5D sft bf16 mix (1off s+10)

#### Metric Overview
| Metric / Property | HSWQ ConvRot INT8 | Native ConvRot INT8 (Full Model) | Advantage |
| :--- | :--- | :--- | :--- |
| **Bias correction** | 1off | — | — |
| **Mean Final Cosine** (↑ better) | **0.99005** | 0.98957 | **+.00047** |
| **Min Final Cosine** (↑ better) | **0.95282** | 0.93829 | **+.01453** |
| **Max Final Cosine** (↑ better) | **0.99890** | 0.99868 | **+.00022** |
| **Mean Final Latent MSE** (↓ better) | **0.0199** | 0.0208 | **−0.0009 (4.3% error reduction)** |
| **Bifurcated Seeds Rate** (↓ better) | **0/25 (0%)** | **0/25 (0%)** | **No bifurcations in either arm** |
| **Trajectory Verdict** | 22/25 same-image, 3/25 drifted | 23/25 same-image, 2/25 drifted | **HSWQ wins both means and 12/25 per-seed comparisons** |

#### Side-by-Side per Seed (MOSS Image 2.5D sft bf16 mix)
| Seed | HSWQ Cosine | Native Cosine | Δ Cosine (↑ better) | HSWQ MSE | Native MSE | Δ MSE (↓ better) | HSWQ Verdict | Native Verdict | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | 0.99582 | **0.99742** | −.00160 | 0.0084 | **0.0052** | −0.0032 | same-image | same-image | **Native** |
| **1337** | **0.99561** | 0.99457 | +.00104 | **0.0088** | 0.0109 | +0.0021 | same-image | same-image | **HSWQ** |
| **2024** | 0.99446 | **0.99611** | −.00165 | 0.0111 | **0.0078** | −0.0033 | same-image | same-image | **Native** |
| **8888** | **0.98936** | 0.98361 | +.00575 | **0.0213** | 0.0327 | +0.0114 | same-image | same-image | **HSWQ** |
| **12345** | **0.97819** | 0.97594 | +.00225 | **0.0434** | 0.0479 | +0.0045 | drifted (different image) | drifted (different image) | **HSWQ** |
| **45678** | 0.99765 | **0.99814** | −.00049 | 0.0047 | **0.0037** | −0.0010 | same-image | same-image | **Native** |
| **98765** | **0.99039** | 0.98292 | +.00747 | **0.0192** | 0.0341 | +0.0149 | same-image | same-image | **HSWQ** |
| **102030** | **0.99499** | 0.99301 | +.00198 | **0.0100** | 0.0140 | +0.0039 | same-image | same-image | **HSWQ** |
| **246810** | 0.99387 | **0.99546** | −.00159 | 0.0122 | **0.0091** | −0.0032 | same-image | same-image | **Native** |
| **314159** | 0.99627 | **0.99849** | −.00222 | 0.0075 | **0.0030** | −0.0044 | same-image | same-image | **Native** |
| **555555** | 0.99366 | **0.99788** | −.00422 | 0.0127 | **0.0043** | −0.0084 | same-image | same-image | **Native** |
| **777777** | **0.99887** | 0.99868 | +.00019 | **0.0023** | 0.0027 | +0.0004 | same-image | same-image | **HSWQ** |
| **849201** | 0.95282 | **0.98040** | −.02758 | 0.0948 | **0.0393** | −0.0555 | drifted (different image) | same-image | **Native** |
| **1048576** | 0.97938 | **0.98501** | −.00563 | 0.0413 | **0.0299** | −0.0113 | drifted (different image) | same-image | **Native** |
| **2847193** | 0.98313 | **0.99293** | −.00980 | 0.0336 | **0.0141** | −0.0195 | same-image | same-image | **Native** |
| **5928104** | 0.98380 | **0.99069** | −.00689 | 0.0324 | **0.0186** | −0.0138 | same-image | same-image | **Native** |
| **7182818** | **0.99213** | 0.99075 | +.00138 | **0.0158** | 0.0185 | +0.0027 | same-image | same-image | **HSWQ** |
| **9999999** | **0.99593** | 0.99406 | +.00187 | **0.0081** | 0.0119 | +0.0037 | same-image | same-image | **HSWQ** |
| **14285714** | 0.98104 | **0.99578** | −.01474 | 0.0379 | **0.0084** | −0.0294 | same-image | same-image | **Native** |
| **27182818** | **0.99435** | 0.99145 | +.00290 | **0.0113** | 0.0170 | +0.0058 | same-image | same-image | **HSWQ** |
| **48151623** | **0.99307** | 0.93829 | +.05478 | **0.0139** | 0.1227 | +0.1088 | same-image | drifted (different image) | **HSWQ** |
| **67391024** | 0.98938 | **0.99013** | −.00075 | 0.0212 | **0.0197** | −0.0015 | same-image | same-image | **Native** |
| **83910294** | **0.99890** | 0.99800 | +.00090 | **0.0022** | 0.0040 | +0.0018 | same-image | same-image | **HSWQ** |
| **105829104** | 0.99369 | **0.99776** | −.00407 | 0.0126 | **0.0045** | −0.0081 | same-image | same-image | **Native** |
| **204858291** | **0.99439** | 0.98184 | +.01255 | **0.0112** | 0.0362 | +0.0250 | same-image | same-image | **HSWQ** |
| **Mean** | **0.99005** | 0.98957 | **+.00047** | **0.0199** | 0.0208 | **+0.0009** | **0/25 Bifurcated** | **0/25 Bifurcated** | **HSWQ (12/25)** |

### 2.4. Moody-Vivid-Mix-V3 (1off s+23)

#### Metric Overview
| Metric / Property | HSWQ ConvRot INT8 | Native ConvRot INT8 (Full Model) | Advantage |
| :--- | :--- | :--- | :--- |
| **Bias correction** | 1off | — | — |
| **Mean Final Cosine** (↑ better) | **0.97689** | 0.96271 | **+.01418** |
| **Min Final Cosine** (↑ better) | **0.83573** | 0.67359 | **+.16214** |
| **Max Final Cosine** (↑ better) | **0.99933** | 0.99931 | **+.00002** |
| **Mean Final Latent MSE** (↓ better) | **0.0462** | 0.0738 | **−0.0276 (37.4% error reduction)** |
| **Bifurcated Seeds Rate** (↓ better) | **0/25 (0%)** | 2/25 (8%) | **HSWQ 0/25 vs Native 2/25** |
| **Trajectory Verdict** | 15/25 same-image, 10/25 drifted | 16/25 same-image, 7/25 drifted, 2/25 bifurcated | **HSWQ wins 16/25 per-seed comparisons and the only PASS arm** |

#### Side-by-Side per Seed (Moody-Vivid-Mix-V3)
| Seed | HSWQ Cosine | Native Cosine | Δ Cosine (↑ better) | HSWQ MSE | Native MSE | Δ MSE (↓ better) | HSWQ Verdict | Native Verdict | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | 0.99628 | **0.99782** | −.00154 | 0.0074 | **0.0044** | −0.0031 | same-image | same-image | **Native** |
| **1337** | **0.99611** | 0.95651 | +.03960 | **0.0078** | 0.0870 | +0.0792 | same-image | drifted (different image) | **HSWQ** |
| **2024** | **0.99595** | 0.99059 | +.00536 | **0.0081** | 0.0188 | +0.0107 | same-image | same-image | **HSWQ** |
| **8888** | 0.97604 | **0.98153** | −.00549 | 0.0478 | **0.0369** | −0.0109 | drifted (different image) | same-image | **Native** |
| **12345** | 0.97939 | **0.99115** | −.01176 | 0.0411 | **0.0177** | −0.0234 | drifted (different image) | same-image | **Native** |
| **45678** | **0.98365** | 0.97926 | +.00439 | **0.0326** | 0.0414 | +0.0088 | same-image | drifted (different image) | **HSWQ** |
| **98765** | **0.98277** | 0.97040 | +.01237 | **0.0345** | 0.0593 | +0.0248 | same-image | drifted (different image) | **HSWQ** |
| **102030** | **0.83573** | 0.67359 | +.16214 | **0.3301** | 0.6477 | +0.3176 | drifted (different image) | bifurcated @step 23 | **HSWQ** |
| **246810** | 0.99360 | **0.99439** | −.00079 | 0.0128 | **0.0112** | −0.0016 | same-image | same-image | **Native** |
| **314159** | **0.99933** | 0.99931 | +.00002 | **0.0014** | 0.0014 | +0.0000 | same-image | same-image | **HSWQ** |
| **555555** | 0.94188 | **0.94414** | −.00226 | 0.1161 | **0.1116** | −0.0045 | drifted (different image) | drifted (different image) | **Native** |
| **777777** | **0.99810** | 0.99575 | +.00235 | **0.0038** | 0.0085 | +0.0047 | same-image | same-image | **HSWQ** |
| **849201** | 0.96364 | **0.99768** | −.03404 | 0.0727 | **0.0047** | −0.0681 | drifted (different image) | same-image | **Native** |
| **1048576** | **0.96703** | 0.96395 | +.00308 | **0.0657** | 0.0719 | +0.0062 | drifted (different image) | drifted (different image) | **HSWQ** |
| **2847193** | 0.97304 | **0.98754** | −.01450 | 0.0540 | **0.0249** | −0.0290 | drifted (different image) | same-image | **Native** |
| **5928104** | 0.94712 | **0.96799** | −.02087 | 0.1056 | **0.0641** | −0.0415 | drifted (different image) | drifted (different image) | **Native** |
| **7182818** | **0.99796** | 0.99728 | +.00068 | **0.0041** | 0.0055 | +0.0014 | same-image | same-image | **HSWQ** |
| **9999999** | **0.99841** | 0.99776 | +.00065 | **0.0032** | 0.0045 | +0.0013 | same-image | same-image | **HSWQ** |
| **14285714** | **0.95074** | 0.75083 | +.19991 | **0.0982** | 0.4849 | +0.3867 | drifted (different image) | bifurcated @step 24 | **HSWQ** |
| **27182818** | **0.97412** | 0.97144 | +.00268 | **0.0517** | 0.0573 | +0.0055 | drifted (different image) | drifted (different image) | **HSWQ** |
| **48151623** | **0.99460** | 0.99241 | +.00219 | **0.0108** | 0.0152 | +0.0044 | same-image | same-image | **HSWQ** |
| **67391024** | **0.99005** | 0.98292 | +.00713 | **0.0199** | 0.0342 | +0.0143 | same-image | same-image | **HSWQ** |
| **83910294** | **0.99723** | 0.99038 | +.00685 | **0.0056** | 0.0192 | +0.0137 | same-image | same-image | **HSWQ** |
| **105829104** | **0.99689** | 0.99623 | +.00066 | **0.0062** | 0.0075 | +0.0013 | same-image | same-image | **HSWQ** |
| **204858291** | 0.99262 | **0.99685** | −.00423 | 0.0147 | **0.0063** | −0.0085 | same-image | same-image | **Native** |
| **Mean** | **0.97689** | 0.96271 | **+.01418** | **0.0462** | 0.0738 | **+0.0276** | **0/25 Bifurcated** | 2/25 Bifurcated | **HSWQ (16/25)** |

### 2.5. 1111_hina_MOSSImage_R4 (1off s+30)

#### Metric Overview
| Metric / Property | HSWQ ConvRot INT8 | Native ConvRot INT8 (Full Model) | Advantage |
| :--- | :--- | :--- | :--- |
| **Bias correction** | 1off | — | — |
| **Mean Final Cosine** (↑ better) | **0.97345** | 0.96817 | **+.00528** |
| **Min Final Cosine** (↑ better) | 0.74233 | **0.80786** | **−.06553** |
| **Max Final Cosine** (↑ better) | 0.99829 | **0.99934** | **−.00105** |
| **Mean Final Latent MSE** (↓ better) | **0.0537** | 0.0649 | **−0.0112 (17.3% error reduction)** |
| **Bifurcated Seeds Rate** (↓ better) | 1/25 (4%) | 1/25 (4%) | **One bifurcated seed in each arm (seed 67391024)** |
| **Trajectory Verdict** | 18/25 same-image, 6/25 drifted, 1/25 bifurcated | 15/25 same-image, 9/25 drifted, 1/25 bifurcated | **HSWQ wins both means and 17/25 per-seed comparisons** |

#### Side-by-Side per Seed (1111_hina_MOSSImage_R4)
| Seed | HSWQ Cosine | Native Cosine | Δ Cosine (↑ better) | HSWQ MSE | Native MSE | Δ MSE (↓ better) | HSWQ Verdict | Native Verdict | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | **0.93528** | 0.93447 | +.00081 | **0.1291** | 0.1311 | +0.0020 | drifted (different image) | drifted (different image) | **HSWQ** |
| **1337** | **0.99489** | 0.98418 | +.01071 | **0.0102** | 0.0316 | +0.0214 | same-image | same-image | **HSWQ** |
| **2024** | **0.99393** | 0.98736 | +.00657 | **0.0121** | 0.0252 | +0.0131 | same-image | same-image | **HSWQ** |
| **8888** | **0.96393** | 0.96388 | +.00005 | **0.0719** | 0.0720 | +0.0001 | drifted (different image) | drifted (different image) | **HSWQ** |
| **12345** | **0.96831** | 0.96473 | +.00358 | **0.0635** | 0.0708 | +0.0074 | drifted (different image) | drifted (different image) | **HSWQ** |
| **45678** | 0.98554 | **0.98731** | −.00177 | 0.0288 | **0.0254** | −0.0034 | same-image | same-image | **Native** |
| **98765** | **0.99723** | 0.99284 | +.00439 | **0.0056** | 0.0143 | +0.0088 | same-image | same-image | **HSWQ** |
| **102030** | **0.97098** | 0.96197 | +.00901 | **0.0580** | 0.0763 | +0.0182 | drifted (different image) | drifted (different image) | **HSWQ** |
| **246810** | **0.93431** | 0.89152 | +.04279 | **0.1308** | 0.2168 | +0.0860 | drifted (different image) | drifted (different image) | **HSWQ** |
| **314159** | 0.98021 | **0.98149** | −.00128 | 0.0396 | **0.0369** | −0.0026 | same-image | same-image | **Native** |
| **555555** | **0.97672** | 0.96917 | +.00755 | **0.0463** | 0.0614 | +0.0151 | drifted (different image) | drifted (different image) | **HSWQ** |
| **777777** | 0.99213 | **0.99695** | −.00482 | 0.0157 | **0.0061** | −0.0096 | same-image | same-image | **Native** |
| **849201** | **0.99130** | 0.98756 | +.00374 | **0.0174** | 0.0249 | +0.0075 | same-image | same-image | **HSWQ** |
| **1048576** | 0.98244 | **0.99934** | −.01690 | 0.0350 | **0.0013** | −0.0337 | same-image | same-image | **Native** |
| **2847193** | 0.99334 | **0.99519** | −.00185 | 0.0133 | **0.0096** | −0.0037 | same-image | same-image | **Native** |
| **5928104** | **0.99810** | 0.99491 | +.00319 | **0.0038** | 0.0102 | +0.0064 | same-image | same-image | **HSWQ** |
| **7182818** | **0.99420** | 0.99340 | +.00080 | **0.0116** | 0.0132 | +0.0016 | same-image | same-image | **HSWQ** |
| **9999999** | **0.99829** | 0.99554 | +.00275 | **0.0034** | 0.0089 | +0.0055 | same-image | same-image | **HSWQ** |
| **14285714** | 0.98132 | **0.98155** | −.00023 | 0.0373 | **0.0370** | −0.0003 | same-image | same-image | **Native** |
| **27182818** | **0.99559** | 0.99443 | +.00116 | **0.0088** | 0.0112 | +0.0023 | same-image | same-image | **HSWQ** |
| **48151623** | 0.99477 | **0.99705** | −.00228 | 0.0105 | **0.0059** | −0.0045 | same-image | same-image | **Native** |
| **67391024** | 0.74233 | **0.80786** | −.06553 | 0.5319 | **0.4156** | −0.1163 | bifurcated @step 24 | bifurcated @step 24 | **Native** |
| **83910294** | **0.99555** | 0.96452 | +.03103 | **0.0089** | 0.0708 | +0.0619 | same-image | drifted (different image) | **HSWQ** |
| **105829104** | **0.99407** | 0.96580 | +.02827 | **0.0118** | 0.0680 | +0.0562 | same-image | drifted (different image) | **HSWQ** |
| **204858291** | **0.98156** | 0.91130 | +.07026 | **0.0367** | 0.1776 | +0.1409 | same-image | drifted (different image) | **HSWQ** |
| **Mean** | **0.97345** | 0.96817 | **+.00528** | **0.0537** | 0.0649 | **+0.0112** | 1/25 Bifurcated | 1/25 Bifurcated | **HSWQ (17/25)** |

### 2.6. juggernaut_moss_v1 (1off s+20)

#### Metric Overview
| Metric / Property | HSWQ ConvRot INT8 | Native ConvRot INT8 (Full Model) | Advantage |
| :--- | :--- | :--- | :--- |
| **Bias correction** | 1off | — | — |
| **Mean Final Cosine** (↑ better) | **0.97225** | 0.96406 | **+.00818** |
| **Min Final Cosine** (↑ better) | 0.78840 | **0.82504** | **−.03664** |
| **Max Final Cosine** (↑ better) | 0.99769 | **0.99775** | **−.00006** |
| **Mean Final Latent MSE** (↓ better) | **0.0559** | 0.0727 | **−0.0168 (23.1% error reduction)** |
| **Bifurcated Seeds Rate** (↓ better) | 1/25 (4%) | **0/25 (0%)** | **Native is the only arm without a bifurcation** |
| **Trajectory Verdict** | 15/25 same-image, 9/25 drifted, 1/25 bifurcated | 16/25 same-image, 9/25 drifted | **HSWQ wins both means and 14/25 per-seed; Native is the only PASS arm** |

#### Side-by-Side per Seed (juggernaut_moss_v1)
| Seed | HSWQ Cosine | Native Cosine | Δ Cosine (↑ better) | HSWQ MSE | Native MSE | Δ MSE (↓ better) | HSWQ Verdict | Native Verdict | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | **0.96348** | 0.96106 | +.00242 | **0.0737** | 0.0788 | +0.0050 | drifted (different image) | drifted (different image) | **HSWQ** |
| **1337** | **0.97174** | 0.85773 | +.11401 | **0.0565** | 0.2867 | +0.2302 | drifted (different image) | drifted (different image) | **HSWQ** |
| **2024** | 0.95174 | **0.96793** | −.01619 | 0.0967 | **0.0647** | −0.0321 | drifted (different image) | drifted (different image) | **Native** |
| **8888** | **0.92093** | 0.90546 | +.01547 | **0.1585** | 0.1889 | +0.0304 | drifted (different image) | drifted (different image) | **HSWQ** |
| **12345** | 0.98802 | **0.98974** | −.00172 | 0.0240 | **0.0206** | −0.0034 | same-image | same-image | **Native** |
| **45678** | **0.99769** | 0.99530 | +.00239 | **0.0046** | 0.0094 | +0.0048 | same-image | same-image | **HSWQ** |
| **98765** | **0.98972** | 0.98918 | +.00054 | **0.0206** | 0.0217 | +0.0011 | same-image | same-image | **HSWQ** |
| **102030** | **0.98962** | 0.98142 | +.00820 | **0.0208** | 0.0373 | +0.0165 | same-image | same-image | **HSWQ** |
| **246810** | **0.99715** | 0.99111 | +.00604 | **0.0057** | 0.0179 | +0.0121 | same-image | same-image | **HSWQ** |
| **314159** | **0.95765** | 0.83534 | +.12231 | **0.0848** | 0.3348 | +0.2500 | drifted (different image) | drifted (different image) | **HSWQ** |
| **555555** | 0.97555 | **0.98704** | −.01149 | 0.0491 | **0.0260** | −0.0231 | drifted (different image) | same-image | **Native** |
| **777777** | **0.95092** | 0.94831 | +.00261 | **0.0993** | 0.1050 | +0.0057 | drifted (different image) | drifted (different image) | **HSWQ** |
| **849201** | 0.99041 | **0.99271** | −.00230 | 0.0192 | **0.0146** | −0.0045 | same-image | same-image | **Native** |
| **1048576** | 0.96694 | **0.97634** | −.00940 | 0.0663 | **0.0476** | −0.0187 | drifted (different image) | drifted (different image) | **Native** |
| **2847193** | 0.99309 | **0.99775** | −.00466 | 0.0139 | **0.0045** | −0.0093 | same-image | same-image | **Native** |
| **5928104** | 0.99537 | **0.99669** | −.00132 | 0.0093 | **0.0066** | −0.0026 | same-image | same-image | **Native** |
| **7182818** | **0.99336** | 0.98866 | +.00470 | **0.0133** | 0.0228 | +0.0095 | same-image | same-image | **HSWQ** |
| **9999999** | **0.98425** | 0.98153 | +.00272 | **0.0314** | 0.0369 | +0.0055 | same-image | same-image | **HSWQ** |
| **14285714** | **0.99706** | 0.99072 | +.00634 | **0.0059** | 0.0186 | +0.0127 | same-image | same-image | **HSWQ** |
| **27182818** | **0.97762** | 0.97403 | +.00359 | **0.0447** | 0.0518 | +0.0071 | drifted (different image) | drifted (different image) | **HSWQ** |
| **48151623** | 0.99230 | **0.99346** | −.00116 | 0.0155 | **0.0132** | −0.0023 | same-image | same-image | **Native** |
| **67391024** | **0.99634** | 0.99467 | +.00167 | **0.0073** | 0.0107 | +0.0033 | same-image | same-image | **HSWQ** |
| **83910294** | 0.78840 | **0.82504** | −.03664 | 0.4305 | **0.3592** | −0.0713 | bifurcated @step 24 | drifted (different image) | **Native** |
| **105829104** | 0.98818 | **0.99042** | −.00224 | 0.0236 | **0.0192** | −0.0045 | same-image | same-image | **Native** |
| **204858291** | 0.98869 | **0.98997** | −.00128 | 0.0227 | **0.0202** | −0.0025 | same-image | same-image | **Native** |
| **Mean** | **0.97225** | 0.96406 | **+.00818** | **0.0559** | 0.0727 | **+0.0168** | 1/25 Bifurcated | **0/25 Bifurcated** | **HSWQ (14/25)** |

### 2.7. kromoss v1.0 (1off s+30)

#### Metric Overview
| Metric / Property | HSWQ ConvRot INT8 | Native ConvRot INT8 (Full Model) | Advantage |
| :--- | :--- | :--- | :--- |
| **Bias correction** | 1off | — | — |
| **Mean Final Cosine** (↑ better) | **0.98256** | 0.97813 | **+.00443** |
| **Min Final Cosine** (↑ better) | **0.94199** | 0.91625 | **+.02574** |
| **Max Final Cosine** (↑ better) | 0.99851 | **0.99868** | **−.00017** |
| **Mean Final Latent MSE** (↓ better) | **0.0350** | 0.0440 | **−0.0090 (20.4% error reduction)** |
| **Bifurcated Seeds Rate** (↓ better) | **0/25 (0%)** | **0/25 (0%)** | **No bifurcations in either arm** |
| **Trajectory Verdict** | 20/25 same-image, 5/25 drifted | 17/25 same-image, 8/25 drifted | **HSWQ wins both means and 17/25 per-seed comparisons; both arms PASS** |

#### Side-by-Side per Seed (kromoss v1.0)
| Seed | HSWQ Cosine | Native Cosine | Δ Cosine (↑ better) | HSWQ MSE | Native MSE | Δ MSE (↓ better) | HSWQ Verdict | Native Verdict | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | **0.98731** | 0.98383 | +.00348 | **0.0254** | 0.0325 | +0.0071 | same-image | same-image | **HSWQ** |
| **1337** | 0.98046 | **0.98419** | −.00373 | 0.0391 | **0.0316** | −0.0075 | same-image | same-image | **Native** |
| **2024** | 0.98692 | **0.98820** | −.00128 | 0.0262 | **0.0236** | −0.0026 | same-image | same-image | **Native** |
| **8888** | **0.99786** | 0.99609 | +.00177 | **0.0043** | 0.0078 | +0.0035 | same-image | same-image | **HSWQ** |
| **12345** | **0.96369** | 0.96007 | +.00362 | **0.0732** | 0.0805 | +0.0073 | drifted (different image) | drifted (different image) | **HSWQ** |
| **45678** | 0.99169 | **0.99259** | −.00090 | 0.0166 | **0.0148** | −0.0018 | same-image | same-image | **Native** |
| **98765** | **0.99287** | 0.98570 | +.00717 | **0.0143** | 0.0287 | +0.0144 | same-image | same-image | **HSWQ** |
| **102030** | **0.98844** | 0.95293 | +.03551 | **0.0232** | 0.0948 | +0.0716 | same-image | drifted (different image) | **HSWQ** |
| **246810** | 0.98182 | **0.99224** | −.01042 | 0.0364 | **0.0156** | −0.0209 | same-image | same-image | **Native** |
| **314159** | **0.94920** | 0.93087 | +.01833 | **0.1021** | 0.1390 | +0.0369 | drifted (different image) | drifted (different image) | **HSWQ** |
| **555555** | **0.99523** | 0.99208 | +.00315 | **0.0096** | 0.0159 | +0.0063 | same-image | same-image | **HSWQ** |
| **777777** | 0.98018 | **0.98699** | −.00681 | 0.0395 | **0.0260** | −0.0135 | same-image | same-image | **Native** |
| **849201** | **0.98195** | 0.97535 | +.00660 | **0.0361** | 0.0494 | +0.0132 | same-image | drifted (different image) | **HSWQ** |
| **1048576** | **0.94199** | 0.91625 | +.02574 | **0.1169** | 0.1696 | +0.0527 | drifted (different image) | drifted (different image) | **HSWQ** |
| **2847193** | 0.98200 | **0.99276** | −.01076 | 0.0360 | **0.0145** | −0.0215 | same-image | same-image | **Native** |
| **5928104** | **0.96925** | 0.96609 | +.00316 | **0.0616** | 0.0678 | +0.0062 | drifted (different image) | drifted (different image) | **HSWQ** |
| **7182818** | **0.99851** | 0.99785 | +.00066 | **0.0030** | 0.0043 | +0.0013 | same-image | same-image | **HSWQ** |
| **9999999** | **0.99300** | 0.98559 | +.00741 | **0.0141** | 0.0289 | +0.0148 | same-image | same-image | **HSWQ** |
| **14285714** | **0.98953** | 0.98109 | +.00844 | **0.0211** | 0.0384 | +0.0172 | same-image | same-image | **HSWQ** |
| **27182818** | **0.98228** | 0.97437 | +.00791 | **0.0355** | 0.0513 | +0.0158 | same-image | drifted (different image) | **HSWQ** |
| **48151623** | **0.99834** | 0.99558 | +.00276 | **0.0033** | 0.0089 | +0.0055 | same-image | same-image | **HSWQ** |
| **67391024** | 0.99752 | **0.99868** | −.00116 | 0.0050 | **0.0027** | −0.0023 | same-image | same-image | **Native** |
| **83910294** | 0.95351 | **0.95505** | −.00154 | 0.0927 | **0.0897** | −0.0030 | drifted (different image) | drifted (different image) | **Native** |
| **105829104** | **0.99024** | 0.98775 | +.00249 | **0.0195** | 0.0245 | +0.0050 | same-image | same-image | **HSWQ** |
| **204858291** | **0.99014** | 0.98097 | +.00917 | **0.0197** | 0.0382 | +0.0185 | same-image | same-image | **HSWQ** |
| **Mean** | **0.98256** | 0.97813 | **+.00443** | **0.0350** | 0.0440 | **+0.0090** | **0/25 Bifurcated** | **0/25 Bifurcated** | **HSWQ (17/25)** |

### 2.8. OneObsession_BASE_v2 (1off r80)

#### Metric Overview
| Metric / Property | HSWQ ConvRot INT8 | Native ConvRot INT8 (Full Model) | Advantage |
| :--- | :--- | :--- | :--- |
| **Bias correction** | 1off | — | — |
| **Mean Final Cosine** (↑ better) | **0.95377** | 0.90663 | **+.04714** |
| **Min Final Cosine** (↑ better) | **0.73271** | 0.62502 | **+.10769** |
| **Max Final Cosine** (↑ better) | **0.99717** | 0.99278 | **+.00439** |
| **Mean Final Latent MSE** (↓ better) | **0.0923** | 0.1861 | **−0.0939 (50.4% error reduction)** |
| **Bifurcated Seeds Rate** (↓ better) | **1/25 (4%)** | 4/25 (16%) | **HSWQ 1/25 vs Native 4/25** |
| **Trajectory Verdict** | 12/25 same-image, 12/25 drifted, 1/25 bifurcated | 4/25 same-image, 17/25 drifted, 4/25 bifurcated | **HSWQ wins both means and 20/25 per-seed comparisons; both arms FAIL** |

#### Side-by-Side per Seed (OneObsession_BASE_v2)
| Seed | HSWQ Cosine | Native Cosine | Δ Cosine (↑ better) | HSWQ MSE | Native MSE | Δ MSE (↓ better) | HSWQ Verdict | Native Verdict | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | 0.97168 | **0.98021** | −.00853 | 0.0566 | **0.0396** | −0.0170 | drifted (different image) | same-image | **Native** |
| **1337** | **0.99161** | 0.96783 | +.02378 | **0.0168** | 0.0644 | +0.0477 | same-image | drifted (different image) | **HSWQ** |
| **2024** | **0.98649** | 0.96973 | +.01676 | **0.0270** | 0.0603 | +0.0333 | same-image | drifted (different image) | **HSWQ** |
| **8888** | **0.98981** | 0.96709 | +.02272 | **0.0204** | 0.0658 | +0.0454 | same-image | drifted (different image) | **HSWQ** |
| **12345** | **0.98919** | 0.97721 | +.01198 | **0.0216** | 0.0456 | +0.0240 | same-image | drifted (different image) | **HSWQ** |
| **45678** | **0.98516** | 0.96204 | +.02312 | **0.0297** | 0.0760 | +0.0463 | same-image | drifted (different image) | **HSWQ** |
| **98765** | **0.99598** | 0.95054 | +.04544 | **0.0080** | 0.0994 | +0.0914 | same-image | drifted (different image) | **HSWQ** |
| **102030** | **0.94615** | 0.91987 | +.02628 | **0.1077** | 0.1603 | +0.0526 | drifted (different image) | drifted (different image) | **HSWQ** |
| **246810** | **0.98490** | 0.88822 | +.09668 | **0.0302** | 0.2238 | +0.1936 | same-image | drifted (different image) | **HSWQ** |
| **314159** | **0.93971** | 0.89689 | +.04282 | **0.1201** | 0.2046 | +0.0845 | drifted (different image) | drifted (different image) | **HSWQ** |
| **555555** | **0.99368** | 0.98118 | +.01250 | **0.0126** | 0.0377 | +0.0250 | same-image | same-image | **HSWQ** |
| **777777** | **0.96582** | 0.91549 | +.05033 | **0.0682** | 0.1685 | +0.1003 | drifted (different image) | drifted (different image) | **HSWQ** |
| **849201** | **0.98286** | 0.86927 | +.11359 | **0.0343** | 0.2621 | +0.2278 | same-image | drifted (different image) | **HSWQ** |
| **1048576** | **0.94281** | 0.90277 | +.04004 | **0.1144** | 0.1932 | +0.0788 | drifted (different image) | drifted (different image) | **HSWQ** |
| **2847193** | **0.98313** | 0.92158 | +.06155 | **0.0339** | 0.1575 | +0.1236 | same-image | drifted (different image) | **HSWQ** |
| **5928104** | **0.96104** | 0.76654 | +.19450 | **0.0777** | 0.4736 | +0.3959 | drifted (different image) | bifurcated @step 24 | **HSWQ** |
| **7182818** | **0.95813** | 0.76448 | +.19365 | **0.0844** | 0.4686 | +0.3842 | drifted (different image) | bifurcated @step 24 | **HSWQ** |
| **9999999** | **0.73271** | 0.68643 | +.04628 | **0.5276** | 0.6176 | +0.0900 | bifurcated @step 24 | bifurcated @step 24 | **HSWQ** |
| **14285714** | 0.87074 | **0.91580** | −.04506 | 0.2582 | **0.1679** | −0.0903 | drifted (different image) | drifted (different image) | **Native** |
| **27182818** | **0.96993** | 0.94992 | +.02001 | **0.0601** | 0.1001 | +0.0400 | drifted (different image) | drifted (different image) | **HSWQ** |
| **48151623** | 0.80516 | **0.96751** | −.16235 | 0.3928 | **0.0651** | −0.3277 | drifted (different image) | drifted (different image) | **Native** |
| **67391024** | 0.95467 | **0.99278** | −.03811 | 0.0907 | **0.0144** | −0.0762 | drifted (different image) | same-image | **Native** |
| **83910294** | **0.98578** | 0.94074 | +.04504 | **0.0284** | 0.1184 | +0.0900 | same-image | drifted (different image) | **HSWQ** |
| **105829104** | 0.95994 | **0.98653** | −.02659 | 0.0801 | **0.0269** | −0.0531 | drifted (different image) | same-image | **Native** |
| **204858291** | **0.99717** | 0.62502 | +.37215 | **0.0057** | 0.7419 | +0.7362 | same-image | bifurcated @step 24 | **HSWQ** |
| **Mean** | **0.95377** | 0.90663 | **+.04714** | **0.0923** | 0.1861 | **+0.0939** | **1/25 Bifurcated** | 4/25 Bifurcated | **HSWQ (20/25)** |

### 2.9. Dirty-MossV3 (1off r30)

#### Metric Overview
| Metric / Property | HSWQ ConvRot INT8 | Native ConvRot INT8 (Full Model) | Advantage |
| :--- | :--- | :--- | :--- |
| **Bias correction** | 1off | — | — |
| **Mean Final Cosine** (↑ better) | **0.96653** | 0.95725 | **+.00928** |
| **Min Final Cosine** (↑ better) | **0.89580** | 0.79068 | **+.10512** |
| **Max Final Cosine** (↑ better) | **0.99881** | 0.99797 | **+.00084** |
| **Mean Final Latent MSE** (↓ better) | **0.0670** | 0.0852 | **−0.0181 (21.3% error reduction)** |
| **Bifurcated Seeds Rate** (↓ better) | **0/25 (0%)** | 0/25 (0%) | **HSWQ 0/25 vs Native 0/25** |
| **Trajectory Verdict** | 14/25 same-image, 11/25 drifted, 0/25 bifurcated | 12/25 same-image, 13/25 drifted, 0/25 bifurcated | **HSWQ wins both means and 15/25 per-seed comparisons; both arms PASS** |

#### Side-by-Side per Seed (Dirty-MossV3)
| Seed | HSWQ Cosine | Native Cosine | Δ Cosine (↑ better) | HSWQ MSE | Native MSE | Δ MSE (↓ better) | HSWQ Verdict | Native Verdict | Winner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **42** | **0.99547** | 0.99316 | +.00231 | **0.0091** | 0.0137 | +0.0046 | same-image | same-image | **HSWQ** |
| **1337** | **0.94437** | 0.94041 | +.00396 | **0.1117** | 0.1194 | +0.0077 | drifted (different image) | drifted (different image) | **HSWQ** |
| **2024** | **0.97292** | 0.85086 | +.12206 | **0.0543** | 0.2967 | +0.2424 | drifted (different image) | drifted (different image) | **HSWQ** |
| **8888** | **0.99881** | 0.99761 | +.00120 | **0.0024** | 0.0048 | +0.0024 | same-image | same-image | **HSWQ** |
| **12345** | 0.98924 | **0.98927** | −.00003 | 0.0215 | **0.0214** | −0.0001 | same-image | same-image | **Native** |
| **45678** | **0.99802** | 0.99797 | +.00005 | **0.0040** | 0.0041 | +0.0001 | same-image | same-image | **HSWQ** |
| **98765** | **0.98619** | 0.98296 | +.00323 | **0.0278** | 0.0341 | +0.0063 | same-image | same-image | **HSWQ** |
| **102030** | **0.99554** | 0.99482 | +.00072 | **0.0089** | 0.0104 | +0.0014 | same-image | same-image | **HSWQ** |
| **246810** | 0.91114 | **0.91133** | −.00019 | 0.1778 | **0.1769** | −0.0009 | drifted (different image) | drifted (different image) | **Native** |
| **314159** | 0.96891 | **0.97633** | −.00742 | 0.0625 | **0.0473** | −0.0152 | drifted (different image) | drifted (different image) | **Native** |
| **555555** | **0.91221** | 0.88821 | +.02400 | **0.1757** | 0.2234 | +0.0477 | drifted (different image) | drifted (different image) | **HSWQ** |
| **777777** | 0.93712 | **0.95286** | −.01574 | 0.1271 | **0.0949** | −0.0322 | drifted (different image) | drifted (different image) | **Native** |
| **849201** | 0.99687 | **0.99699** | −.00012 | 0.0063 | **0.0060** | −0.0002 | same-image | same-image | **Native** |
| **1048576** | **0.98450** | 0.94768 | +.03682 | **0.0312** | 0.1052 | +0.0740 | same-image | drifted (different image) | **HSWQ** |
| **2847193** | 0.98652 | **0.99463** | −.00811 | 0.0270 | **0.0108** | −0.0162 | same-image | same-image | **Native** |
| **5928104** | **0.98832** | 0.92072 | +.06760 | **0.0234** | 0.1584 | +0.1350 | same-image | drifted (different image) | **HSWQ** |
| **7182818** | **0.99806** | 0.99628 | +.00178 | **0.0039** | 0.0074 | +0.0035 | same-image | same-image | **HSWQ** |
| **9999999** | **0.98731** | 0.98446 | +.00285 | **0.0254** | 0.0311 | +0.0056 | same-image | same-image | **HSWQ** |
| **14285714** | 0.89580 | **0.92648** | −.03068 | 0.2086 | **0.1473** | −0.0613 | drifted (different image) | drifted (different image) | **Native** |
| **27182818** | 0.93487 | **0.99504** | −.06017 | 0.1301 | **0.0099** | −0.1202 | drifted (different image) | same-image | **Native** |
| **48151623** | **0.99593** | 0.96826 | +.02767 | **0.0082** | 0.0634 | +0.0552 | same-image | drifted (different image) | **HSWQ** |
| **67391024** | **0.98902** | 0.98386 | +.00516 | **0.0220** | 0.0323 | +0.0103 | same-image | same-image | **HSWQ** |
| **83910294** | **0.90979** | 0.79068 | +.11911 | **0.1804** | 0.4111 | +0.2307 | drifted (different image) | drifted (different image) | **HSWQ** |
| **105829104** | 0.92832 | **0.97996** | −.05164 | 0.1433 | **0.0401** | −0.1032 | drifted (different image) | drifted (different image) | **Native** |
| **204858291** | 0.95811 | **0.97043** | −.01232 | 0.0836 | **0.0591** | −0.0245 | drifted (different image) | drifted (different image) | **Native** |
| **Mean** | **0.96653** | 0.95725 | **+.00928** | **0.0670** | 0.0852 | **+0.0181** | **0/25 Bifurcated** | 0/25 Bifurcated | **HSWQ (15/25)** |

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

15. **Consistent gain on both means (MOSS Image 2.5D sft bf16 mix):**
    HSWQ is ahead on mean final cosine (0.99005 vs 0.98957, +.00047) and on mean final latent MSE (0.0199 vs 0.0208, 4.3% lower error), winning both means. The per-seed tally is 12/25 for HSWQ against 13/25 for Native with no mixed seed.
16. **Bifurcations (MOSS Image 2.5D sft bf16 mix):**
    Neither arm produces a bifurcated seed — HSWQ ConvRot INT8 0/25 and Native ConvRot INT8 0/25 — and both arms record `GATE: mean >= 0.95 AND 0/25 bifurcated -> PASS`. The same-image seed count is 22/25 (HSWQ) against 23/25 (Native).
17. **Worst-case robustness (MOSS Image 2.5D sft bf16 mix):**
    The worst seed is 0.95282 (HSWQ, seed 849201) vs 0.93829 (Native, seed 48151623), and the drifted-seed set moves from {12345, 48151623} (Native) to {12345, 849201, 1048576} (HSWQ): seed 48151623 returns to the same-image side (0.93829 → 0.99307) while seeds 849201 (0.98040 → 0.95282) and 1048576 (0.98501 → 0.97938) drift.
18. **Setup (MOSS Image 2.5D sft bf16 mix):**
    The checkpoint was benchmarked with bias correction **OFF** (`1off`) and `--keep_sensitive 10` (`s+10`), taken verbatim from the HSWQ run tag in `score_moss_int8.txt`. The log records no pack file name or size for this checkpoint.
19. **Speed (MOSS Image 2.5D sft bf16 mix):**
    Average wall time per seed from the score log: FP16 14.48 s vs 7.50 s for the HSWQ pack (+48.2%) and 6.77 s for the native pack (+53.2%); the native baseline stays the faster arm.

20. **Gate split (Moody-Vivid-Mix-V3):**
    HSWQ records `GATE: mean >= 0.95 AND 0/25 bifurcated -> PASS` while Native records `FAIL`: Native bifurcates on seed 102030 (max-step-drop 0.0675 at step 23) and seed 14285714 (0.0612 at step 24), and HSWQ has no bifurcated seed. HSWQ is ahead on mean final cosine (0.97689 vs 0.96271, +.01418) and mean final latent MSE (0.0462 vs 0.0738, 37.4% lower error), winning both means and 16 of 25 per-seed comparisons (Native 9, no mixed seeds).
21. **Worst-case robustness (Moody-Vivid-Mix-V3):**
    The worst seed is 102030 in both arms — 0.83573 (HSWQ) against 0.67359 (Native) — and the drifted-seed set moves from {1337, 45678, 98765, 555555, 1048576, 5928104, 27182818} plus the two bifurcated seeds {102030, 14285714} (Native) to {8888, 12345, 102030, 555555, 849201, 1048576, 2847193, 5928104, 14285714, 27182818} (HSWQ): seeds 102030 (0.67359 → 0.83573) and 14285714 (0.75083 → 0.95074) leave the bifurcated side, seeds 1337 (0.95651 → 0.99611), 45678 and 98765 return to same-image, while seeds 8888, 12345, 2847193 and 849201 drift.
22. **Setup (Moody-Vivid-Mix-V3):**
    The checkpoint was benchmarked with bias correction **OFF** (`1off`) and `--keep_sensitive 23` (`s+23`), taken verbatim from the HSWQ run tag in `score_moss_int8.txt`. The log records no pack file name or size for this checkpoint.
23. **Speed (Moody-Vivid-Mix-V3):**
    Average wall time per seed from the score log: FP16 15.95 s vs 8.12 s for the HSWQ pack (+49.1%) and 7.01 s for the native pack (+56.0%); the native baseline stays the faster arm.

24. **Gate split (1111_hina_MOSSImage_R4):**
    Both arms fail the gate with one bifurcated seed each — seed 67391024 in both arms (HSWQ max-step-drop 0.0706, Native 0.0537, both at step 24). HSWQ is ahead on mean final cosine (0.97345 vs 0.96817, +.00528) and mean final latent MSE (0.0537 vs 0.0649, 17.3% lower error), winning both means and 17 of 25 per-seed comparisons (Native 8, no mixed seeds).
25. **Worst-case robustness (1111_hina_MOSSImage_R4):**
    The worst seed is 67391024 in both arms — 0.74233 (HSWQ) against 0.80786 (Native) — and the drifted-seed set moves from {42, 8888, 12345, 102030, 246810, 555555, 83910294, 105829104, 204858291} (Native) to {42, 8888, 12345, 102030, 246810, 555555} (HSWQ): seeds 83910294 (0.96452 → 0.99555), 105829104 (0.96580 → 0.99407) and 204858291 (0.91130 → 0.98156) return to the same-image side, while the shared bifurcated seed drops further (0.80786 → 0.74233).
26. **Setup and speed (1111_hina_MOSSImage_R4):**
    Bias correction **OFF** (`1off`) and `--keep_sensitive 30` (`s+30`), taken verbatim from the HSWQ run tag in `score_moss_int8.txt`; the log records no pack file name or size for this checkpoint. Average wall time per seed: FP16 15.30 s vs 8.34 s for the HSWQ pack (+45.5%) and 6.71 s for the native pack (+56.1%); the native baseline stays the faster arm.
27. **Gate split (juggernaut_moss_v1):**
    The arms split the other way: HSWQ fails the gate with 1/25 bifurcated (seed 83910294, max-step-drop 0.0542 at step 24) while Native records `GATE: mean >= 0.95 AND 0/25 bifurcated -> PASS` (mean 0.96406, 0/25). HSWQ is still ahead on mean final cosine (0.97225 vs 0.96406, +.00818) and mean final latent MSE (0.0559 vs 0.0727, 23.1% lower error), winning both means and 14 of 25 per-seed comparisons (Native 11, no mixed seeds).
28. **Worst-case robustness (juggernaut_moss_v1):**
    The worst seed is 83910294 in both arms — 0.78840 (HSWQ, bifurcated) against 0.82504 (Native, drifted) — and the drifted-seed set moves from {42, 1337, 2024, 8888, 314159, 777777, 1048576, 27182818, 83910294} (Native) to {42, 1337, 2024, 8888, 314159, 555555, 777777, 1048576, 27182818} (HSWQ): seed 555555 leaves the same-image side (Native 0.98704 → HSWQ 0.97555) and seed 83910294 crosses from drifted into bifurcated (0.82504 → 0.78840).
29. **Setup and speed (juggernaut_moss_v1):**
    Bias correction **OFF** (`1off`) and `--keep_sensitive 20` (`s+20`), taken verbatim from the HSWQ run tag in `score_moss_int8.txt`; the log records no pack file name or size for this checkpoint. Average wall time per seed: FP16 15.19 s vs 7.55 s for the HSWQ pack (+50.3%) and 6.55 s for the native pack (+56.9%); the native baseline stays the faster arm.

30. **Gate and means (kromoss v1.0):**
    Both arms record `GATE: mean >= 0.95 AND 0/25 bifurcated -> PASS`. HSWQ is ahead on mean final cosine (0.98256 vs 0.97813, +.00443) and mean final latent MSE (0.0350 vs 0.0440, 20.4% lower error), winning both means and 17 of 25 per-seed comparisons (Native 8, no mixed seeds).
31. **Worst-case robustness (kromoss v1.0):**
    The worst seed is 1048576 in both arms — 0.94199 (HSWQ) against 0.91625 (Native) — and the drifted-seed set moves from {12345, 102030, 314159, 849201, 1048576, 5928104, 27182818, 83910294} (Native) to {12345, 314159, 1048576, 5928104, 83910294} (HSWQ): seeds 102030 (0.95293 → 0.98844), 849201 (0.97535 → 0.98195) and 27182818 (0.97437 → 0.98228) return to the same-image side. The maximum final cosine is the one metric where Native is ahead (0.99868 vs 0.99851).
32. **Setup and speed (kromoss v1.0):**
    Bias correction **OFF** (`1off`) and `--keep_sensitive 30` (`s+30`), taken verbatim from the HSWQ run tag in `score_moss_int8.txt`; the log records no pack file name or size for this checkpoint. Average wall time per seed: FP16 15.91 s vs 8.22 s for the HSWQ pack (+48.4%) and 6.85 s for the native pack (+56.9%); the native baseline stays the faster arm.

33. **Gate result (OneObsession_BASE_v2, HSWQ v1.2 W8A8 reverse `r80`):**
    Both arms record `GATE: mean >= 0.95 AND 0/25 bifurcated -> FAIL`. HSWQ records mean 0.95377 with 1/25 bifurcated (seed 9999999, max-step-drop 0.0645 at step 24); Native records mean 0.90663 with 4/25 bifurcated (seeds 5928104 at 0.0579, 7182818 at 0.0574, 9999999 at 0.0740 and 204858291 at 0.0873, all at step 24). HSWQ is ahead on mean final cosine (0.95377 vs 0.90663, +.04714) and mean final latent MSE (0.0923 vs 0.1861, 50.4% lower error), winning both means and 20 of 25 per-seed comparisons (Native 5, no mixed seeds).
34. **Worst-case robustness (OneObsession_BASE_v2):**
    The worst seed in the HSWQ arm is 9999999 (0.73271, bifurcated) and the worst in the Native arm is 204858291 (0.62502, bifurcated). The drifted-seed set moves from {1337, 2024, 8888, 12345, 45678, 98765, 102030, 246810, 314159, 777777, 849201, 1048576, 2847193, 14285714, 27182818, 48151623, 83910294} (Native) to {42, 102030, 314159, 777777, 1048576, 5928104, 7182818, 14285714, 27182818, 48151623, 67391024, 105829104} (HSWQ): seeds 1337 (0.96783 -> 0.99161), 2024 (0.96973 -> 0.98649), 8888 (0.96709 -> 0.98981), 12345 (0.97721 -> 0.98919), 45678 (0.96204 -> 0.98516), 98765 (0.95054 -> 0.99598), 246810 (0.88822 -> 0.98490), 849201 (0.86927 -> 0.98286), 2847193 (0.92158 -> 0.98313), 83910294 (0.94074 -> 0.98578) return to the same-image side, 204858291 leaves the bifurcated side for same-image (0.62502 -> 0.99717), seeds 5928104 (0.76654 -> 0.96104), 7182818 (0.76448 -> 0.95813) move from bifurcated to drifted, seeds 42 (0.98021 -> 0.97168), 67391024 (0.99278 -> 0.95467), 105829104 (0.98653 -> 0.95994) drift, and seed 9999999 remains bifurcated (0.68643 -> 0.73271).
35. **Setup and speed (OneObsession_BASE_v2):**
    Bias correction **OFF** (`1off`) and the **HSWQ v1.2 W8A8 reverse arm `r80`** (K = 80 layers returned to their original dtype by the W8A8 trajectory-impact reverse ranking of `moss/diag_impact_v2.py`), so this report mixes HSWQ v1.0 arms (`s+N`) with a HSWQ v1.2 arm (`rN`). The log records no pack file name or size for this checkpoint. Average wall time per seed: FP16 15.65 s vs 10.43 s for the HSWQ pack (+33.4%) and 6.82 s for the native pack (+56.5%); the native baseline stays the faster arm.
36. **Gate result (Dirty-MossV3, HSWQ v1.2 W8A8 reverse `r30`):**
    Both arms record `GATE: mean >= 0.95 AND 0/25 bifurcated -> PASS`. HSWQ records mean 0.96653 with 0/25 bifurcated and 14/25 same-image; Native records mean 0.95725 with 0/25 bifurcated and 12/25 same-image. HSWQ is ahead on mean final cosine (0.96653 vs 0.95725, +.00928) and mean final latent MSE (0.0670 vs 0.0852, 21.3% lower error), winning both means and 15 of 25 per-seed comparisons (Native 10, no mixed seeds).
37. **Worst-case robustness (Dirty-MossV3):**
    The worst seed in the HSWQ arm is 14285714 (0.89580, drifted (different image)) and the worst in the Native arm is 83910294 (0.79068, drifted (different image)). The drifted-seed set moves from {1337, 2024, 246810, 314159, 555555, 777777, 1048576, 5928104, 14285714, 48151623, 83910294, 105829104, 204858291} (Native) to {1337, 2024, 246810, 314159, 555555, 777777, 14285714, 27182818, 83910294, 105829104, 204858291} (HSWQ): seeds 1048576 (0.94768 -> 0.98450), 5928104 (0.92072 -> 0.98832), 48151623 (0.96826 -> 0.99593) return to the same-image side, seed 27182818 drifts (0.99504 -> 0.93487), and neither arm produces a bifurcated seed.
38. **Setup and speed (Dirty-MossV3):**
    Bias correction **OFF** (`1off`) and the **HSWQ v1.2 W8A8 reverse arm `r30`** (K = 30 layers returned to their original dtype by the W8A8 trajectory-impact reverse ranking of `moss/diag_impact_v2.py`), so this report mixes HSWQ v1.0 arms (`s+N`) with HSWQ v1.2 arms (`rN`). The log records no pack file name or size for this checkpoint. Average wall time per seed: FP16 15.66 s vs 8.05 s for the HSWQ pack (+48.6%) and 6.73 s for the native pack (+57.0%); the native baseline stays the faster arm.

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
- **Setup tags:** `s+N` = HSWQ v1.0 `--keep_sensitive N` (the top N highest-error DiT weights are reverted to their original dtype by the DualMonitor × HistMSE composite ranking; picks from the pool of INT8-quantized layers); `rN` = HSWQ trajectory-impact reverse with K = N (the top N highest trajectory-impact layers are reverted from ConvRot INT8 to their original bf16/fp16 dtype by `moss/gen_reverse_int8.py`; the `r80` (OneObsession_BASE_v2) and `r30` (Dirty-MossV3) arms use the v1.2 W8A8 ranking `moss/diag_impact_v2.py`, the v1.1 `rN` label used the weight-only ranking `moss/diag_impact.py`). Taken verbatim from the HSWQ run tag in `score_moss_int8.txt`.
- **Protocol:** 25 seeds as recorded in `score_moss_int8.txt` — 42, 1337, 2024, 8888, 12345, 45678, 98765, 102030, 246810, 314159, 555555, 777777, 849201, 1048576, 2847193, 5928104, 7182818, 9999999, 14285714, 27182818, 48151623, 67391024, 83910294, 105829104, 204858291. The score log does not record the step count or sampler settings; the script defaults are 25 steps, 1024×1024, cfg 1.0, euler / simple. See [How to quantize MOSS-Image.md](../md/How%20to%20quantize%20MOSS-Image.md).
