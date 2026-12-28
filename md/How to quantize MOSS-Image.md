# How to quantize MOSS-Image

MOSS-Image has two HSWQ ConvRot INT8 paths. **HSWQ v1.0** (`moss/hswq_convrot_int8_moss_v1.0.py`) is the sensitivity-weighted path (`--keep_sensitive M` is required to make its protection act) and is the recommended path for **realistic-photo checkpoints**. **HSWQ v1.2** is the trajectory-impact reverse path (`moss/hswq_convrot_int8_moss_v1.2.py`, with `moss/diag_impact_v2.py` and `moss/gen_reverse_int8.py`) and is the path for **anime-style checkpoints**: it ranks each layer by its measured trajectory impact under the runtime W8A8 operator (weight + activation INT8) and returns the most sensitive layers from ConvRot INT8 to their original bf16/fp16 dtype, reverting a larger number of layers to fp16 than for a realistic-photo checkpoint. `moss/native_convert_int8_moss.py` is the plain all-INT8 baseline both build on - the same pack the v1.0 converter writes when `--keep_sensitive` is omitted.

The post-convert fidelity benchmark is **latent-space trajectory divergence** (per-step cosine + bifurcation detection) with the deterministic 25-seed set, which is a stronger measure than decoded SSIM for quantization accuracy.

**Anime-style checkpoints: use HSWQ v1.2.** Many anime-style checkpoints already collapse to 0.9 or below in mean final cosine at the plain all-INT8 stage (native ConvRot INT8), and the HSWQ v1.0 sensitivity protection does not lift them past the 0.95 gate. For anime-style checkpoints use the **HSWQ v1.2 reverse** path (`moss/hswq_convrot_int8_moss_v1.2.py`, or `moss/diag_impact_v2.py` → `moss/gen_reverse_int8.py`) and revert a larger number of layers to fp16. Check the checkpoint with the 25-seed trajectory comparison before relying on it.

**Recommended path by checkpoint style:** for realistic-photo checkpoints use **HSWQ v1.0** (`moss/hswq_convrot_int8_moss_v1.0.py`, `--keep_sensitive`); for anime-style checkpoints use the **HSWQ v1.2 reverse** path (`moss/diag_impact_v2.py` → `moss/gen_reverse_int8.py`, or `--impact` + `--keep_sensitive K`), reverting **a larger number of layers to fp16** than for a realistic-photo checkpoint.

## Clone the repository

```bash
git clone https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization.git
cd Hybrid-Sensitivity-Weighted-Quantization
```

## Install PyTorch (CUDA)

First, install PyTorch (CUDA).
In a Windows environment on a local PC, it is advisable to set up a venv virtual environment.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

## Install other libraries

```bash
pip install -r requirements.txt
pip install -U comfy_kitchen
```

`comfy_kitchen` provides the quantization kernels and layout operations. `diffusers accelerate scikit-image` are not needed by the MOSS converter itself.

## Model detection

The converter detects the MOSS-Image family the same way ComfyUI `model_detection` does, through the signature `shared_block_modulation.weight` + `layers.0.proj.ffn_up_gate.weight`. Detection is **fatal on failure**: a file without the signature aborts instead of silently producing a wrong-format pack.

No structure blacklist and no BF16 keep applies on MOSS-Image: every DiT Linear/Conv2d `.weight` (fp16/fp32/bf16) that is ConvRot-eligible is packed, and non-diffusion tensors keep their original dtype as-is. MOSS-Image has no embedded VAE; the text encoder (Qwen3.5-9B) is a separate file.

## Quantize a MOSS-Image model (CLI)

Replace every `<...>` placeholder with a real path on your machine.

Required: **`--model`** (alias `--input`) and **`--output`** only.

```bash
python "moss/native_convert_int8_moss.py" --model "<path-to-unet>/<moss>.safetensors" --output "<path-to-unet>/<moss>_convrot_int8.safetensors"
```

**Notes:**

- **FULL ConvRot** (Linear + Conv2d when `in_dim` / `in_channels` is divisible by a power-of-4 group size) is **ON by default**. Pass `--no-convrot` only for plain INT8 without ConvRot.
- **`--group_size`** (default `256`): preferred ConvRot Hadamard group size; layers whose input width is not divisible by a power-of-4 divisor fall back to a smaller power of 4, and layers with no power-of-4 divisor stay plain tensorwise.
- **`--per_channel_int8`:** per-out-channel amax/scale for plain (non-ConvRot) packs only; format tag stays `int8_tensorwise`.
- **Bias correction (Card 1, optional):** `--bias_correction` + `--calib_file <prompts.txt>` + `--clip_path <qwen3.5-9b pack>` + `--comfy_path <ComfyUI root>` applies Card 1 (`bias += -(W_q - W) @ mu_x`) on all INT8 Linear/Conv, with the prompts encoded through the Comfy CLIP at `CLIPType.MOSS_IMAGE` and the act moments measured by DualMonitor over `--num_calib_samples` (default 32) samples at `--num_inference_steps` (default 25) timesteps. On the reference checkpoint the DualMonitor covered 185 layers and the correction applied to the 16 layers that carry bias (`no_bias=169`, `no_act=0`, `bad_shape=0`).
- The run prints `Converted layers: 185, Kept (other): 193` on the reference checkpoint (reference model 10,164,663,992 B → pack 5,088,552,570 B, ≈ 50% of the FP16 base).

## Validate the pack (25-seed trajectory)

```bash
python "benchmark/moss_int8_traj_compare.py" --fp16 "<path-to-unet>/<moss>.safetensors" --int8 "<path-to-unet>/<moss>_convrot_int8.safetensors" --clip_path "<path-to-qwen3.5-9b-pack>" --comfy_path "<path-to-ComfyUI>"
```

Protocol: the deterministic 25-seed set, 25 steps, 1024×1024, cfg 1.0, euler / simple.

`--seeds` defaults to the deterministic 25-seed set used by every model family in this repository; `--out <file.json>` writes the summary. Production gate: **mean final cosine ≥ 0.95 AND 0/25 bifurcated** (per-seed verdicts: `same-image` = final cosine ≥ 0.98 and no step crossed the threshold; `bifurcated` = single-step cosine drop > 0.05; `drifted` = otherwise).

Reference result on the published checkpoint (`moss_int8_traj_25.json`): mean final cosine **0.97779**, min 0.92547, max 0.99907, same-image 16/25, bifurcated 0/25. The 25-seed comparison was run on the CLIP encoder output; that run's own protocol block is stored in the same JSON, and the figures above are that run's result rather than a GATE PASS claim.

## HSWQ v1.0 — sensitivity-weighted ConvRot INT8 (`moss/hswq_convrot_int8_moss_v1.0.py`)

The native converter above is the plain compression path. The **HSWQ v1.0** converter adds
DualMonitor calibration, Card 1 bias correction and data-driven sensitivity protection on top of
the same ConvRot INT8 pack. It detects MOSS-Image by the same signature
(`shared_block_modulation.weight` + `layers.0.proj.ffn_up_gate.weight`) and is fatal on failure.

**For realistic-photo checkpoints this v1.0 path is the recommended one.**

**`--keep_sensitive M` is required, not optional.** Without it the converter packs exactly the same
ConvRot-eligible layers as the native converter, so the result *is* the native pack: on a synthetic
MOSS checkpoint the two converters produced byte-identical files (same size, same SHA-256, every
tensor equal) with `--keep_sensitive` omitted. Only `--keep_sensitive` makes the measured
sensitivity act on the pack — it keeps the top M layers of the DualMonitor $E[x^2]$ × HistMSE
composite ranking in their original dtype, so M layers fewer are INT8. Each protected layer trades
a 1-byte int8 weight (plus a 4-byte per-out-channel scale and its `.comfy_quant` entry) for a
2-byte FP16/BF16 weight, so the pack grows by about one byte per weight element minus the dropped
scale bytes — `+15,203 B` for 3 protected layers (17,408 weights) on a synthetic checkpoint. A pack
built without it is not an HSWQ pack.

### Prerequisites for calibration

1. **Calibration prompts:** a text file, one prompt per line.
2. **MOSS-Image text encoder:** the Qwen3.5-9B pack used by ComfyUI `CLIPType.MOSS_IMAGE`
   (an INT8 ConvRot pack of it works: the CLIP path reads it like any other).
3. **ComfyUI path:** a root that contains `comfy/ldm/moss_image/model.py`.
4. **VRAM:** the CLIP is encoded first and unloaded, then the DiT is loaded for the DualMonitor
   sweep; 16 GB or more is recommended.
5. **`--keep_sensitive M`:** the protection count. It is what turns the conversion into HSWQ, and it
   forces the DualMonitor run, so items 1–3 are needed whenever it is given. Omitting it while
   keeping the paths does not protect anything — the run just costs the calibration time.

### 1. Standard HSWQ ConvRot INT8 (Card 1 ON + sensitivity protection)

```bash
python "moss/hswq_convrot_int8_moss_v1.0.py" \
  --model "<path-to-unet>/<moss>.safetensors" \
  --output "<path-to-unet>/<moss>_hswq_convrot_int8_1on_k15.safetensors" \
  --calib_file "sample/calibration_prompts_128.txt" \
  --clip_path "<path-to-clip>/qwen3.5-9b_convrot_int8.safetensors" \
  --comfy_path "<path-to-ComfyUI>" \
  --num_calib_samples 32 \
  --num_inference_steps 25 \
  --keep_sensitive 15 \
  --per_channel_int8 \
  --bias_correction
```

### 2. Card 1 OFF (`1off`)

The same command without `--bias_correction`. `--keep_sensitive` stays in the command: Card 1 OFF
drops the bias delta only, not the protection. DualMonitor still runs because `--keep_sensitive`
forces it.

### 3. How many layers to protect (`M`)

`--keep_sensitive M` reverts the top M layers of the DualMonitor $E[x^2]$ × HistMSE composite
ranking to their original dtype after the ConvRot INT8 pass. `M` is a per-checkpoint search value,
not a method constant — the same role `K` plays for SD1.5. Raising it keeps more of the top-error
layers out of INT8 (the pack gets larger and closer to the FP16 base); lowering it shrinks the pack
toward the all-INT8 pack.

```bash
python "moss/hswq_convrot_int8_moss_v1.0.py" \
  --model "<path-to-unet>/<moss>.safetensors" \
  --output "<path-to-unet>/<moss>_hswq_convrot_int8_k15.safetensors" \
  --calib_file "sample/calibration_prompts_128.txt" \
  --clip_path "<path-to-clip>/qwen3.5-9b_convrot_int8.safetensors" \
  --comfy_path "<path-to-ComfyUI>" \
  --keep_sensitive 15 \
  --per_channel_int8
```

**No MOSS-Image sweep of `M` is recorded in this repository yet.** Treat 15 as an example value,
not a measured optimum for this family, and gate the pack with the 25-seed trajectory comparison
before publishing it. The ranking is printed per layer (`[keep_sensitive] Reverting top …`), so the
sweep is read directly from a run's own log.

### What this family's converter does

- **No structure blacklist.** Every ConvRot-eligible DiT Linear is packed and non-diffusion tensors
  keep their dtype. There is no `first.` / `last.` / `mod.` / `norm` / `projector` exclusion list on
  this family.
- **Card 1 does apply.** The reference checkpoint carries 16 bias tensors, and the 2-D Linear blocks
  that get quantized carry bias (`text_embedder.blocks.{0,1}.{qkv,proj,ffn_gate,ffn_up,ffn_down}`,
  `text_embedder.proj`, `time_embedding.0`, `time_embedding.2`, `video_embedder`). The delta
  `bias += -(W_q - W) @ mu_x` therefore has a target.
- **No Conv2d.** The checkpoints measured so far hold 185 2-D matmul weights and 0 4-D weights, so
  the ConvRot Conv2d branch never fires; the pack is Linear-only INT8.
- **CLIP type is `MOSS_IMAGE`** (Qwen3.5-9B).

### Measured reference point

The native path on the published checkpoint reports `Converted layers: 185, Kept (other): 193`,
10,164,663,992 B → 5,088,552,570 B (≈ 50 % of the FP16 base), and the 25-seed trajectory gate
mean final cosine **0.97779**, min 0.92547, 0/25 bifurcated. Those are the all-INT8 numbers: they
are what `moss/native_convert_int8_moss.py` produces, and also what the HSWQ v1.0 converter
produces when `--keep_sensitive` is omitted.

An HSWQ pack carries **185 − min(M, 185)** INT8 layers, because those layers stay in their original
dtype; `M` above the ranked pool protects the whole pool. Its own calibration and gate numbers are
re-measured per checkpoint and are not inherited from the native run.

---

## HSWQ v1.2 — trajectory-impact reverse (`moss/hswq_convrot_int8_moss_v1.2.py`, `moss/diag_impact_v2.py`, `moss/gen_reverse_int8.py`)

HSWQ v1.2 is the **reverse** method for this family: it ranks every ConvRot-eligible layer by its
measured **trajectory impact** and returns the most sensitive layers from ConvRot INT8 to their
original bf16/fp16 dtype. It does not build a W4A8 pack; the output is the same ConvRot INT8
layout (protected layers in their original dtype, the rest `int8_tensorwise` with the ConvRot
stamp).

**For anime-style checkpoints this reverse path is recommended, reverting a larger number of layers to fp16 than for a realistic-photo checkpoint** (increase `K` in `gen_reverse_int8.py` or `--keep_sensitive K`).

**The ranking (`moss/diag_impact_v2.py`).** One candidate layer at a time is replaced by the
runtime W8A8 ConvRot INT8 operator - the layer's actual forward (`torch.ops.comfy_kitchen.int8_linear`
with the rotated per-channel INT8 weight and the per-group activation INT8 path) - with every other
layer left at the FP16/bf16 base, and the production sampler (`comfy.sample.sample`, same protocol
as `benchmark/moss_int8_traj_compare.py`) records the per-step latent drift. The score is the mean
relative MSE over the steps. The impact value is not a static weight error: it measures how that
layer's INT8 error propagates through the whole network and the sampling trajectory (inter-layer
interaction). Ascending = the layer survives INT8; descending = the most sensitive layers.

```bash
python "moss/diag_impact_v2.py" "<path-to-unet>/<moss>.safetensors" --clip_path "<path-to-qwen3.5-9b-pack>" --comfy_path "<path-to-ComfyUI>"
```

The json goes to `impact/impact_<stem>.json` when the optional `out` argument is omitted.
Defaults: 25 steps, seed 42 (`--seed 42,1337` averages several seeds), 1024×1024, cfg 1.0,
euler / simple, groupsize 256, `--act_dtype bf16`, `--perturbation w8a8`. `--artifact <pack>` narrows
the candidate list to the layers a pack converted; `--protect_list <json|txt>` excludes layers from
measurement. `--perturbation weight_only` is the old weight-only injection kept for comparison; leave
it at the `w8a8` default for v1.2 packs (the json records `"perturbation": "w8a8"`). The MOSS-Image
signature is verified first (fatal if missing).

**The reverse (`moss/gen_reverse_int8.py`).** Start from the complete all-INT8 ConvRot pack and
revert the **K highest-impact layers** (impact sorted descending = most sensitive first) back to
bf16/fp16:

```bash
python "moss/gen_reverse_int8.py" 30 "<moss>_hswq_convrot_int8_s30.safetensors" "<path-to-unet>/<moss>_convrot_int8_all.safetensors" "impact/impact_<stem>.json" --fp16 "<path-to-unet>/<moss>.safetensors" --out-dir "<path-to-unet>"
```

`--fp16` is the original base checkpoint and is required: the reverted layers take their original
weight from it (original dtype, bf16 or fp16), their `.weight_scale` and `.comfy_quant` are
removed, the layer is dropped from `_quantization_metadata.layers`, and a `.bias` carried by the
base is restored with the weight (this also undoes a Card 1 bias delta on a reverted layer). Every
other layer keeps the source pack's int8 weight, scale and stamp unchanged. The builder reads only
the `impacts` map of the json.

**The all-INT8 pack (`moss/hswq_convrot_int8_moss_v1.2.py`).** With `--keep_sensitive 0` (default)
the v1.2 converter writes the complete all-INT8 ConvRot pack the reverse reads:

```bash
python "moss/hswq_convrot_int8_moss_v1.2.py" --model "<path-to-unet>/<moss>.safetensors" --output "<path-to-unet>/<moss>_convrot_int8_all.safetensors"
```

**One-pass form.** The same protection can be produced directly by the v1.2 converter with
`--impact <impact.json>` and `--keep_sensitive K`: after the ConvRot INT8 pass it reverts the top K
highest-impact layers to their original dtype:

```bash
python "moss/hswq_convrot_int8_moss_v1.2.py" --model "<path-to-unet>/<moss>.safetensors" --output "<path-to-unet>/<moss>_hswq_convrot_int8_s30.safetensors" --impact "impact/impact_<stem>.json" --keep_sensitive 30
```

`--keep_sensitive K` without `--impact` is an error in v1.2 (the ranking source is the diag json;
the DualMonitor × HistMSE composite ranking is the v1.0 path). The impact json must come from
`moss/diag_impact_v2.py`; a json whose `perturbation` is not `w8a8` prints a `WARN` and is not a
v1.2 result. `--bias_correction` (Card 1) and `--calib_file` / `--clip_path` / `--comfy_path` remain
available on the v1.2 converter for calibration; DualMonitor then runs for Card 1 only. When the
all-INT8 source pack has been bias-corrected, a layer reverted by `gen_reverse_int8.py` gets its
original bias back with the weight.

`K` is a per-checkpoint search value; an HSWQ v1.2 pack carries **185 − min(K, 185)** INT8
layers. Gate the output with the 25-seed trajectory comparison before publishing it.

---

## ComfyUI

Load the ConvRot INT8 output with the **standard ComfyUI loader** (`Load Diffusion Model`); the `int8_tensorwise` stamp with the ConvRot marker is read by ComfyUI's mixed-precision ops. The text encoder pack loads on the stock CLIP path (`CLIPType.MOSS_IMAGE`).

## Native ConvRot INT8 Quantization via ComfyUI (Node)

Native ConvRot INT8 quantization is available in ComfyUI through the custom node **`Native ConvRot INT8 Quantize`** (`comfyui_nodes/`). Select `model_type = "MOSS-Image"`.

<p align="left">
  <img src="../png/moss_native_convrot_int8.png" alt="ComfyUI Native ConvRot INT8 Quantize Workflow for MOSS-Image" width="600">
</p>

The node applies the same rule as `moss/native_convert_int8_moss.py`: the checkpoint must carry the `shared_block_modulation.weight` + `layers.0.proj.ffn_up_gate.weight` signature (otherwise the node refuses it), no structure blacklist is used, and only diffusion-scope float matmul weights are packed. Text-encoder / conditioner / VAE tensors outside the diffusion scope keep their original dtype. MOSS-Image has no embedded VAE, so the text encoder (Qwen3.5-9B) is supplied separately.

### Installation

Copy or link the repository into `ComfyUI/custom_nodes/`:

```bash
cd custom_nodes
git clone https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization.git
```

### Sample Workflow

A generic workflow JSON is provided in the repository:

- **[`sample workflow/native convrot int8.json`](../sample%20workflow/native%20convrot%20int8.json)**

Load this file into ComfyUI, then set the quantizer node's `model_type` to `"MOSS-Image"`. The PNG above shows the complete MOSS-Image graph.

### Node Workflow & Usage

1. **Load Model:** Connect the `MODEL` output from `UNetLoader` (or `Load Diffusion Model`) to the `model` input of the **`Native ConvRot INT8 Quantize`** node.
2. **Connect CLIP:** Connect `CLIP` from `CLIPLoader` with the Qwen3.5-9B text encoder pack (`CLIPType` `MOSS_IMAGE`) to the `clip` input.
3. **Optional VAE:** the optional `vae` input is not read; the node's benchmark compares latents only.
4. **Configure Parameters:**
   - **`model_type`**: Select **`"MOSS-Image"`**.
   - **`benchmark_prompt`**: Prompt text used during the automated benchmark (multiline text).
   - **`output_path`**: Destination `.safetensors` path. If left empty, the node saves into the ComfyUI output directory with a timestamped filename.
   - **`group_size`**: Preferred ConvRot Hadamard group size (default `256`, must be a power of 4).
   - **`convrot`**: Enable FULL ConvRot online Hadamard rotation (default `True`).
   - **`per_channel_int8`**: Channelwise amax/scale fallback for non-ConvRot layers (default `True`).
   - **`benchmark_attention`**: not used for MOSS-Image (the benchmark runs as a subprocess of `benchmark/moss_int8_traj_compare.py` with the script's default attention).
   - **`run_benchmark`**: Run the deterministic latent trajectory comparison after saving (default `True`).
   - **`moss_clip_path`** (optional): Path to the Qwen3.5-9B text-encoder pack that the trajectory bench loads. The node reads the loaded CLIP's own path from the loader, so this field is only a fallback for loaders that do not expose it.
5. **Execute Queue:** Queue the prompt. The node checks the MOSS-Image signature, extracts diffusion weights directly from memory, keeps non-diffusion tensors in their original dtype, packs eligible DiT Linear and Conv2d weights with ConvRot INT8, saves the checkpoint with `_quantization_metadata`, and prints the conversion progress to the console (every 25 tensors). With `run_benchmark` enabled it then runs `benchmark/moss_int8_traj_compare.py` as a subprocess with the protocol above, prints that command line, streams the bench output to the console unchanged, and returns the same output in the node result.
