# How to quantize Qwen Image - Hybrid ConvRot W4A8 (Reverse Method)

> **Prerequisite**: the complete **ConvRot INT8** DiT built with
> `Qwen_Image/native_convert_int8_convrot_qwen.py`, as in
> [How to quantize Qwen Image.md](How%20to%20quantize%20Qwen%20Image.md).
> This document is the next stage: turn that INT8 pack into a **hybrid ConvRot W4A8** pack
> with the reverse method and validate it with the deterministic 25-seed latent-trajectory
> comparison.
>
> **Hardware**: a CUDA GPU with **48 GB or more VRAM** is recommended. The reference DiT is
> 38.05 GiB in bfloat16. Disk: keep room for the fp16 source, the INT8 pack and the hybrid pack
> together (38.05 GiB + 20.46 GB for the INT8 pack, and about the same as the INT8 pack for the
> hybrid on the reference checkpoint).

The reverse method starts from the complete ConvRot INT8 model (error already near zero) and
moves the **lowest-impact layers first** into ConvRot W4A8. Conventional "protect the important
layers" selection ignores inter-layer interaction; the reverse method stays in the low-error
regime where per-layer ranking is valid, so a single-layer impact ranking can be trusted.

A hybrid file therefore holds three layer kinds:

| Layer kind | Format | Which layers |
|---|---|---|
| W4A8 | `asym_w4a8_int8` (4-bit codes, INT8 activations) | the k lowest-impact layers of the ranking (r600 = 600 layers) |
| ConvRot INT8 protect | `int8_tensorwise` + `convrot` | the remaining converted layers |
| Boundary layers | `int8_tensorwise` + `convrot` (INT8 in the pack, never re-encoded to 4 bits) | the six shape-critical tensors |
| Source dtype | source dtype, untouched | every 1D tensor |

Measured on the reference checkpoint (`1,934` tensors in the DiT): the INT8 base carries
**846** ConvRot layers, **845** at `convrot_groupsize` 256 and `img_in` at 64 (its K is 64).
The impact ranking and the converter both treat **840** of them as eligible, because these six
2D tensors are never re-encoded to 4 bits. In the pack they are **ConvRot INT8**, not base
dtype: the Stage 1 INT8 conversion already quantized them, and the measured reference INT8
pack carries `img_in` as `int8_tensorwise` with `convrot_groupsize` 64 and `norm_out.linear`,
`proj_out`, `time_text_embed.*` and `txt_in` as `int8_tensorwise` with
`convrot_groupsize` 256:

| Kept tensor | Shape |
|---|---|
| `img_in` | `[3072, 64]` |
| `txt_in` | `[3072, 3584]` |
| `time_text_embed.timestep_embedder.linear_1` | `[3072, 256]` |
| `time_text_embed.timestep_embedder.linear_2` | `[3072, 3072]` |
| `norm_out.linear` | `[6144, 3072]` |
| `proj_out` | `[64, 3072]` |

`img_in` and `proj_out` carry the patch width (64) that ComfyUI's Qwen-Image detector reads from
the weight; a 4-bit nibble pack stores `K/2`, so those two can never be W4A8. `txt_in` maps the
text-encoder width, and `time_text_embed` / `norm_out` are the timestep and output boundaries.

## W4A8 pack layout (what the runtime reads)

| Key | dtype | Shape | Meaning |
|---|---|---|---|
| `<layer>.weight` | int8 | `[N, K/2]` | nibble-packed 4-bit codes, low nibble = even column |
| `<layer>.weight_s_rel` | fp8_e4m3 | `[N, K/16]` | per-group (16) scale |
| `<layer>.weight_s_channel` | float32 | `[N]` | per-out-channel scale |
| `<layer>.weight_codebook` | float32 | `[16]` | Lloyd-Max table |
| `<layer>.comfy_quant` | uint8 | JSON | `{"format":"asym_w4a8_int8","group_size":16,"convrot_groupsize":256}` |

ComfyUI core already decodes this format (`comfy/ops.py`, grouped-int8 branch), so the pack
loads without a dedicated loader. Verified on a one-layer conversion: the converted layer emits
`weight_s_rel` / `weight_s_channel` / `weight_codebook`, drops `weight_scale`, and the
`_quantization_metadata` still lists all 846 INT8 layers with only the converted one re-stamped.

## Step 1 - Per-layer impact ranking

```bash
python "Qwen_Image/diag_impact.py" \
  "<path-to-unet>/<qwen_image>.safetensors" \
  "impact/impact_<stem>.json" \
  --clip_path "<path-to-clip>/<qwen2.5-vl-7b>.safetensors" \
  --comfy_path "<path-to-ComfyUI>" \
  --steps 25 \
  --seed 42 \
  --width 1024 \
  --height 1024
```

- Measures each eligible layer by replacing only that layer's weight with its ConvRot INT8
  reconstruction and replaying the whole sampling trajectory: a **trajectory** error, not a
  single-forward error.
- One text encoder is enough (`--clip_path`, auto-detected CLIP type). A short prompt encodes to
  `(1, 19, 3584)` on the reference encoder.
- Boundary layers are excluded (the 840-layer pool above); `--limit N` measures only N layers and
  is for smoke tests, not for a ranking.
- One pristine trajectory plus one trajectory per measured layer; the run is long by design.
- The JSON is checkpoint-specific - never reuse another model's impact file.

## Step 2 - Convert the k lowest-impact layers to W4A8

`k` counts the lowest-impact layers moved to W4A8. `k` equal to the ranked set converts every
eligible layer; nothing outside the ranking is touched. `k` is checkpoint-specific and there is
no pre-measured value in this document: the pool is **840** layers on the reference checkpoint,
and the decision comes from the Step 3 gate. Search sequentially, one process at a time: raise k
until the gate fails, then keep the largest k that still passes.

```bash
python "Qwen_Image/gen_reverse_w4a8.py" <k> \
  "<qwen_image>_hybrid_w<k>_convrot_w4a8.safetensors" \
  "<path-to-unet>/<qwen_image>_native_convrot_int8.safetensors" \
  "impact/impact_<stem>.json" \
  --out-dir "<path-to-output-dir>"
```

- Positional arguments: `k`, output file name, INT8 pack, impact JSON.
- `--out-dir` must already exist; the writer creates its temp file inside it.
- Layers whose `comfy_quant` is not ConvRot INT8 with `convrot_groupsize` 256 are skipped
  automatically - on the reference pack that is `img_in` (group 64).
- Source weights are rotated and the W4A8 packer rotates internally, so the converter
  un-rotates first. A double rotation yields noise, not a small error.

## Step 2b - Card 1 bias correction (optional)

A 4-bit weight carries a systematic error, and a Linear layer turns that error into a constant
offset in its output. Card 1 folds the offset back into the layer bias:

```
bias += -(W_q - W) @ E[x]
```

`W_q` is the quantised weight, `W` the original weight, `E[x]` the per-input-channel mean of that
layer's input. The pack stores `bias - delta`; the runtime adds no extra work.

The delta has to be measured against the **FP16 weight**, not the INT8 dequant: the reverse
converter starts from the INT8 pack, so an INT8-based reference covers only the INT8 -> W4A8
step and under-corrects the pack. Passing `--fp16` makes the converter read the original weight
and bias from that file instead.

`--bias_correction` runs a calibration: the DiT is loaded through ComfyUI, the Qwen text encoder
builds the calib contexts, and a DualMonitor records the per-layer `E[x]` over
`--num_calib_samples` x `--num_inference_steps` forwards. There is no DualMonitor-less path, so
`--calib_file`, `--clip_path` and `--comfy_path` are all required.

```bash
python "Qwen_Image/gen_reverse_w4a8.py" <k> \
  "<qwen_image>_hybrid_w<k>_convrot_w4a8_bc.safetensors" \
  "<path-to-unet>/<qwen_image>_native_convrot_int8.safetensors" \
  "impact/impact_<stem>.json" \
  --bias_correction \
  --fp16 "<path-to-unet>/<qwen_image>.safetensors" \
  --calib_file "sample/calibration_prompts_128.txt" \
  --clip_path "<path-to-clip>/<qwen2.5-vl-7b>.safetensors" \
  --comfy_path "<path-to-ComfyUI>" \
  --num_calib_samples 32 \
  --num_inference_steps 25 \
  --out-dir "<path-to-output-dir>"
```

- **The INT8 pack must stay un-corrected.** If the Stage 1 pack already carries a bias
  correction, the lifted layers would carry both deltas. The native Stage 1 converter writes no
  bias correction, so its pack is the right input.
- Only the layers lifted to W4A8 are touched. The layers that stay ConvRot INT8 keep their bias
  byte for byte.
- Calibration recipe: `--num_calib_samples 32` x `--num_inference_steps 25`, `--latent_size 32`
  (all three are the script defaults). The calibration latent is five-dimensional
  `[1, 16, 1, 32, 32]` because the Qwen DiT's `process_img` expects `[B, C, T, H, W]`.
- Compare ON and OFF with the same benchmark from Step 3 and report the two means together; a
  single run of one setting is not a comparison.

## Step 3 - Trajectory validation (deterministic 25 seeds)

```bash
python benchmark/qwen_image_w4a8_traj_compare.py \
  --fp16 "<path-to-unet>/<qwen_image>.safetensors" \
  --w4a8 "<path-to-unet>/<qwen_image>_hybrid_w<k>_convrot_w4a8.safetensors" \
  --clip_path "<path-to-clip>/<qwen2.5-vl-7b>.safetensors" \
  --comfy_path "<path-to-ComfyUI>" \
  --steps 25 \
  --cfg 2.5
```

- The quantized-side flag is `--w4a8` (alias `--quant`).
- `--seeds` defaults to the repository's fixed 25-seed set; do not substitute another list.
- **Pass `--cfg 2.5` explicitly.** This benchmark's own default is `1.0`, while the INT8
  benchmark and the impact ranking use `2.5`; an explicit `--cfg 2.5` keeps the ranking and the
  gate on the same sampling contract.
- Same seed means identical initial noise for both models.
- Verdicts: `same-image` (final cosine >= 0.98), `bifurcated` (one step drops > 0.05 = a
  different picture, not degradation), `drifted` (small acceptable divergence).
- Acceptance: **mean final cosine >= 0.95 with 0/25 bifurcated**, and the hybrid must not fall
  below the INT8 base measured on the same checkpoint with the same command. Numbers are
  checkpoint-specific; record them per model and do not carry them over.

## Step 4 - What a W4A8 pack costs and buys

- A 4-bit layer stores `N*K/2` int8 bytes plus `N*K/16` fp8 group scales, `N` fp32 channel
  scales and a 16-entry codebook; ConvRot INT8 protect layers keep one byte per weight.
- The six shape-critical tensors above are never re-encoded to 4 bits. In the pack they stay
  **ConvRot INT8**, not base dtype. Packing `img_in` / `proj_out` would halve the patch width
  ComfyUI's Qwen-Image detector reads, and `txt_in` would halve the text width.
- Size and fidelity are reported together. A smaller pack that fails the trajectory gate is not
  a result; a bigger pack that buys a few 1e-4 of cosine is not one either.

## Step 5 - ComfyUI deployment

1. Put the hybrid file in `ComfyUI/models/diffusion_models/` (or `models/unet/`).
2. Load it with **Load Diffusion Model** (or **UNetLoader**): ComfyUI core reads
   `asym_w4a8_int8` and runs the INT8-activation GEMM.
3. Text encoder and VAE stay separate files: **CLIPLoader** with the Qwen2.5-VL pack (type
   `qwen_image`) and **VAELoader** with the Qwen-Image VAE.
4. **LoRA**: ComfyUI core has no float path for a 4-bit packed weight, and 16 code levels round
   a LoRA delta away. Apply LoRA at fp16 and quantize the result, or do not expect the delta to
   reach a W4A8 pack.
