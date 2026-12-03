# How to quantize MOSS-Image

Use **native ConvRot INT8** via CLI (`moss/native_convert_int8_moss.py`).

The post-convert fidelity benchmark is **latent-space trajectory divergence** (per-step cosine + bifurcation detection) with the deterministic 25-seed set, which is a stronger measure than decoded SSIM for quantization accuracy.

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
