"""ComfyUI node: quantize a loaded Z Image (NextDiT) UNet to native ConvRot INT8.

.model_type dropdown: Z Image / Qwen Image Edit / Krea2 / SDXL / SD1.5.
SDXL follows sdxl/native_convert_int8_sdxl.py exactly:
  ConvRot (Linear+Conv2d) + per-channel pack for BOTH 2D and 4D
  (quantize_int8_channelwise == script pack_channelwise; the amax clamp in
  the script is an identity because amax is the per-channel max abs).
  Benchmark: integrated in-node traj bench, 25 deterministic seeds
  (42,137,849,...,4195820371), steps=25, cfg=7.0, dpmpp_2m/karras, 1024x1024,
  4-channel latent (fix_empty_latent_channels normalizes).

Connects to the standard UNet loader's MODEL output (no file-path input).
Extracts the diffusion-model weights in-memory, quantizes them with the same
algorithm as ``Z_Image/native_convert_int8_convrot_zi.py``, and saves a checkpoint the
standard ComfyUI loader reads back.

The built-in benchmark supports a ``benchmark_attention`` selector (sdpa/sage2).
``sage2`` patches ONLY the quantized-model branch with SageAttention2
(INT8 QK + FP8 PV, sm120 auto path); the FP16 baseline always stays on baseline
ComfyUI attention so the comparison remains apples-to-apples.

Output layout:
    model.diffusion_model.<layer>.weight          int8
    model.diffusion_model.<layer>.weight_scale    float32
    model.diffusion_model.<layer>.comfy_quant     uint8 JSON
    _quantization_metadata                        {"format_version":"1.0","layers":{...}}

The ConvRot INT8 kernel (Hadamard, rotation, per-tensor / row-wise /
per-channel packing) lives in this file: the node has no dependency on any
other script in the repository.
"""
from __future__ import annotations

import datetime
import importlib.util
import json
import math
import os
import random
import sys
import time

import torch

_N8 = None


_DEFAULT_GROUPSIZE = 256
_HADAMARD_CACHE: dict[tuple[int, str, object], object] = {}


def build_hadamard(
    size: int,
    device: str = "cpu",
    dtype=None,
):
    """Normalized regular Hadamard (power-of-4), same as comfy_kitchen ConvRot."""
    if dtype is None:
        dtype = torch.float32
    cache_key = (size, str(device), dtype)
    if cache_key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[cache_key]
    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype, device=device,
    )
    h_matrix = h4
    current_size = 4
    while current_size < size:
        h_matrix = torch.kron(h_matrix, h4)
        current_size *= 4
    h_matrix = h_matrix / (size ** 0.5)
    _HADAMARD_CACHE[cache_key] = h_matrix
    return h_matrix


def convrot_group_size_for_features(n: int, preferred: int = _DEFAULT_GROUPSIZE):
    """Largest power-of-4 group size <= preferred that divides n (or None)."""
    if n < 4:
        return None
    gs = preferred
    while gs >= 4:
        if n % gs == 0 and math.log(gs, 4) % 1 == 0:
            return gs
        gs //= 4
    return None


def rotate_weight(weight, h_matrix, group_size: int):
    """Offline Linear: W_rot = W @ H^T (group-wise), same as comfy_kitchen."""
    out_features, in_features = weight.shape
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features {in_features} not divisible by group_size {group_size}"
        )
    group_count = in_features // group_size
    weight_grouped = weight.view(out_features, group_count, group_size)
    return torch.matmul(
        weight_grouped, h_matrix.T.to(dtype=weight.dtype, device=weight.device)
    ).reshape(weight.shape)


def rotate_weight_conv2d(weight, h_matrix, group_size: int):
    """Offline Conv2d: rotate along in_channels. weight (O, I, kH, kW)."""
    if weight.ndim != 4:
        raise ValueError(f"Conv2d weight must be 4D, got ndim={weight.ndim}")
    out_c, in_c, k_h, k_w = weight.shape
    flat = weight.permute(0, 2, 3, 1).contiguous().view(-1, in_c)
    flat_rot = rotate_weight(flat, h_matrix, group_size)
    return flat_rot.view(out_c, k_h, k_w, in_c).permute(0, 3, 1, 2).contiguous()


def quantize_int8_tensorwise(w):
    """Tensorwise INT8: scalar weight_scale (plain ComfyUI int8_tensorwise)."""
    amax = max(w.abs().max().item(), 1e-6)
    scale = torch.tensor(amax / 127.0, dtype=torch.float32)
    q = (w / scale.item()).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def quantize_int8_rowwise(w):
    """Per-output-channel INT8 for Linear: weight_scale [out, 1]."""
    abs_max = w.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-30)
    scale = abs_max / 127.0
    q = (w / scale.to(dtype=w.dtype)).round().clamp(-127, 127).to(torch.int8)
    return q, scale.to(dtype=torch.float32)


def quantize_int8_channelwise(w):
    """Per-out-channel INT8 for Linear/Conv2d (broadcast-safe scale shape)."""
    reduce_dims = tuple(range(1, w.dim()))
    amax = torch.clamp(w.abs().amax(dim=reduce_dims).reshape(-1), min=1e-6)
    scale = amax / 127.0
    if w.dim() == 4:
        scale_view = scale.view(-1, 1, 1, 1)
    elif w.dim() == 2:
        scale_view = scale.view(-1, 1)
    else:
        raise ValueError(f"unsupported weight ndim={w.dim()} for channelwise INT8")
    q = (w / scale_view.to(dtype=w.dtype)).round().clamp(-127, 127).to(torch.int8)
    return q, scale_view.to(dtype=torch.float32)


def encode_comfy_quant(config: dict):
    """Compact JSON bytes, same encoding as ComfyUI and the converters."""
    return torch.tensor(
        list(json.dumps(config, separators=(",", ":")).encode("utf-8")),
        dtype=torch.uint8,
    )


def is_float_matmul_weight(key: str, tensor) -> bool:
    """2D or higher float .weight tensors are the pack candidates."""
    if not key.endswith(".weight"):
        return False
    if tensor.ndim < 2:
        return False
    return tensor.dtype in (torch.float16, torch.float32, torch.bfloat16)


_K2_N8 = None


def _load_krea2_native_int8():
    """Import Krea2/native_convert_int8_krea2.py once."""
    global _K2_N8
    if _K2_N8 is not None:
        return _K2_N8

    root = _default_repo_root()
    candidates = [
        os.path.join(root, "Krea2", "native_convert_int8_krea2.py"),
        os.path.join(root, "native_convert_int8_krea2.py"),
    ]
    path = next((c for c in candidates if os.path.isfile(c)), None)
    if path is None:
        raise FileNotFoundError(
            f"Krea2 native convert helpers not found in: {candidates}. The node package "
            "must live inside the Hybrid-Sensitivity-Weighted-Quantization clone."
        )

    try:
        spec = importlib.util.spec_from_file_location("krea2_native_int8", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["krea2_native_int8"] = mod
        assert spec.loader is not None
        spec.loader.exec_module(mod)
    except ImportError as e:
        raise ImportError(
            f"Failed to import {path}: {e}. "
            "The helpers need torch, safetensors and tqdm in the ComfyUI env."
        )
    _K2_N8 = mod
    return mod


def _is_power_of_4(n: int) -> bool:
    return n >= 4 and (n & (n - 1)) == 0 and math.log(n, 4) % 1 == 0


def _default_repo_root() -> str:
    """Repository root: the parent of the comfyui_nodes package directory."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _clip_source_path(clip) -> str:
    """The CLIP file the graph loaded, taken from the loader's cached init args."""
    patcher = getattr(clip, "patcher", None)
    init = getattr(patcher, "cached_patcher_init", None)
    if not init:
        return ""
    try:
        args = init[1]
    except Exception:
        return ""
    if not args:
        return ""
    first = args[0]
    if isinstance(first, (list, tuple)):
        return str(first[0]) if first else ""
    if isinstance(first, str):
        return first
    return ""


def _output_dir() -> str:
    try:
        import folder_paths

        return folder_paths.get_output_directory()
    except Exception:
        return os.getcwd()



def _extract_model_state_dict(model):
    """Return diffusion weights (CPU float) with 'model.diffusion_model.' prefix.

    Handles both the standard BaseModel wrapper (model.model.diffusion_model)
    and loaders that put the raw diffusion model directly in model.model.
    """
    inner = getattr(model, "model", None)
    if inner is None:
        raise ValueError(
            "model input has no inner model; connect a UNet / checkpoint "
            "loader MODEL output."
        )
    diffusion = getattr(inner, "diffusion_model", None)
    if diffusion is None:
        diffusion = inner
    if not hasattr(diffusion, "state_dict"):
        raise ValueError("cannot locate the diffusion model in the MODEL input")

    out = {}
    for k, v in diffusion.state_dict().items():
        if k.startswith("model.diffusion_model."):
            clean_k = k
        elif k.startswith("diffusion_model."):
            clean_k = "model." + k
        else:
            clean_k = "model.diffusion_model." + k
        out[clean_k] = v.detach().cpu()
    return out


_QWEN_EDIT_BLACKLIST = (
    "img_in",
    "txt_in",
    "time_text_embed",
    "norm_out",
    "proj_out",
)


def _is_qwen_blacklisted(key: str) -> bool:
    return any(marker in key for marker in _QWEN_EDIT_BLACKLIST)


# Krea2 SingleStreamDiT: only the layers whose quantization causes empty/black
# latent output (entry/exit boundaries + adaptive modulation) stay in original
# precision. 1D norm / bias tensors are never packed, so they need no marker.
_KREA2_BLACKLIST = (
    "first.",
    "last.",
    "mod.",
)


def _is_krea2_blacklisted(key: str) -> bool:
    return any(marker in key for marker in _KREA2_BLACKLIST)


# MOSS-Image: no structure blacklist in its own converter
# (moss/native_convert_int8_moss.py). What stays in the original precision is
# anything outside the diffusion scope: the text encoder / conditioner / VAE
# tensors, which share the file with the DiT. Same marker set as that converter.
_MOSS_NON_DIFFUSION_MARKERS = (
    "conditioner.",
    "cond_stage_model.",
    "text_encoders.",
    "text_encoder.",
    "text_encoder_2.",
    "text_encoder_3.",
    "text_model.",
    "text_projection",
    "logit_scale",
    "clip_l.",
    "clip_g.",
    "t5xxl.",
    "first_stage_model.",
    "vae.",
)


def _is_moss_non_diffusion(key: str) -> bool:
    return any(marker in key for marker in _MOSS_NON_DIFFUSION_MARKERS)


def check_moss_signature(sd) -> str:
    """Refuse anything that is not a MOSS-Image checkpoint.

    Mirrors moss/native_convert_int8_moss.py and comfy.model_detection: the pair
    shared_block_modulation.weight + layers.0.proj.ffn_up_gate.weight identifies
    the moss_image family. Packing a different architecture under this label
    would write metadata no loader can read, so the check is fatal.
    """
    for prefix in ("model.diffusion_model.", "diffusion_model.", ""):
        if f"{prefix}shared_block_modulation.weight" in sd:
            if f"{prefix}layers.0.proj.ffn_up_gate.weight" not in sd:
                raise ValueError(
                    "MOSS-Image signature incomplete: shared_block_modulation is "
                    f"present but {prefix}layers.0.proj.ffn_up_gate.weight is missing"
                )
            return prefix
    raise ValueError(
        "Not a MOSS-Image checkpoint: shared_block_modulation.weight is missing "
        "(checked model.diffusion_model. / diffusion_model. / root)"
    )


def _quantize_state_dict_krea2(
    sd,
    group_size,
    enable_convrot,
    per_channel_int8,
    k2,
):
    """In-memory ConvRot INT8 packing for Krea2 DiT using Krea2/native_convert_int8_krea2.py."""
    import torch

    new_sd = {}
    meta_layers = {}
    n_linear = n_conv2d = n_plain = n_kept = 0

    prefix = ""
    for p in ("model.diffusion_model.", "diffusion_model.", ""):
        if any(k.startswith(p) and "txtfusion.projector.weight" in k for k in sd):
            prefix = p
            break

    for key, tensor in sd.items():
        if _is_krea2_blacklisted(key) or k2._is_non_diffusion_key(key):
            new_sd[key] = tensor
            n_kept += 1
            continue

        under_prefix = (not prefix) or key.startswith(prefix)

        # fp32 layers are precision-critical — keep as float32, never quantize.
        if (
            under_prefix
            and key.endswith(".weight")
            and tensor.ndim in (2, 4)
            and tensor.dtype == torch.float32
        ):
            new_sd[key] = tensor
            n_kept += 1
            continue

        is_dit_weight = (
            under_prefix
            and key.endswith(".weight")
            and tensor.ndim in (2, 4)
            and tensor.dtype in (torch.float16, torch.bfloat16)
        )

        if not is_dit_weight:
            new_sd[key] = tensor
            n_kept += 1
            continue

        w_fp = tensor.float()
        module_key = key[: -len(".weight")]
        used_gs = None
        if enable_convrot:
            used_gs = k2.convrot_group_size_for_features(int(w_fp.shape[1]), group_size)

        if used_gs is not None and tensor.ndim == 2:
            h_matrix = k2.build_hadamard(used_gs, device="cpu", dtype=torch.float32)
            w_fp = k2.rotate_weight(w_fp, h_matrix, used_gs)
            q, scale = k2.pack_channelwise(w_fp)
            quant_config = {
                "format": "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": int(used_gs),
            }
            n_linear += 1
        elif used_gs is not None and tensor.ndim == 4:
            h_matrix = k2.build_hadamard(used_gs, device="cpu", dtype=torch.float32)
            w_fp = k2.rotate_weight_conv2d(w_fp, h_matrix, used_gs)
            q, scale = k2.pack_channelwise(w_fp)
            quant_config = {
                "format": "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": int(used_gs),
            }
            n_conv2d += 1
        elif per_channel_int8:
            q, scale = k2.pack_channelwise(w_fp)
            quant_config = {"format": "int8_tensorwise"}
            n_plain += 1
        else:
            q, scale = k2.pack_tensorwise(w_fp)
            quant_config = {"format": "int8_tensorwise"}
            n_plain += 1

        new_sd[key] = q
        new_sd[f"{module_key}.weight_scale"] = scale
        new_sd[f"{module_key}.comfy_quant"] = k2._encode_comfy_quant(quant_config)
        meta_layers[k2._meta_base_key(module_key)] = dict(quant_config)

    return new_sd, meta_layers, {
        "linear": n_linear,
        "conv2d": n_conv2d,
        "plain": n_plain,
        "kept": n_kept,
    }


def _quantize_state_dict(
    sd,
    group_size,
    enable_convrot,
    per_channel_int8,
    model_type: str = "Z Image",
    k2=None,
):
    """In-memory ConvRot INT8 packing (supports Z Image, Qwen Image Edit, Krea2, SDXL, SD1.5, MOSS-Image)."""
    if model_type == "Krea2":
        if k2 is None:
            k2 = _load_krea2_native_int8()
        return _quantize_state_dict_krea2(
            sd, group_size, enable_convrot, per_channel_int8, k2
        )

    new_sd = {}
    meta_layers = {}
    n_linear = n_conv2d = n_plain = n_kept = 0
    is_sdxl = model_type == "SDXL"
    is_sd15 = model_type == "SD1.5"
    moss = model_type == "MOSS-Image"
    moss_total = len(sd) if moss else 0
    moss_t0 = 0.0
    if model_type == "MOSS-Image":
        # Same rule as MOSS-Image's own converter (moss/native_convert_int8_moss.py):
        # the family is identified by the shared_block_modulation.weight +
        # layers.0.proj.ffn_up_gate.weight pair, no structure blacklist, and only
        # diffusion-scope float matmul weights are packed. A checkpoint that fails
        # the signature is refused instead of being packed blindly.
        check_moss_signature(sd)
        moss_t0 = time.time()
        print(
            f"[MOSS-Image] native ConvRot INT8 start: tensors={moss_total} "
            f"convrot={bool(enable_convrot)} group_size={group_size} "
            f"per_channel_int8={bool(per_channel_int8)}",
            flush=True,
        )

    moss_done = 0
    for key, tensor in sd.items():
        if moss:
            moss_done += 1
            if moss_done == 1 or moss_done % 25 == 0 or moss_done == moss_total:
                pct = (moss_done * 100) // max(moss_total, 1)
                print(
                    f"  [MOSS-Image] {moss_done}/{moss_total} tensors ({pct}%) "
                    f"packed={n_linear + n_conv2d + n_plain} kept={n_kept} "
                    f"elapsed={time.time() - moss_t0:.1f}s last={key}",
                    flush=True,
                )
        # Drop embedded VAE (first_stage_model.*) for SD1.5/SDXL to minimize file size
        if (is_sd15 or is_sdxl) and key.startswith("first_stage_model."):
            continue

        if model_type == "Qwen Image Edit" and _is_qwen_blacklisted(key):
            new_sd[key] = tensor
            n_kept += 1
            continue

        if model_type == "MOSS-Image" and _is_moss_non_diffusion(key):
            new_sd[key] = tensor
            n_kept += 1
            continue

        if not is_float_matmul_weight(key, tensor):
            new_sd[key] = tensor
            n_kept += 1
            continue

        w = tensor.float()
        module_key = key[: -len(".weight")]
        conf = {"format": "int8_tensorwise"}

        if enable_convrot and tensor.ndim == 2:
            gs = convrot_group_size_for_features(w.shape[1], group_size)
            if gs is not None:
                h = build_hadamard(gs, device="cpu")
                w = rotate_weight(w, h, gs)
                # SDXL and SD1.5 pack ConvRot Linear per-channel (pack_channelwise).
                q, scale = quantize_int8_channelwise(w) if (is_sdxl or is_sd15) else quantize_int8_rowwise(w)
                conf = {"format": "int8_tensorwise", "convrot": True,
                        "convrot_groupsize": int(gs)}
                n_linear += 1
            else:
                q, scale = _plain_pack(w, per_channel_int8)
                n_plain += 1
        elif enable_convrot and tensor.ndim == 4:
            gs = convrot_group_size_for_features(w.shape[1], group_size)
            if gs is not None:
                h = build_hadamard(gs, device="cpu")
                w = rotate_weight_conv2d(w, h, gs)
                q, scale = quantize_int8_channelwise(w)
                conf = {"format": "int8_tensorwise", "convrot": True,
                        "convrot_groupsize": int(gs)}
                n_conv2d += 1
            else:
                q, scale = _plain_pack(w, per_channel_int8)
                n_plain += 1
        else:
            q, scale = _plain_pack(w, per_channel_int8)
            n_plain += 1

        new_sd[key] = q
        new_sd[f"{module_key}.weight_scale"] = scale
        new_sd[f"{module_key}.comfy_quant"] = encode_comfy_quant(conf)
        meta_layers[module_key] = dict(conf)

    if moss:
        print(
            f"[MOSS-Image] native ConvRot INT8 done: linear={n_linear} "
            f"conv2d={n_conv2d} plain={n_plain} kept={n_kept} "
            f"tensors={moss_total} elapsed={time.time() - moss_t0:.1f}s",
            flush=True,
        )

    return new_sd, meta_layers, {
        "linear": n_linear,
        "conv2d": n_conv2d,
        "plain": n_plain,
        "kept": n_kept,
    }


def _plain_pack(w, per_channel_int8):
    if per_channel_int8:
        return quantize_int8_channelwise(w)
    return quantize_int8_tensorwise(w)


# ---------------------------------------------------------------------------
# SDXL CLIP FP16 protection rule (model-independent; measured across
# waiIllustrious / waiREALCN / animemix / bluePencil - risk metrics kurtosis /
# outlier_ratio identical). Protected Linear weights stay FP16; the rest of the
# CLIP is FULL ConvRot INT8. Keys are the pack-space names
# (conditioner.embedders.*).
# ---------------------------------------------------------------------------
import re as _re

_SDXL_CLIP_L_PROTECT_EXACT = (
    "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight",
    "conditioner.embedders.0.transformer.text_model.embeddings.position_embedding.weight",
    "conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.weight",
    "conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc2.weight",
)
_SDXL_CLIP_G_CPROJ_RE = _re.compile(
    r"^conditioner\.embedders\.1\.model\.transformer\.resblocks\.\d+\.mlp\.c_proj\.weight$"
)
_SDXL_CLIP_G_OUTPROJ_PROTECT = {
    "conditioner.embedders.1.model.transformer.resblocks.2.attn.out_proj.weight",
    "conditioner.embedders.1.model.transformer.resblocks.29.attn.out_proj.weight",
}


def _is_protected_sdxl_clip_weight(key: str) -> bool:
    """True if this SDXL CLIP weight must stay FP16 (rule-based protection set)."""
    if key in _SDXL_CLIP_L_PROTECT_EXACT:
        return True
    if key in _SDXL_CLIP_G_OUTPROJ_PROTECT:
        return True
    if _SDXL_CLIP_G_CPROJ_RE.match(key):
        return True
    return False



def _clip_internal_to_pack_key(k: str):
    """Map a CLIP.get_sd() internal key (clip_l. / clip_g.) to the pack-space
    name (conditioner.embedders.{0,1}), inverting SDXL.process_clip_state_dict.

    clip_l: clip_l.transformer.* -> conditioner.embedders.0.transformer.*  (plain)
    clip_g: clip_g.transformer.text_model.* -> conditioner.embedders.1.model.transformer.*
            (inverse of transformers_convert's text_model.encoder.layers -> resblocks)

    Returns None for keys that cannot be mapped.
    """
    if k.startswith("clip_l.transformer."):
        return "conditioner.embedders.0." + k[len("clip_l."):]
    if k == "clip_l.logit_scale":
        return "conditioner.embedders.0.logit_scale"
    if k.startswith("clip_g."):
        rest = k[len("clip_g."):]  # transformer.* or logit_scale or text_projection...
        # invert transformers_convert: transformer.text_model.encoder.layers.N.* -> transformer.resblocks.N.*
        m = _re.match(
            r"transformer\.text_model\.encoder\.layers\.(\d+)\.(layer_norm1|layer_norm2|mlp\.fc1|mlp\.fc2|self_attn\.out_proj)(\..*)?$",
            rest,
        )
        if m:
            idx, sub, suffix = m.group(1), m.group(2), m.group(3) or ""
            sub_map = {
                "layer_norm1": "ln_1",
                "layer_norm2": "ln_2",
                "mlp.fc1": "mlp.c_fc",
                "mlp.fc2": "mlp.c_proj",
                "self_attn.out_proj": "attn.out_proj",
            }
            return (
                f"conditioner.embedders.1.model.transformer.resblocks.{idx}.{sub_map[sub]}{suffix}"
            )
        # whole-model renames (with optional .weight / .bias suffix)
        for internal, pack in (
            ("transformer.text_model.embeddings.token_embedding", "token_embedding"),
            ("transformer.text_model.embeddings.position_embedding", "positional_embedding"),
            ("transformer.text_model.final_layer_norm", "ln_final"),
            ("transformer.text_projection", "text_projection"),
        ):
            if rest == internal or rest.startswith(internal + "."):
                return "conditioner.embedders.1.model." + pack + rest[len(internal):]
        if rest == "logit_scale":
            return "conditioner.embedders.1.model.logit_scale"
        return None
    return None


_BENCH_SAGE2_STATS = {
    "calls": 0, "sa2": 0, "fb_mask": 0, "fb_dim": 0, "err": 0,
    "t_sdpa_ms": 0.0, "t_sa2_ms": 0.0, "armed": False,
}


# Same 25 deterministic trajectory seeds as benchmark/sdxl_int8_traj_compare.py
# and sdxl/native_convert_int8_sdxl.py (_FIXED_SDXL_TRAJ_SEEDS).
_SDXL_TRAJ_SEEDS = (
    42, 137, 849, 2024, 7391, 18429, 53082, 149206, 382715, 826401,
    1938502, 4710928, 8391642, 15820493, 36192847, 71058294, 128491703,
    285039184, 491730285, 762019483, 938174026, 1409285713, 2683910547,
    3851729406, 4195820371,
)
# The Krea2 trajectory benchmark runs on this fixed seed set.
_KREA2_TRAJ_SEEDS = (
    "42,1337,2024,8888,12345,45678,98765,102030,246810,314159,555555,777777,849201,1048576,2847193,5928104,7182818,9999999,14285714,27182818,48151623,67391024,83910294,105829104,204858291"
)


def _arm_active_int8_conv_scope(fallback_ctx):
    """SD1.5 in-node bench only.

    A live ComfyUI process usually already has a comfy_quant_int8 wrapper
    installed on comfy.ops.mixed_precision_ops by the HSWQ loader custom node.
    That wrapper checks the _int8_quant_conv_tls of the module that DEFINES it,
    not the TLS of this bench copy, so opening the bench copy's
    _int8_quant_conv_scope() never injects the quantized Conv2d class (int8
    weights then load as fp16 -> NaN trajectories). Walk the wrapper chain and
    activate the TLS of whichever module installed the active wrapper; fall
    back to the bench copy's own scope when no wrapper marker is found.
    """
    try:
        import comfy.ops as _ops
    except ImportError:
        return fallback_ctx
    cur = getattr(_ops, "mixed_precision_ops", None)
    tls = None
    hops = 0
    while cur is not None and hops < 8:
        g = getattr(cur, "__globals__", None) or {}
        tls = g.get("_int8_quant_conv_tls", None)
        if tls is not None:
            break
        cur = getattr(cur, "_hswq_orig_mixed_precision_ops", None)
        hops += 1
    if tls is None:
        return fallback_ctx

    class _ActiveWrapperScope:
        def __enter__(self):
            self._prev = getattr(tls, "active", False)
            tls.active = True
            return None

        def __exit__(self, *args):
            tls.active = self._prev
            return False

    return _ActiveWrapperScope()


def _load_sd15_bench():
    """Load benchmark/sd1.5_int8_traj_compare.py dynamically via spec-from-path."""
    import importlib.util
    bench_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmark")
    path = os.path.join(bench_dir, "sd1.5_int8_traj_compare.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"SD1.5 bench script not found: {path}")
    spec = importlib.util.spec_from_file_location("sd15_int8_traj_compare", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec for {path}")
    mod = sys.modules.get("sd15_int8_traj_compare")
    if mod is None:
        mod = importlib.util.module_from_spec(spec)
        sys.modules["sd15_int8_traj_compare"] = mod
    spec.loader.exec_module(mod)
    return mod


def _apply_bench_sage2_attention() -> None:
    """Arm SageAttention2 for the benchmark's quantized-model run only.

    Layout handling is identical to benchmark/zi_traj_compare.py --attention sage2
    (validated 2026-09-10): ComfyUI attention_pytorch semantics with
    skip_reshape=True ([B,H,N,D] in) and transpose(1,2) BEFORE reshape to
    [B,N,H*D] on the way out. SDPA fallback for mask / head_dim > 256 /
    exceptions. Call AFTER the FP16 baseline and AFTER the quantized model is
    loaded; call _unset_bench_sage2_attention() to restore ComfyUI attention.
    """
    import time
    import torch

    from comfy.ldm.modules import attention as comfy_attention
    from sageattention import sageattn
    from torch.nn.functional import scaled_dot_product_attention as _sdpa

    def attention_sage2(q, k, v, heads, mask=None, attn_precision=None,
                        skip_reshape=False, skip_output_reshape=False, **kw):
        in_dtype = v.dtype
        if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
            q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)

        if skip_reshape:
            b, _, _, dim_head = q.shape
            qh, kh, vh = q, k, v
        else:
            b, n_q, _ = q.shape
            dim_head = q.shape[-1] // heads
            qh = q.view(b, n_q, heads, dim_head).transpose(1, 2)
            kh = k.view(b, k.shape[1], heads, dim_head).transpose(1, 2)
            vh = v.view(b, v.shape[1], heads, dim_head).transpose(1, 2)

        use_fallback = (mask is not None) or (dim_head > 256)
        _BENCH_SAGE2_STATS["calls"] += 1
        torch.cuda.synchronize()
        if use_fallback:
            if mask is not None:
                _BENCH_SAGE2_STATS["fb_mask"] += 1
            else:
                _BENCH_SAGE2_STATS["fb_dim"] += 1
            t0 = time.perf_counter()
            out = _sdpa(qh, kh, vh, attn_mask=mask, is_causal=False)
            torch.cuda.synchronize()
            _BENCH_SAGE2_STATS["t_sdpa_ms"] += (time.perf_counter() - t0) * 1000.0
        else:
            try:
                t0 = time.perf_counter()
                out = sageattn(qh, kh, vh, tensor_layout="HND", is_causal=False)
                torch.cuda.synchronize()
                _BENCH_SAGE2_STATS["t_sa2_ms"] += (time.perf_counter() - t0) * 1000.0
                _BENCH_SAGE2_STATS["sa2"] += 1
            except Exception as e:
                _BENCH_SAGE2_STATS["err"] += 1
                print(f"  [SAGE2] fallback ({type(e).__name__}: {str(e)[:60]})", flush=True)
                out = _sdpa(qh, kh, vh, attn_mask=mask, is_causal=False)

        if skip_output_reshape:
            pass
        else:
            out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
        return out.to(in_dtype)

    comfy_attention.optimized_attention_masked = attention_sage2
    if hasattr(comfy_attention, "optimized_attention"):
        comfy_attention.optimized_attention = attention_sage2
    # Model modules bind optimized_attention_masked at import time via
    # from-imports, so each architecture module must be patched individually.
    # Z Image -> comfy.ldm.lumina.model, Qwen Image Edit -> comfy.ldm.qwen_image.model,
    # Krea2 -> comfy.ldm.krea2.model. All three use skip_reshape=True ([B,H,N,D] in).
    for mod_name in ("comfy.ldm.lumina.model", "comfy.ldm.qwen_image.model", "comfy.ldm.krea2.model"):
        try:
            import importlib as _il
            _mod = _il.import_module(mod_name)
            if hasattr(_mod, "optimized_attention_masked"):
                _mod.optimized_attention_masked = attention_sage2
        except Exception:
            pass
    _BENCH_SAGE2_STATS["armed"] = True
    print("  [SAGE2] attention override armed (sageattn, INT8 QK + FP8 PV, sm120 auto)",
          flush=True)


def _unset_bench_sage2_attention() -> None:
    """Restore ComfyUI's own attention functions after a sage2 benchmark run."""
    import importlib

    import comfy.ldm.modules.attention as comfy_attention

    importlib.reload(comfy_attention)
    # Reload the architecture modules so their from-import bindings point back
    # at the baseline optimized_attention_masked (covers Z Image / Qwen Image Edit / Krea2).
    for mod_name in ("comfy.ldm.lumina.model", "comfy.ldm.qwen_image.model", "comfy.ldm.krea2.model"):
        try:
            importlib.import_module(mod_name)
            importlib.reload(importlib.import_module(mod_name))
        except Exception:
            pass
    _BENCH_SAGE2_STATS["armed"] = False
    print("  [SAGE2] attention override restored to ComfyUI", flush=True)


def _reset_bench_sage2_stats() -> None:
    for k in ("calls", "sa2", "fb_mask", "fb_dim", "err"):
        _BENCH_SAGE2_STATS[k] = 0
    _BENCH_SAGE2_STATS["t_sdpa_ms"] = 0.0
    _BENCH_SAGE2_STATS["t_sa2_ms"] = 0.0


def _print_bench_sage2_stats() -> None:
    s = _BENCH_SAGE2_STATS
    print(f"  [SAGE2] attention calls: total={s['calls']} sa2={s['sa2']} "
          f"fallback(mask)={s['fb_mask']} fallback(dim)={s['fb_dim']} errors={s['err']}",
          flush=True)
    print(f"  [SAGE2] attention time: sage2={s['t_sa2_ms']:.1f} ms "
          f"sdpa_fallback={s['t_sdpa_ms']:.1f} ms", flush=True)


def _summarize(output_path: str) -> str:
    """Read the written checkpoint's metadata only (no tensor load)."""
    try:
        from safetensors import safe_open

        with safe_open(output_path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        qm = json.loads(meta.get("_quantization_metadata", "{}"))
        layers = qm.get("layers", {}) if isinstance(qm, dict) else {}
        convrot = sum(
            1 for c in layers.values() if isinstance(c, dict) and c.get("convrot")
        )
        plain = len(layers) - convrot
        return f"layers={len(layers)} convrot={convrot} plain_int8={plain}"
    except Exception:
        return "(summary unavailable)"


class NativeConvRotInt8Quantize:
    """Quantize a loaded diffusion model (MODEL input) to native ConvRot INT8."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_type": (["Z Image", "Qwen Image Edit", "Krea2", "SDXL", "SD1.5", "MOSS-Image"], {"default": "Z Image"}),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "benchmark_prompt": (
                    "STRING",
                    {
                        "default": "masterpiece, best quality, 1girl, solo, standing, simple background",
                        "multiline": True,
                    },
                ),
                "output_path": ("STRING", {"default": "", "multiline": False}),
                "group_size": ("INT", {"default": 256}),
                "convrot": ("BOOLEAN", {"default": True}),
                "per_channel_int8": ("BOOLEAN", {"default": True}),
                "benchmark_attention": ("BOOLEAN", {"default": True}),
                "run_benchmark": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "vae": ("VAE",),
                "moss_clip_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        import time
        return float(time.time())

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("output_path", "report")
    FUNCTION = "quantize"
    CATEGORY = "HSWQ/Quantize"
    OUTPUT_NODE = True

    def quantize(
        self,
        model_type,
        model,
        clip,
        benchmark_prompt,
        output_path,
        group_size,
        convrot,
        per_channel_int8,
        benchmark_attention,
        run_benchmark,
        quantize_clip=True,  # SDXL branch default (UI input removed; SD1.5 no longer uses CLIP INT8)
        vae=None,
        moss_clip_path="",
        **kwargs,
    ):
        import torch

        group_size = int(group_size)
        if not _is_power_of_4(group_size):
            raise ValueError(f"group_size must be a power of 4 (>=4), got {group_size}")

        sd = _extract_model_state_dict(model)

        original_name = "convrot_int8"
        if hasattr(model, "cached_patcher_init") and model.cached_patcher_init:
            func, args = model.cached_patcher_init[:2]
            if args and isinstance(args, tuple) and isinstance(args[0], str):
                unet_path = args[0]
                original_name = os.path.splitext(os.path.basename(unet_path))[0]

        output_path = (output_path or "").strip()
        import time
        ts = int(time.time())
        default_name = f"{original_name}_native_convrot_int8_{ts}.safetensors"
        if not output_path:
            output_path = os.path.join(_output_dir(), default_name)
        output_path = os.path.abspath(output_path)
        if os.path.isdir(output_path):
            output_path = os.path.join(output_path, default_name)
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        new_sd, meta_layers, stats = _quantize_state_dict(
            sd,
            group_size,
            bool(convrot),
            bool(per_channel_int8),
            model_type=model_type,
        )

        # SD1.5: the checkpoint-embedded CLIP stays in FP16 (CLIP INT8 path removed).
        clip_convrot_count = 0
        clip_plain_count = 0
        clip_kept_count = 0
        if model_type == "SD1.5" and clip is not None:
            clip_sd = None
            if hasattr(clip, "get_sd") and callable(clip.get_sd):
                clip_sd = clip.get_sd()
            elif hasattr(clip, "cond_stage_model"):
                clip_sd = clip.cond_stage_model.state_dict()

            if clip_sd:
                for k, tensor in sorted(clip_sd.items()):
                    if k.startswith("clip_l."):
                        key = "cond_stage_model." + k[len("clip_l."):]
                    elif k.startswith("cond_stage_model."):
                        key = k
                    else:
                        key = "cond_stage_model." + k
                    new_sd[key] = tensor.detach().cpu()

        elif model_type == "SDXL" and clip is not None:
            # SDXL: CLIP-L + CLIP-G ConvRot INT8 with the rule-based FP16
            # protection set. clip.get_sd() returns internal names
            # (clip_l. / clip_g.), which are mapped back to the pack-space
            # conditioner.embedders.{0,1} names so the SDXL loader's CLIP
            # metadata path (nodes/sdxl_convrot_int8/sdxl_clip_quant.py) consumes
            # them, and so transformers_convert restructures them on load.
            clip_sd = None
            if hasattr(clip, "get_sd") and callable(clip.get_sd):
                clip_sd = clip.get_sd()
            elif hasattr(clip, "cond_stage_model"):
                clip_sd = clip.cond_stage_model.state_dict()

            if clip_sd:
                if not quantize_clip:
                    for k, tensor in sorted(clip_sd.items()):
                        key = _clip_internal_to_pack_key(k)
                        if key is not None:
                            new_sd[key] = tensor.detach().cpu()
                            clip_kept_count += 1
                else:
                    h_cache = {}
                    for k, tensor in sorted(clip_sd.items()):
                        key = _clip_internal_to_pack_key(k)
                        if key is None:
                            continue
                        is_linear_weight = (
                            key.endswith(".weight")
                            and tensor.ndim == 2
                            and "embedding" not in key
                            and tensor.dtype in (torch.float16, torch.float32, torch.bfloat16)
                        )
                        if not is_linear_weight:
                            new_sd[key] = tensor.detach().cpu()
                            clip_kept_count += 1
                            continue

                        if _is_protected_sdxl_clip_weight(key):
                            # Rule-based FP16 protection: keep the raw float weight.
                            new_sd[key] = tensor.detach().cpu()
                            clip_kept_count += 1
                            continue

                        w = tensor.float().cpu()
                        module_key = key[:-len(".weight")]
                        conf = {"format": "int8_tensorwise"}

                        if convrot:
                            gs = convrot_group_size_for_features(w.shape[1], group_size)
                            if gs is not None:
                                if gs not in h_cache:
                                    h_cache[gs] = build_hadamard(gs, device="cpu")
                                w_rot = rotate_weight(w, h_cache[gs], gs)
                                q, scale = quantize_int8_channelwise(w_rot)
                                conf = {
                                    "format": "int8_tensorwise",
                                    "convrot": True,
                                    "convrot_groupsize": int(gs),
                                }
                                clip_convrot_count += 1
                            else:
                                q, scale = _plain_pack(w, per_channel_int8)
                                conf = {"format": "int8_tensorwise"}
                                clip_plain_count += 1
                        else:
                            q, scale = _plain_pack(w, per_channel_int8)
                            conf = {"format": "int8_tensorwise"}
                            clip_plain_count += 1

                        new_sd[key] = q
                        new_sd[f"{module_key}.weight_scale"] = scale
                        new_sd[f"{module_key}.comfy_quant"] = encode_comfy_quant(conf)
                        meta_layers[module_key] = dict(conf)

        from safetensors.torch import save_file

        if model_type == "MOSS-Image":
            print(f"[MOSS-Image] saving: {output_path}", flush=True)

        metadata = {
            "_quantization_metadata": json.dumps(
                {"format_version": "1.0", "layers": meta_layers},
                separators=(",", ":"),
            )
        }
        save_file(new_sd, output_path, metadata=metadata)

        if model_type == "MOSS-Image":
            print(
                f"[MOSS-Image] saved: {output_path} "
                f"({os.path.getsize(output_path) / 1e9:.2f} GB, {_summarize(output_path)})",
                flush=True,
            )

        report = [
            f"Saved: {output_path}",
            _summarize(output_path),
            f"UNet: convrot={bool(convrot)} group_size={group_size} "
            f"linear={stats['linear']} conv2d={stats['conv2d']} "
            f"plain={stats['plain']} kept={stats['kept']}",
        ]

        _bench_base_path = ""
        if hasattr(model, "cached_patcher_init") and model.cached_patcher_init:
            try:
                _f0, _a0 = model.cached_patcher_init[:2]
                if _a0 and isinstance(_a0, tuple) and isinstance(_a0[0], str):
                    _bench_base_path = _a0[0]
            except Exception:
                _bench_base_path = ""
        if run_benchmark:
            import comfy.model_management as mm
            import comfy.sample as comfy_sample
            import comfy.sd
            import time
            import torch
            import math
            import random
            import datetime

            if model_type == "MOSS-Image":
                # MOSS-Image trajectory bench: benchmark/moss_int8_traj_compare.py
                # with 25 steps. The command line is printed and the bench stdout is
                # streamed to the console verbatim - the console shows exactly what
                # running that bench from the command line shows.
                _moss_clip = _clip_source_path(clip) or (moss_clip_path or "").strip()
                if not (_bench_base_path and _moss_clip):
                    print(
                        "[MOSS-Image BENCH] skipped: the FP16 source path or the CLIP "
                        "path is unknown, so the trajectory bench cannot be started",
                        flush=True,
                    )
                    report.append(
                        "[BENCHMARK] MOSS-Image: not run (FP16 source path or CLIP path unknown)"
                    )
                    return (output_path, "\n".join(report))
                import subprocess
                _bench_root = _default_repo_root()
                gate = os.path.join(_bench_root, "benchmark", "moss_int8_traj_compare.py")
                if not os.path.isfile(gate):
                    raise FileNotFoundError(f"MOSS-Image trajectory bench not found: {gate}")
                env = dict(os.environ)
                _conf = env.get("PYTORCH_CUDA_ALLOC_CONF", "")
                if _conf and "backend:" in _conf:
                    env["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(
                        p for p in (s.strip() for s in _conf.split(","))
                        if p and not p.startswith("backend:")
                    )
                _bench_prompt = (benchmark_prompt or "").strip() or (
                    "masterpiece, best quality, 1girl, solo, standing, simple background"
                )
                cmd = [
                    sys.executable, gate,
                    "--fp16", _bench_base_path,
                    "--int8", output_path,
                    "--clip_path", _moss_clip,
                    "--comfy_path", "ComfyUI-master",
                    "--prompt", _bench_prompt,
                    "--steps", "25",
                    "--width", "1024", "--height", "1024",
                ]
                print("[NATIVE-MOSS BENCH] " + " ".join(cmd), flush=True)
                proc = subprocess.Popen(
                    cmd, cwd=_bench_root, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace", bufsize=1,
                )
                out_lines = []
                try:
                    for _l in proc.stdout:
                        _l = _l.rstrip("\n")
                        out_lines.append(_l)
                        print(_l, flush=True)
                    proc.wait()
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                if proc.returncode != 0:
                    raise RuntimeError(
                        "MOSS-Image bench failed (exit " + str(proc.returncode) + "). Tail:\n"
                        + "\n".join(out_lines[-40:])
                    )
                report.append("=== BENCHMARK: MOSS-Image subprocess trajectory bench complete ===")
                report.extend(out_lines[-80:])
                return (output_path, "\n".join(report))

            if model_type == "Krea2":
                # Krea2 trajectory bench: benchmark/krea2_int8_traj_compare.py with
                # the Krea2 fixed seed set and 25 steps. The command line is printed
                # and the bench stdout is streamed to the console unchanged.
                _krea2_clip = _clip_source_path(clip)
                if not (_bench_base_path and _krea2_clip):
                    print(
                        "[Krea2 BENCH] skipped: the FP16 source path or the CLIP path "
                        "is unknown, so the trajectory bench cannot be started",
                        flush=True,
                    )
                    report.append(
                        "[BENCHMARK] Krea2: not run (FP16 source path or CLIP path unknown)"
                    )
                    return (output_path, "\n".join(report))
                import subprocess
                _bench_root = _default_repo_root()
                gate = os.path.join(_bench_root, "benchmark", "krea2_int8_traj_compare.py")
                if not os.path.isfile(gate):
                    raise FileNotFoundError(f"Krea2 trajectory bench not found: {gate}")
                env = dict(os.environ)
                _conf = env.get("PYTORCH_CUDA_ALLOC_CONF", "")
                if _conf and "backend:" in _conf:
                    env["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(
                        p for p in (s.strip() for s in _conf.split(","))
                        if p and not p.startswith("backend:")
                    )
                _bench_prompt = (benchmark_prompt or "").strip() or (
                    "masterpiece, best quality, 1girl, solo, standing, simple background"
                )
                cmd = [
                    sys.executable, gate,
                    "--fp16", _bench_base_path,
                    "--int8", output_path,
                    "--clip_path", _krea2_clip,
                    "--comfy_path", "ComfyUI-master",
                    "--seeds", _KREA2_TRAJ_SEEDS,
                    "--steps", "12",
                    "--prompt", _bench_prompt,
                ]
                print("[NATIVE-KREA2 BENCH] " + " ".join(cmd), flush=True)
                proc = subprocess.Popen(
                    cmd, cwd=_bench_root, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace", bufsize=1,
                )
                out_lines = []
                try:
                    for _l in proc.stdout:
                        _l = _l.rstrip("\n")
                        out_lines.append(_l)
                        print(_l, flush=True)
                    proc.wait()
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                if proc.returncode != 0:
                    raise RuntimeError(
                        "Krea2 bench failed (exit " + str(proc.returncode) + "). Tail:\n"
                        + "\n".join(out_lines[-40:])
                    )
                report.append("=== BENCHMARK: Krea2 subprocess trajectory bench (25 seeds) complete ===")
                report.extend(out_lines[-80:])
                return (output_path, "\n".join(report))

            if model_type == "SD1.5" and _bench_base_path:
                # SD1.5 bench runs as a SUBPROCESS with the same production
                # environment the HSWQ node proved (+15.1% measured): the
                # cudaMallocAsync backend flag is stripped for the child tree
                # so CUDA-graph capture and the fused triton ConvRot kernels
                # run under the caching allocator, exactly like production.
                import subprocess
                _bench_root = _default_repo_root()
                gate = os.path.join(_bench_root, "benchmark", "sd1.5_int8_traj_compare.py")
                if not os.path.isfile(gate):
                    raise FileNotFoundError(f"SD1.5 trajectory bench not found: {gate}")
                env = dict(os.environ)
                _conf = env.get("PYTORCH_CUDA_ALLOC_CONF", "")
                if _conf and "backend:" in _conf:
                    env["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(
                        p for p in (s.strip() for s in _conf.split(","))
                        if p and not p.startswith("backend:")
                    )
                _bench_prompt = (benchmark_prompt or "").strip() or (
                    "masterpiece, best quality, 1girl, solo, standing, simple background"
                )
                cmd = [
                    sys.executable, gate,
                    "--fp16", _bench_base_path,
                    "--int8", output_path,
                    "--comfy_path", "ComfyUI-master",
                    "--prompt", _bench_prompt,
                    "--steps", "25", "--width", "512", "--height", "512",
                    "--cfg", "7.0", "--sampler", "dpmpp_2m", "--scheduler", "karras",
                ]
                print("[NATIVE-SD15 BENCH] " + " ".join(cmd), flush=True)
                proc = subprocess.Popen(
                    cmd, cwd=_bench_root, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace", bufsize=1,
                )
                out_lines = []
                try:
                    for _l in proc.stdout:
                        _l = _l.rstrip("\n")
                        out_lines.append(_l)
                        print("  " + _l, flush=True)
                    proc.wait()
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                if proc.returncode != 0:
                    raise RuntimeError(
                        "SD1.5 bench failed (exit " + str(proc.returncode) + "). Tail:\n"
                        + "\n".join(out_lines[-40:])
                    )
                report.append("=== BENCHMARK: SD1.5 subprocess trajectory bench (25 seeds) complete ===")
                report.extend(out_lines[-60:])
                return (output_path, "\n".join(report))

            try:
                # Prepare baseline tokens
                prompt_text = (benchmark_prompt or "").strip()
                if not prompt_text:
                    prompt_text = "masterpiece, best quality, 1girl, solo, standing, simple background"
                tokens = clip.tokenize(prompt_text)
                positive = clip.encode_from_tokens_scheduled(tokens)
                negative = clip.encode_from_tokens_scheduled(clip.tokenize(""))

                is_sdxl = (model_type == "SDXL")
                is_sd15 = (model_type == "SD1.5")
                steps = 12
                cfg = 2.5
                num_seeds = 10
                force_full_denoise = False
                sampler_name = "euler"
                scheduler = "simple"
                latent_channels = 16
                width, height = 1024, 1024
                if is_sdxl:
                    steps = 25
                    cfg = 7.0
                    num_seeds = 25
                    sampler_name = "dpmpp_2m"
                    scheduler = "karras"
                    latent_channels = 4
                    seeds = list(_SDXL_TRAJ_SEEDS)
                elif is_sd15:
                    steps = 25
                    cfg = 7.0
                    num_seeds = 25
                    sampler_name = "dpmpp_2m"
                    scheduler = "karras"
                    latent_channels = 4
                    width, height = 512, 512
                    seeds = list(_SDXL_TRAJ_SEEDS)
                elif model_type == "Qwen Image Edit":
                    steps = 25
                    seeds = [random.randint(1, 10000000) for _ in range(num_seeds)]
                else:
                    seeds = [random.randint(1, 10000000) for _ in range(num_seeds)]


                device = mm.intermediate_device()
                latent_dtype = mm.intermediate_dtype() if is_sd15 else torch.float32
                latent_base = torch.zeros(
                    [1, latent_channels, height // 8, width // 8], device=device, dtype=latent_dtype
                )
                latent_base = comfy_sample.fix_empty_latent_channels(model, latent_base)

                def _cos(a, b):
                    a = a.reshape(1, -1).float()
                    b = b.reshape(1, -1).float()
                    return float(torch.nn.functional.cosine_similarity(a, b, dim=1).item())

                def _mse(a, b):
                    return float((a.float() - b.float()).pow(2).mean().item())

                def _sample(m, s, pos=None, neg=None):
                    p = positive if pos is None else pos
                    n = negative if neg is None else neg
                    lat = latent_base.clone()
                    noise = comfy_sample.prepare_noise(lat, s, None)
                    xs, x0s = [], []

                    def cb(step, x0, x, total_steps):
                        xs.append(x.detach().float().cpu())
                        x0s.append(x0.detach().float().cpu())

                    out = comfy_sample.sample(
                        m, noise, steps, cfg, sampler_name, scheduler,
                        p, n, lat, denoise=1.0,
                        disable_noise=False, start_step=None, last_step=None,
                        force_full_denoise=force_full_denoise, noise_mask=None,
                        callback=cb, disable_pbar=True, seed=s,
                    )
                    if is_sd15 and torch.isnan(out).any():
                        print(f"  [BENCH-NAN] Seed {s} sample output contains NaN! (model={type(m.model).__name__})", flush=True)
                    return out, xs, x0s

                # 1. FP16 baseline inference for all seeds
                lat_fp16_list = []
                xs_fp16_list = []
                x0s_fp16_list = []
                t_fp16_list = []
                for s in seeds:
                    t0 = time.perf_counter()
                    out_fp16, xs_fp16, x0s_fp16 = _sample(model, s)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_fp16_list.append(time.perf_counter() - t0)
                    lat_fp16_list.append(out_fp16.detach().float().cpu())
                    xs_fp16_list.append(xs_fp16)
                    x0s_fp16_list.append(x0s_fp16)

                # Free FP16 model temporarily to load INT8
                mm.unload_all_models()
                mm.soft_empty_cache()

                # 2. Load INT8 model
                t0 = time.perf_counter()
                int8_positive = positive
                int8_negative = negative
                if is_sd15:
                    sd15_bench = _load_sd15_bench()
                    sd15_bench.apply_int8_patches()
                    cq_int8 = sd15_bench._load_int8_patch_module()
                    _scope = _arm_active_int8_conv_scope(cq_int8._int8_quant_conv_scope())
                    with _scope:
                        model_int8 = comfy.sd.load_diffusion_model(output_path, {})
                else:
                    model_int8 = comfy.sd.load_diffusion_model(output_path, {})
                load_int8 = time.perf_counter() - t0

                # 3. INT8 inference for all seeds (sage2 arms SA2 for this branch only;
                #    the FP16 baseline above always ran on ComfyUI attention)
                if benchmark_attention and not is_sd15:
                    _reset_bench_sage2_stats()
                    _apply_bench_sage2_attention()
                lat_int8_list = []
                xs_int8_list = []
                x0s_int8_list = []
                t_int8_list = []
                for s in seeds:
                    t0 = time.perf_counter()
                    out_int8, xs_int8, x0s_int8 = _sample(model_int8, s, pos=int8_positive, neg=int8_negative)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_int8_list.append(time.perf_counter() - t0)
                    lat_int8_list.append(out_int8.detach().float().cpu())
                    xs_int8_list.append(xs_int8)
                    x0s_int8_list.append(x0s_int8)
                if benchmark_attention and not is_sd15:
                    _unset_bench_sage2_attention()

                # VAE decode removed — trajectory comparison is latent-space only

                # 4. Metrics evaluation
                current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                report.append(f"\n=== BENCHMARK ({num_seeds} Random Seeds, per-step trajectory) ===")
                report.append(f"Run Time: {current_time}")
                report.append(f"Model Architecture: {model_type}")
                report.append(f"Prompt: {prompt_text}")
                report.append(f"INT8 Model Load Time: {load_int8:.2f}s")
                report.append(f"Seeds: {seeds}")
                report.append(f"Benchmark attention: {'sage2 (quantized branch only; FP16 baseline on ComfyUI attention)' if benchmark_attention else 'sdpa (baseline)'}\n")

                mse_list = []
                cos_list = []
                final_rows = []
                BIFURC_DROP = 0.05
                SAME_IMG_COS = 0.98
                n_bif = 0
                n_same = 0

                for i, s in enumerate(seeds):
                    a = lat_fp16_list[i].reshape(-1)
                    b = lat_int8_list[i].reshape(-1)
                    if is_sd15 and (torch.isnan(a).any() or torch.isnan(b).any()):
                        print(f"  [BENCH-NAN] Seed {s}: FP16 NaN={torch.isnan(a).any().item()}, INT8 NaN={torch.isnan(b).any().item()}", flush=True)
                    mse_val = _mse(a, b)
                    cos_val = _cos(a, b)
                    mse_list.append(mse_val)
                    cos_list.append(cos_val)

                    # per-step trajectory divergence + bifurcation detection
                    fxs = xs_fp16_list[i]
                    nxs = xs_int8_list[i]
                    n_steps = min(len(fxs), len(nxs))
                    step_cos = [_cos(fxs[j], nxs[j]) for j in range(n_steps)]
                    max_drop = 0.0
                    drop_at = 0
                    for j in range(1, n_steps):
                        d = step_cos[j - 1] - step_cos[j]
                        if d > max_drop:
                            max_drop, drop_at = d, j

                    if max_drop > BIFURC_DROP:
                        verdict = f"bifurcated @step {drop_at}"
                        n_bif += 1
                    elif cos_val >= SAME_IMG_COS:
                        verdict = "same-image"
                        n_same += 1
                    else:
                        verdict = "drifted (different image)"

                    final_rows.append({"seed": s, "cos": cos_val, "mse": mse_val, "max_drop": max_drop, "verdict": verdict})
                    line = f"[{i+1}/{num_seeds} | Seed {s}] FP16: {t_fp16_list[i]:.2f}s | INT8: {t_int8_list[i]:.2f}s | MSE: {mse_val:.4f} | Cosine: {cos_val:.4f} | max-drop: {max_drop:.4f} | {verdict}"
                    report.append(line)

                if is_sdxl or is_sd15:
                    report.append("\n--- Multi-seed summary ---")
                    report.append(f"{'seed':>8} {'final-cos':>10} {'final-mse':>12} {'max-drop':>9} {'verdict':>22}")
                    for r in final_rows:
                        report.append(f"{r['seed']:>8} {r['cos']:>10.5f} {r['mse']:>12.3e} {r['max_drop']:>9.4f} {r['verdict']:>22}")

                # Summary Averages
                avg_fp16 = sum(t_fp16_list) / len(t_fp16_list)
                avg_int8 = sum(t_int8_list) / len(t_int8_list)
                avg_mse = sum(mse_list) / len(mse_list)
                avg_cos = sum(cos_list) / len(cos_list)
                min_cos = min(cos_list)
                max_cos = max(cos_list)

                report.append(f"\n--- Summary ({num_seeds}-Seed Average) ---")
                report.append(f"Avg FP16 Time: {avg_fp16:.2f}s")
                report.append(f"Avg INT8 Time: {avg_int8:.2f}s")
                speedup = (avg_fp16 / avg_int8) if avg_int8 > 0 else 0.0
                report.append(f"Speedup: {speedup:.2f}x")
                report.append(f"Avg MSE: {avg_mse:.4f}")
                report.append(f"Avg Cosine: {avg_cos:.4f}")
                report.append(f"Cosine: min={min_cos:.4f} max={max_cos:.4f}")
                report.append(f"same-image seeds : {n_same}/{num_seeds}")
                report.append(f"bifurcated seeds : {n_bif}/{num_seeds}   (sudden trajectory jump = different picture, not degradation)")
                if benchmark_attention:
                    st = sd15_bench._SAGE2_STATS if is_sd15 else _BENCH_SAGE2_STATS
                    report.append(f"[SAGE2] attention calls: total={st['calls']} sa2={st['sa2']} "
                                  f"fallback(mask)={st['fb_mask']} fallback(dim)={st['fb_dim']} errors={st['err']}")
                    report.append(f"[SAGE2] attention time: sage2={st['t_sa2_ms']:.1f} ms sdpa_fallback={st['t_sdpa_ms']:.1f} ms")
                    if st['sa2'] != st['calls'] or st['err'] != 0:
                        report.append("[SAGE2] WARNING: coverage incomplete - this is NOT a clean sage2 gate run")

                mm.unload_all_models()
                mm.soft_empty_cache()

            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                print(f"[Benchmark Error Traceback]\n{tb}", flush=True)
                report.append(f"\n[Benchmark Error] {str(e)}\n{tb}")
                if _BENCH_SAGE2_STATS["armed"]:
                    try:
                        _unset_bench_sage2_attention()
                    except Exception:
                        pass

        return (output_path, "\n".join(report))


# Backward compatibility alias
ZImageConvRotInt8Quantize = NativeConvRotInt8Quantize
