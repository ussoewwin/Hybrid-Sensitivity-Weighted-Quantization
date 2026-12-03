"""Z-Image / ZIT (NextDiT / Lumina2) NVFP4 converter — Kitchen pack + FULL ConvRot.

Reference (pack / blacklist / metadata):
  https://github.com/tritant/ComfyUI_Kitchen_nvfp4_Converter
  convert_to_nvfp4_node.py

  - 2D .weight → (optional offline Hadamard) → TensorCoreNVFP4Layout.quantize
  - Z-Image-Turbo / Z-Image-Base Kitchen blacklists only
  - Non-matching tensors kept as bfloat16
  - Metadata: _quantization_metadata (+ convrot stamp when rotated)
  - FULL ConvRot ON by default (Linear 2D only; Z Image has no Conv2d packs)
      offline: W_rot = W @ H^T (group-wise), then NVFP4 pack
      stamp:   {"format":"nvfp4","convrot":true,"convrot_groupsize":G}
      plain when in_features not divisible by a power-of-4 group: {"format":"nvfp4"}
  - Optional Card 1 (--bias_correction): self-contained DualMonitor calib —
    the FP16 NextDiT runs under real Comfy CLIP contexts built from
    --calib_file prompts (--clip_path / --comfy_path required; the CLIP is
    unloaded after encoding). No import of any other script in this repository.
    bias += -(W_q - W) @ mu_x on NVFP4 Linear that have .bias
  - No input_scale (Kitchen NVFP4 path)
  - Use --no-convrot for plain Kitchen NVFP4 only

Verified against ComfyUI UNet keys (moodyProMix_zitV13.safetensors):
  model.diffusion_model.{cap_embedder,x_embedder,t_embedder,
  noise_refiner,context_refiner,final_layer,layers.0..29}
  → Kitchen default profile = Z-Image-Turbo
    (embedders / refiners / final_layer BF16; layers.* 2D weights NVFP4)

Refuses non–Z-Image checkpoints (missing Lumina2 signature).
Post-convert SDXL fidelity bench is not chained (Z-Image-only CLI).

Online act rotation for ConvRot stamps is the loader / bench parity responsibility
(ComfyUI's own nvfp4 path does not rotate acts; HSWQ / nvfp4_comfy_parity does).

Card 1 example:
  python native_convert_nvfp4_zi.py --model ... --output ... \\
    --clip_path ... --comfy_path ... --calib_file ... \\
    --num_calib_samples 32 --num_inference_steps 25 --bias_correction
"""
from __future__ import annotations

import argparse
import gc
import importlib.machinery
import json
import math
import os
import sys
import types
from collections import OrderedDict

import torch
from safetensors.torch import load_file, save_file
from tqdm import tqdm

try:
    from comfy_kitchen.tensor import TensorCoreNVFP4Layout
except ImportError:
    print("Error: comfy_kitchen not found (install in the active venv).")
    sys.exit(1)

def _default_repo_root() -> str:
    """Directory that holds the ComfyUI-master benchmark checkout."""
    here = os.path.dirname(os.path.abspath(__file__))
    d = here
    for _ in range(8):
        if os.path.isdir(os.path.join(d, "ComfyUI-master")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return os.path.abspath(os.path.join(here, os.pardir))


_REPO_ROOT = _default_repo_root()
_BENCH_DIR = os.path.join(_REPO_ROOT, "benchmark")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)


_DEFAULT_GROUPSIZE = 256
_HADAMARD_CACHE = {}


def build_hadamard(size: int, device: str = "cpu", dtype=None):
    """Normalized regular Hadamard (power-of-4), same as comfy_kitchen ConvRot."""
    if dtype is None:
        dtype = torch.float32
    key = (size, str(device), dtype)
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
                      dtype=dtype, device=device)
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    h = h / (size ** 0.5)
    _HADAMARD_CACHE[key] = h
    return h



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


def rotate_weight(weight: torch.Tensor, h_matrix: torch.Tensor, group_size: int):
    """Offline Linear: W_rot = W @ H^T (group-wise), same as comfy_kitchen."""
    out_features, in_features = weight.shape
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features {in_features} not divisible by group_size {group_size}"
        )
    group_count = in_features // group_size
    grouped = weight.view(out_features, group_count, group_size)
    return torch.matmul(
        grouped, h_matrix.T.to(dtype=weight.dtype, device=weight.device)
    ).reshape(weight.shape)


def rotate_weight_conv2d(weight: torch.Tensor, h_matrix: torch.Tensor, group_size: int):
    """Offline Conv2d: rotate along in_channels. weight (O, I, kH, kW)."""
    if weight.ndim != 4:
        raise ValueError(f"Conv2d weight must be 4D, got ndim={weight.ndim}")
    out_c, in_c, k_h, k_w = weight.shape
    flat = weight.permute(0, 2, 3, 1).contiguous().view(-1, in_c)
    rot = rotate_weight(flat, h_matrix, group_size)
    return rot.view(out_c, k_h, k_w, in_c).permute(0, 3, 1, 2).contiguous()




_REPO_ROOT = _default_repo_root()
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# ---------------------------------------------------------------------------
# Card 1 DualMonitor calibration - self-contained (ComfyUI runtime only; no
# import of any other script in this repository).
# ---------------------------------------------------------------------------
def _ensure_comfyui_on_sys_path(comfy_path: str | None) -> str:
    """Put the ComfyUI runtime (the directory that contains comfy/) on sys.path."""
    if not comfy_path:
        raise RuntimeError(
            "--comfy_path is required for Card 1 calibration "
            "(the ComfyUI runtime directory that contains comfy/)."
        )
    p = os.path.abspath(comfy_path)
    if not os.path.isdir(p):
        raise FileNotFoundError(f"--comfy_path not found: {comfy_path}")
    inner = os.path.join(p, "ComfyUI")
    for cand in (p, inner):
        if os.path.isdir(os.path.join(cand, "comfy")) and cand not in sys.path:
            sys.path.insert(0, cand)
    if not any(os.path.isdir(os.path.join(c, "comfy")) for c in (p, inner)):
        raise FileNotFoundError(f"--comfy_path does not contain comfy/: {comfy_path}")
    return p


def _stub_mod(name: str, is_package: bool = False):
    # transformers uses importlib.util.find_spec(name); a ModuleType without
    # __spec__ raises ValueError: <name>.__spec__ is None.
    mod = types.ModuleType(name)
    mod.__file__ = "<hswq_stub>"
    if is_package:
        mod.__path__ = []
        spec = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = []
    else:
        spec = importlib.machinery.ModuleSpec(name, loader=None)
    mod.__spec__ = spec
    sys.modules[name] = mod
    return mod


def _install_torchaudio_stub() -> None:
    """comfy.sd hard-imports torchaudio through the audio VAE; the stub keeps
    that import alive on builds without torchaudio."""
    for key in list(sys.modules):
        if key == "torchaudio" or key.startswith("torchaudio."):
            del sys.modules[key]
    ta = _stub_mod("torchaudio", is_package=True)
    functional = _stub_mod("torchaudio.functional")
    functional.resample = lambda waveform, orig_freq, new_freq, *a, **k: waveform
    transforms = _stub_mod("torchaudio.transforms")

    class _MelSpectrogram:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, x):
            return x

        def to(self, *args, **kwargs):
            return self

    class _MelScale:
        def __init__(self, *args, **kwargs):
            pass

    transforms.MelSpectrogram = _MelSpectrogram
    transforms.MelScale = _MelScale
    ta.functional = functional
    ta.transforms = transforms
    sys.modules["torchaudio"] = ta
    sys.modules["torchaudio.functional"] = functional
    sys.modules["torchaudio.transforms"] = transforms


def _clear_argv_for_comfy():
    saved = list(sys.argv)
    sys.argv = [sys.argv[0]]
    return saved


def _restore_argv(saved):
    sys.argv = saved


def _ensure_kitchen_rms_rope() -> bool:
    """Eager rms_rope / rms_rope1 for kitchen wheels that lack the fused ops.

    ComfyUI Lumina JointAttention (qk_norm) calls comfy.quant_ops.ck.rms_rope
    when not training; older kitchen wheels lack it. This installs eager
    equivalents on comfy.quant_ops.ck (ComfyUI runtime only).
    """
    import comfy.quant_ops as quant_ops  # noqa: E402
    from comfy.ldm.flux.math import _apply_rope, _apply_rope1  # noqa: E402

    def _rms_norm_last(x, scale, eps):
        orig_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        x_f = x_f * torch.rsqrt(var + float(eps))
        if scale is not None:
            x_f = x_f * scale.reshape(*([1] * (x_f.ndim - 1)), -1).float()
        return x_f.to(orig_dtype)

    ck = quant_ops.ck
    has_rms = hasattr(ck, "rms_rope") and callable(getattr(ck, "rms_rope", None))
    has_rms1 = hasattr(ck, "rms_rope1") and callable(getattr(ck, "rms_rope1", None))
    if has_rms and has_rms1:
        return False

    def rms_rope(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6):
        if k_scale is None:
            k_scale = q_scale
        q = _rms_norm_last(q, q_scale, epsilon)
        k = _rms_norm_last(k, k_scale, epsilon)
        return _apply_rope(q, k, freqs_cis)

    def rms_rope1(x, freqs_cis, scale, epsilon=1e-6):
        x = _rms_norm_last(x, scale, epsilon)
        return _apply_rope1(x, freqs_cis)

    if not has_rms:
        ck.rms_rope = rms_rope
    if not has_rms1:
        ck.rms_rope1 = rms_rope1
    print(
        "  [Card1] kitchen rms_rope fallback installed "
        f"(had_rms_rope={has_rms}, had_rms_rope1={has_rms1})"
    )
    return True


def _detect_zi_config(state_dict: dict) -> dict:
    """NextDiT shapes read straight off the state_dict keys."""
    keys = list(state_dict.keys())
    layer_indices = set()
    for key in keys:
        if key.startswith("layers."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                layer_indices.add(int(parts[1]))
    num_layers = max(layer_indices) + 1 if layer_indices else 30
    if "x_embedder.weight" in state_dict:
        hidden_size = int(state_dict["x_embedder.weight"].shape[0])
    elif "all_x_embedder.2-1.weight" in state_dict:
        hidden_size = int(state_dict["all_x_embedder.2-1.weight"].shape[0])
    else:
        hidden_size = 3072
    refiner_indices = set()
    for key in keys:
        if key.startswith("context_refiner."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                refiner_indices.add(int(parts[1]))
    num_context_refiner = max(refiner_indices) + 1 if refiner_indices else 2
    w1_key = "layers.0.feed_forward.w1.weight"
    intermediate_size = (
        int(state_dict[w1_key].shape[0]) if w1_key in state_dict else None
    )
    qk_norm = any(k.endswith(".attention.q_norm.weight") for k in keys)
    return {
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "num_context_refiner": num_context_refiner,
        "intermediate_size": intermediate_size,
        "qk_norm": qk_norm,
    }


def _load_zi_nextdit_fp16(
    input_path: str, device: str = "cuda", comfy_path: str | None = None
):
    """Load the FP16 NextDiT for Card 1 DualMonitor calibration.

    ComfyUI runtime only; no import of any other script in this repository.
    """
    _ensure_comfyui_on_sys_path(comfy_path)
    _install_torchaudio_stub()
    from comfy.ldm.lumina.model import NextDiT  # noqa: E402
    import comfy.ops  # noqa: E402

    state_dict = load_file(input_path)
    converted = {}
    for k, v in state_dict.items():
        if hasattr(v, "dtype") and v.dtype == torch.bfloat16:
            converted[k] = v.to(torch.float16)
        else:
            converted[k] = v
    for prefix in ("model.diffusion_model.", "diffusion_model.", "model."):
        sample = f"{prefix}layers.0.attention_norm1.weight"
        if sample in converted:
            converted = {
                (k[len(prefix):] if k.startswith(prefix) else k): v
                for k, v in converted.items()
            }
            print(f"  [Prefix Strip] stripped prefix: '{prefix}'")
            break
    config = _detect_zi_config(converted)
    print(
        f"  [Config Detection] hidden_size={config['hidden_size']}, "
        f"layers={config['num_layers']}"
    )
    kwargs = {}
    if config.get("intermediate_size"):
        kwargs["ffn_dim_multiplier"] = (
            config["intermediate_size"] / config["hidden_size"]
        )
    if config.get("qk_norm"):
        kwargs["qk_norm"] = True
    model = NextDiT(
        patch_size=2,
        in_channels=16,
        dim=config["hidden_size"],
        n_layers=config["num_layers"],
        n_refiner_layers=config["num_context_refiner"],
        n_heads=config["hidden_size"] // 128,
        n_kv_heads=config["hidden_size"] // 128,
        multiple_of=256,
        norm_eps=1e-5,
        cap_feat_dim=2560,
        z_image_modulation=True,
        pad_tokens_multiple=64,
        device="cpu",
        dtype=torch.float16,
        operations=comfy.ops.disable_weight_init,
        **kwargs,
    )
    try:
        missing, unexpected = model.load_state_dict(
            converted, strict=False, assign=True
        )
    except TypeError:
        missing, unexpected = model.load_state_dict(converted, strict=False)
    if len(missing) > len(list(model.parameters())) * 0.5:
        print(f"  Warning: many keys missing. First 5: {list(missing)[:5]}")
    print(
        f"  [Keys] Matched: {len(converted) - len(unexpected)}, "
        f"Missing: {len(missing)}, Unexpected: {len(unexpected)}"
    )
    converted.clear()
    del converted
    model = model.to(device).to(torch.float16)
    model.eval()
    return model




# ---------------------------------------------------------------------------
# DualMonitor (Card 1) — signed per-in-channel E[x] for bias fold
# ---------------------------------------------------------------------------
class DualMonitor:
    """Per-layer act moments for Card 1 bias correction."""

    def __init__(self):
        self.output_sum = 0.0
        self.output_sq_sum = 0.0
        self.count = 0
        self.channel_importance = None
        self.channel_act_mean = None

    def update(self, input_tensor, output_tensor, module=None):
        with torch.no_grad():
            out_detached = output_tensor.detach().float()
            out_clamped = torch.clamp(out_detached, -65504.0, 65504.0)
            mean_val = out_clamped.mean().item()
            sq_mean_val = (out_clamped ** 2).mean().item()
            if math.isfinite(mean_val) and math.isfinite(sq_mean_val):
                self.output_sum += mean_val
                self.output_sq_sum += sq_mean_val
            inp = input_tensor.detach().float()
            is_conv2d = isinstance(module, torch.nn.Conv2d)
            if is_conv2d and inp.dim() == 4:
                reduce_dims = (0, 2, 3)
            elif inp.dim() >= 2:
                reduce_dims = tuple(range(inp.dim() - 1))
            else:
                current_imp = torch.ones(1, device=inp.device, dtype=torch.float32)
                current_act = torch.zeros(1, device=inp.device, dtype=torch.float32)
                reduce_dims = None
            if reduce_dims is not None:
                current_imp = inp.abs().mean(dim=reduce_dims)
                current_act = inp.mean(dim=reduce_dims)
            if self.channel_importance is None:
                self.channel_importance = current_imp
                self.channel_act_mean = current_act
            elif current_imp.shape == self.channel_importance.shape:
                c = self.count
                self.channel_importance = (
                    self.channel_importance * c + current_imp
                ) / (c + 1)
                self.channel_act_mean = (
                    self.channel_act_mean * c + current_act
                ) / (c + 1)
            self.count += 1


_dual_monitors: dict[str, DualMonitor] = {}


def _hook_fn(module, input, output, name):
    if name not in _dual_monitors:
        _dual_monitors[name] = DualMonitor()
    _dual_monitors[name].update(input[0], output, module)


def compute_nvfp4_bias_delta(weight_fp, weight_dq, act_mean):
    """Card 1: delta ≈ (W_q - W) contracted with per-in-channel E[x]."""
    if act_mean is None:
        return None
    err = weight_dq.float() - weight_fp.float()
    mu = act_mean.float().to(device=err.device)
    if err.ndim == 2:
        if mu.numel() != err.shape[1]:
            return None
        return err @ mu
    if err.ndim == 4:
        if mu.numel() != err.shape[1]:
            return None
        return (err * mu.view(1, -1, 1, 1)).sum(dim=(1, 2, 3))
    return None


def _dequant_nvfp4(qdata: torch.Tensor, params) -> torch.Tensor:
    full = TensorCoreNVFP4Layout.dequantize(qdata, params)
    orig = tuple(params.orig_shape)
    if tuple(full.shape) != orig:
        return full[tuple(slice(0, s) for s in orig)]
    return full


def run_card1_calib(
    model_path: str,
    clip_path: str,
    comfy_path: str,
    calib_file: str,
    num_samples: int = 32,
    num_inference_steps: int = 25,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """FP16 NextDiT calib with DualMonitor on Linear; returns act_mean by module name.

    Module name keys match ``_meta_base_key`` (e.g. ``layers.0.attention.to_q``).
    Self-contained: the FP16 NextDiT runs under Comfy CLIP contexts built from
    the --calib_file prompts. No import of any other script in this repository.
    """
    _dual_monitors.clear()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Card1] Loading FP16 ZI for DualMonitor from {model_path}")

    if not os.path.isfile(calib_file):
        raise FileNotFoundError(f"calib_file not found: {calib_file}")
    with open(calib_file, "r", encoding="utf-8") as f:
        prompts = [ln.strip() for ln in f if ln.strip()]
    if not prompts:
        raise RuntimeError(f"calib_file is empty: {calib_file}")
    prompts = prompts[: max(1, int(num_samples))]

    context_bank = _encode_zi_calib_contexts(
        clip_path=clip_path,
        prompts=prompts,
        comfy_path=comfy_path,
    )

    model = _load_zi_nextdit_fp16(model_path, device=device, comfy_path=comfy_path)
    _ensure_kitchen_rms_rope()

    hooks = []
    n_lin = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            hooks.append(
                module.register_forward_hook(
                    lambda m, i, o, n=name: _hook_fn(m, i, o, n)
                )
            )
            n_lin += 1
    print(f"[Card1] DualMonitor hooks on {n_lin} Linear modules")

    print(
        f"[Card1] Calibrating {len(prompts)} prompts, "
        f"{num_inference_steps} steps each..."
    )
    with torch.no_grad():
        for i, prompt in enumerate(tqdm(prompts, desc="Card1 calib")):
            context = context_bank[i].to(device=device, dtype=torch.float16)
            gen = torch.Generator(device=device).manual_seed(int(seed) + i)
            x = torch.randn(
                1,
                16,
                128,
                128,
                device=device,
                dtype=torch.float16,
                generator=gen,
            )
            sigmas = torch.linspace(
                1.0, 0.0, int(num_inference_steps) + 1, device=device
            )
            for step in range(int(num_inference_steps)):
                out = model(
                    x,
                    sigmas[step:step + 1],
                    context,
                    None,
                    attention_mask=None,
                )
                if isinstance(out, tuple):
                    out = out[0]
            del context
            if device == "cuda":
                torch.cuda.empty_cache()

    for h in hooks:
        h.remove()

    act_mean_dict: dict[str, torch.Tensor] = {}
    for name, mon in _dual_monitors.items():
        if mon.channel_act_mean is not None:
            act_mean_dict[name] = mon.channel_act_mean.detach().cpu().float()
    print(f"[Card1] Collected act_mean for {len(act_mean_dict)} layers")

    del model, context_bank
    _dual_monitors.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return act_mean_dict


def _encode_zi_calib_contexts(
    *,
    clip_path: str,
    prompts: list[str],
    comfy_path: str | None = None,
) -> list[torch.Tensor]:
    """Encode the calib prompts with the Comfy CLIP loader (auto type).

    Returns CPU float16 contexts [1, seq, cap_dim]. The CLIP is unloaded before
    return so the DiT DualMonitor can own VRAM.
    """
    if not os.path.isfile(clip_path):
        raise FileNotFoundError(f"--clip_path not found: {clip_path}")
    saved_argv = _clear_argv_for_comfy()
    try:
        _ensure_comfyui_on_sys_path(comfy_path)
        _install_torchaudio_stub()
        import comfy.options  # noqa: E402

        comfy.options.enable_args_parsing(False)
        import comfy.model_management as mm  # noqa: E402
        import comfy.sd  # noqa: E402

        mm.get_torch_device()
        print(f"  [Card 1 calib] Loading CLIP: {clip_path}")
        clip = comfy.sd.load_clip(
            ckpt_paths=[clip_path],
            embedding_directory=None,
            model_options={
                "load_device": torch.device("cpu"),
                "offload_device": torch.device("cpu"),
                "initial_device": torch.device("cpu"),
            },
        )
        bank: list[torch.Tensor] = []
        for i, prompt in enumerate(prompts):
            tokens = clip.tokenize(prompt)
            conds = clip.encode_from_tokens_scheduled(tokens)
            if not conds:
                raise RuntimeError(
                    f"CLIP encode returned empty conditioning for calib sample {i}"
                )
            cond_t = conds[0][0]
            if not torch.is_tensor(cond_t):
                raise RuntimeError(
                    f"CLIP cond is not a tensor (sample {i}): {type(cond_t)!r}"
                )
            if cond_t.ndim == 2:
                cond_t = cond_t.unsqueeze(0)
            if cond_t.ndim != 3:
                raise RuntimeError(
                    "CLIP context expected 3D (B, seq, cap_dim), got shape "
                    f"{tuple(cond_t.shape)} (sample {i})"
                )
            bank.append(cond_t.detach().to(dtype=torch.float16).cpu())
            print(
                f"  [Card 1 calib] CLIP encoded {i + 1}/{len(prompts)} "
                f"shape={tuple(cond_t.shape)}"
            )
        if getattr(clip, "cond_stage_model", None) is not None:
            clip.cond_stage_model.cpu()
        if getattr(clip, "patcher", None) is not None:
            mm.unload_model_and_clones(clip.patcher)
        del clip
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            "  [Card 1 calib] CLIP unloaded; real contexts on CPU for DiT DualMonitor"
        )
        return bank
    finally:
        _restore_argv(saved_argv)


_DEFAULT_GROUPSIZE = 256

# Kitchen model_type → (BLACKLIST, FP8_LAYERS) — Z-Image only
# (same strings as convert_to_nvfp4_node.py)
_Z_IMAGE_PROFILES: dict[str, tuple[list[str], list[str]]] = {
    "Z-Image-Turbo": (
        [
            "cap_embedder",
            "x_embedder",
            "noise_refiner",
            "context_refiner",
            "t_embedder",
            "final_layer",
        ],
        [],
    ),
    "Z-Image-Base": (
        [
            "attention",
            "adaLN_modulation",
            "norm",
            "final_layer",
            "cap_embedder",
            "x_embedder",
            "noise_refiner",
            "context_refiner",
            "t_embedder",
        ],
        [],
    ),
}

_DEFAULT_MODEL_TYPE = "Z-Image-Turbo"

_NON_DIFFUSION_MARKERS: tuple[str, ...] = (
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


def _is_non_diffusion_key(key: str) -> bool:
    return any(marker in key for marker in _NON_DIFFUSION_MARKERS)


def _find_z_image_key_prefix(state_dict) -> str:
    """Lumina2 / NextDiT / Z-Image signature (ComfyUI model_detection).

    Requires cap_embedder.1.weight and noise_refiner.0 attention
    (k_norm or fused qkv) under a known diffusion prefix.
    """
    for prefix in ("model.diffusion_model.", "diffusion_model.", ""):
        cap = f"{prefix}cap_embedder.1.weight"
        if cap not in state_dict:
            continue
        k_norm = f"{prefix}noise_refiner.0.attention.k_norm.weight"
        qkv = f"{prefix}noise_refiner.0.attention.qkv.weight"
        if k_norm in state_dict or qkv in state_dict:
            return prefix
    raise ValueError(
        "Not a Z-Image / ZIT (NextDiT / Lumina2) checkpoint: missing "
        "cap_embedder.1.weight + noise_refiner.0.attention.(k_norm|qkv).weight "
        "(under model.diffusion_model. / diffusion_model. / root)."
    )


def _meta_base_key(base_k_file: str) -> str:
    if "model.diffusion_model." in base_k_file:
        return base_k_file.split("model.diffusion_model.")[-1]
    if "diffusion_model." in base_k_file:
        return base_k_file.split("diffusion_model.")[-1]
    return base_k_file


def convert_to_nvfp4(
    input_path: str,
    output_path: str,
    device: str,
    model_type: str = _DEFAULT_MODEL_TYPE,
    enable_convrot: bool = True,
    group_size: int = _DEFAULT_GROUPSIZE,
    bias_correction: bool = False,
    calib_file: str | None = None,
    clip_path: str | None = None,
    comfy_path: str | None = None,
    num_calib_samples: int = 32,
    num_inference_steps: int = 25,
):
    if model_type not in _Z_IMAGE_PROFILES:
        raise ValueError(
            f"Unknown model_type={model_type!r}; "
            f"choose from {sorted(_Z_IMAGE_PROFILES)}"
        )
    blacklist, fp8_layers = _Z_IMAGE_PROFILES[model_type]

    rot_tag = "FULL ConvRot NVFP4" if enable_convrot else "plain NVFP4"
    print(f"Mode {model_type} | device={device} | {rot_tag} (Z-Image-only)")
    if enable_convrot:
        print(
            f"  [ConvRot] ON | preferred groupsize={int(group_size)} "
            f"(Linear 2D; skip rotate when in_features has no power-of-4 group)"
        )
    else:
        print("  [ConvRot] OFF | plain Kitchen NVFP4 packs only")

    act_mean_dict: dict[str, torch.Tensor] = {}
    bias_corr_pending: dict[str, torch.Tensor] = {}
    n_bias_corr = 0
    bias_corr_skipped_no_act = 0
    bias_corr_skipped_bad_shape = 0
    bias_corr_skipped_no_bias = 0
    if bias_correction:
        if not calib_file:
            raise ValueError("--bias_correction requires --calib_file")
        if not clip_path:
            raise ValueError("--bias_correction requires --clip_path")
        if not comfy_path:
            raise ValueError("--bias_correction requires --comfy_path")
        if device != "cuda":
            raise ValueError("--bias_correction requires --device cuda")
        print("\n[Card 1] Running DualMonitor calibration (FP16 acts)...")
        act_mean_dict = run_card1_calib(
            model_path=input_path,
            clip_path=clip_path,
            comfy_path=comfy_path,
            calib_file=calib_file,
            num_samples=num_calib_samples,
            num_inference_steps=num_inference_steps,
        )
        print(
            f"[Card 1] act_mean for {len(act_mean_dict)} Linear modules "
            f"(keyed by module name = _meta_base_key)"
        )
        if enable_convrot:
            print(
                "[Card 1] WARN: ConvRot ON — DualMonitor acts are pre-rotation; "
                "bias uses post-rotation w_for_q vs W_q (same as Krea2)."
            )

    sd = load_file(input_path)
    prefix = _find_z_image_key_prefix(sd)
    print(f"Detected Z-Image key prefix: {prefix!r}")

    # Structural summary (helps audit Turbo vs Base choice)
    n_layers = sum(
        1
        for k in sd
        if k.startswith(f"{prefix}layers.") and k.endswith(".feed_forward.w1.weight")
    )
    has_noise = any(f"{prefix}noise_refiner." in k for k in sd)
    has_ctx = any(f"{prefix}context_refiner." in k for k in sd)
    print(
        f"Structure: layers(w1)={n_layers} "
        f"noise_refiner={has_noise} context_refiner={has_ctx}"
    )
    if model_type == "Z-Image-Base":
        print(
            "[!] Z-Image-Base Kitchen blacklist also matches layers.*.attention / "
            "adaLN_modulation / norm — NVFP4 candidates shrink to feed_forward "
            "2D weights mainly. ZIT / Turbo UNets usually want Z-Image-Turbo."
        )

    quant_map = {"format_version": "1.0", "layers": {}}
    new_sd: dict[str, torch.Tensor] = {}
    n_nvfp4 = 0
    n_convrot = 0
    n_plain_nvfp4 = 0
    n_bf16 = 0

    print(f"Converting ({len(sd)} tensors)...")
    for k, v in tqdm(list(sd.items())):
        if any(name in k for name in blacklist):
            new_sd[k] = v.to(dtype=torch.bfloat16)
            n_bf16 += 1
            continue

        if _is_non_diffusion_key(k):
            new_sd[k] = v.to(dtype=torch.bfloat16)
            n_bf16 += 1
            continue

        if v.ndim == 2 and ".weight" in k:
            base_k_file = k.replace(".weight", "")
            base_k_meta = _meta_base_key(base_k_file)
            v_tensor = v.to(device=device, dtype=torch.bfloat16)

            if fp8_layers and any(name in k for name in fp8_layers):
                import comfy_kitchen as ck

                weight_scale = (
                    (v_tensor.abs().max() / 448.0).clamp(min=1e-12).float()
                )
                weight_quantized = ck.quantize_per_tensor_fp8(v_tensor, weight_scale)
                new_sd[k] = weight_quantized.cpu()
                new_sd[f"{base_k_file}.weight_scale"] = weight_scale.to(
                    torch.bfloat16
                ).cpu()
                quant_map["layers"][base_k_meta] = {"format": "float8_e4m3fn"}
                if device == "cuda":
                    del v_tensor
                continue

            used_gs = None
            do_rotate = False
            w_for_q = v_tensor
            if enable_convrot:
                used_gs = convrot_group_size_for_features(
                    int(v_tensor.shape[1]), int(group_size)
                )
                if used_gs is not None:
                    h_matrix = build_hadamard(
                        int(used_gs), device="cpu", dtype=torch.float32
                    )
                    w_rot = rotate_weight(
                        v_tensor.float().cpu(), h_matrix, int(used_gs)
                    )
                    w_for_q = w_rot.to(device=device, dtype=torch.bfloat16)
                    do_rotate = True

            try:
                qdata, params = TensorCoreNVFP4Layout.quantize(w_for_q)
                tensors = TensorCoreNVFP4Layout.state_dict_tensors(qdata, params)
                for suffix, tensor in tensors.items():
                    new_sd[f"{base_k_file}.weight{suffix}"] = tensor.cpu()
                if do_rotate and used_gs is not None:
                    quant_map["layers"][base_k_meta] = {
                        "format": "nvfp4",
                        "convrot": True,
                        "convrot_groupsize": int(used_gs),
                    }
                    n_convrot += 1
                else:
                    quant_map["layers"][base_k_meta] = {"format": "nvfp4"}
                    n_plain_nvfp4 += 1
                n_nvfp4 += 1

                # Card 1: accumulate bias delta while w_for_q (pre-quant) still lives.
                if bias_correction and act_mean_dict is not None:
                    act_mean = act_mean_dict.get(base_k_meta)
                    if act_mean is None:
                        bias_corr_skipped_no_act += 1
                    else:
                        weight_dq = _dequant_nvfp4(qdata, params)
                        if weight_dq is None:
                            bias_corr_skipped_bad_shape += 1
                        else:
                            delta = compute_nvfp4_bias_delta(
                                w_for_q.float(), weight_dq, act_mean
                            )
                            if delta is None:
                                bias_corr_skipped_bad_shape += 1
                            else:
                                bias_corr_pending[base_k_file] = (
                                    (-delta).detach().float().cpu()
                                )
            except Exception:
                new_sd[k] = v.to(dtype=torch.bfloat16)
                n_bf16 += 1

            if device == "cuda":
                if do_rotate:
                    del w_for_q
                del v_tensor
        else:
            new_sd[k] = v.to(dtype=torch.bfloat16)
            n_bf16 += 1

    if bias_correction and bias_corr_pending:
        print(
            f"\n[Bias Correction] Applying deltas to {len(bias_corr_pending)} "
            f"NVFP4 Linear layers (Card 1)..."
        )
        for base_k_file, delta in bias_corr_pending.items():
            bias_key = f"{base_k_file}.bias"
            if bias_key not in new_sd:
                bias_corr_skipped_no_bias += 1
                continue
            bias = new_sd[bias_key]
            corrected = bias.float() + delta.to(
                device=bias.device, dtype=torch.float32
            )
            new_sd[bias_key] = corrected.to(dtype=bias.dtype)
            n_bias_corr += 1
        print(
            f"  [Bias Correction] applied={n_bias_corr}, "
            f"no_bias={bias_corr_skipped_no_bias}, "
            f"no_act={bias_corr_skipped_no_act}, "
            f"bad_shape={bias_corr_skipped_bad_shape}"
        )
    elif bias_correction:
        print(
            f"  [Bias Correction] No deltas pending "
            f"(no_act={bias_corr_skipped_no_act}, "
            f"bad_shape={bias_corr_skipped_bad_shape})"
        )

    final_metadata = OrderedDict()
    final_metadata["_quantization_metadata"] = json.dumps(quant_map)
    by_tag = (
        "ComfyUI Kitchen NVFP4 Converter (Z-Image ConvRot)"
        if enable_convrot
        else "ComfyUI Kitchen NVFP4 Converter (Z-Image-only)"
    )
    final_metadata["converted_by"] = by_tag
    final_metadata["converter_url"] = (
        "https://github.com/tritant/ComfyUI_Kitchen_nvfp4_Converter"
    )
    final_metadata["hswq_model"] = "z_image"
    final_metadata["hswq_kitchen_profile"] = model_type
    final_metadata["hswq_nvfp4_convrot"] = "1" if enable_convrot else "0"

    print(f"Saving | Type: {model_type} | Path: {output_path}")
    save_file(new_sd, output_path, metadata=final_metadata)
    total_bytes = os.path.getsize(output_path)
    print(f"Done. Size: {round(total_bytes / (1024**3), 2)} GiB")
    print(f"NVFP4 layers in metadata: {len(quant_map['layers'])}")
    print(f"  counted nvfp4 packs={n_nvfp4} | bf16 keep tensors={n_bf16}")
    print(f"FULL ConvRot enabled: {enable_convrot}")
    if enable_convrot:
        print(
            f"  ConvRot NVFP4 Linear: {n_convrot}, "
            f"plain NVFP4 (no group): {n_plain_nvfp4}"
        )

    del sd
    del new_sd
    del quant_map
    _release_vram("after native Z-Image NVFP4 convert save")


def _release_vram(label: str = "post-convert") -> None:
    print(f"[*] Releasing VRAM ({label})...")
    gc.collect()
    if not torch.cuda.is_available():
        print(f"[*] VRAM clear ({label}): CUDA not available")
        return
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        torch.cuda.ipc_collect()
    except Exception:
        pass
    try:
        alloc_mib = torch.cuda.memory_allocated() / (1024 ** 2)
        reserv_mib = torch.cuda.memory_reserved() / (1024 ** 2)
        print(
            f"[*] VRAM clear ({label}): "
            f"allocated={alloc_mib:.1f} MiB reserved={reserv_mib:.1f} MiB"
        )
    except Exception:
        print(f"[*] VRAM clear ({label}): done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Z-Image / ZIT NVFP4 convert with FULL ConvRot (Linear) ON by default. "
            "Kitchen pack + offline Hadamard + convrot stamp in "
            "_quantization_metadata. Use --no-convrot for plain Kitchen NVFP4. "
            "Optional Card 1 (--bias_correction): DualMonitor act_mean + "
            "bias += -(W_q-W)@mu_x. Refuses non-Z-Image checkpoints. "
            "Default profile Z-Image-Turbo. No chained SDXL NVFP4 bench."
        )
    )
    parser.add_argument(
        "--model",
        "--input",
        dest="model",
        type=str,
        required=True,
        help="Path to Z-Image / ZIT BF16/FP16 .safetensors",
    )
    parser.add_argument(
        "--output", type=str, required=True, help="Path to output .safetensors"
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default=_DEFAULT_MODEL_TYPE,
        choices=sorted(_Z_IMAGE_PROFILES.keys()),
        help=(
            "Kitchen Z-Image profile (default: Z-Image-Turbo; "
            "use Z-Image-Base only for Kitchen Base blacklist)"
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
        help="Quantize device",
    )
    parser.add_argument(
        "--no-convrot",
        dest="enable_convrot",
        action="store_false",
        help="Disable ConvRot; pack plain Kitchen NVFP4 only.",
    )
    parser.add_argument(
        "--group_size",
        type=int,
        default=_DEFAULT_GROUPSIZE,
        help=f"Preferred ConvRot Hadamard group size (default {_DEFAULT_GROUPSIZE}).",
    )
    parser.add_argument(
        "--bias_correction",
        action="store_true",
        help=(
            "Enable Card 1: DualMonitor act_mean calib + bias += -(W_q-W)@mu_x. "
            "Requires --calib_file, --clip_path, --comfy_path, --device cuda."
        ),
    )
    parser.add_argument(
        "--calib_file",
        type=str,
        default=None,
        help="JSONL prompts for Card 1 DualMonitor (required with --bias_correction)",
    )
    parser.add_argument(
        "--clip_path",
        type=str,
        default=None,
        help="Qwen3-4B TE .safetensors for Card 1 (required with --bias_correction)",
    )
    parser.add_argument(
        "--comfy_path",
        type=str,
        default=None,
        help="ComfyUI root for Card 1 (required with --bias_correction)",
    )
    parser.add_argument(
        "--num_calib_samples",
        type=int,
        default=4,
        help="Card 1 DualMonitor prompt count (default 4)",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=8,
        help="Card 1 sample_euler steps (default 8)",
    )
    parser.set_defaults(enable_convrot=True)
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        sys.exit(1)

    convert_to_nvfp4(
        args.model,
        args.output,
        device=str(args.device),
        model_type=str(args.model_type),
        enable_convrot=bool(args.enable_convrot),
        group_size=int(args.group_size),
        bias_correction=bool(args.bias_correction),
        calib_file=args.calib_file,
        clip_path=args.clip_path,
        comfy_path=args.comfy_path,
        num_calib_samples=int(args.num_calib_samples),
        num_inference_steps=int(args.num_inference_steps),
    )
