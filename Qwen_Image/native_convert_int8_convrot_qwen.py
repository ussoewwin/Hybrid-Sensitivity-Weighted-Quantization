"""Qwen Image Edit DiT INT8 convert + Card 1 Bias Correction + Card 3 per-channel.

Pack:
  default              symmetric per-tensor (amax / 127)
  --per_channel_int8   per-out-channel scale (Card 3)

Card 1 (--bias_correction):
  self-contained DualMonitor calib: the diffusion model runs under real Comfy
  CLIP conditioning built from --calib_file prompts (--clip_path / --comfy_path
  required; the CLIP is unloaded after encoding). No import of any other script
  in this repository.
  mu_x = DualMonitor.channel_act_mean; bias += -(W_q - W) @ mu_x
  ALWAYS applied to every INT8 Linear/Conv that has act_mean (full Card 1).
  Calib defaults: samples=32, steps=25.
  Format tag stays int8_tensorwise.

This script is the FULL ConvRot converter (default ON):
  Linear + Conv2d when in_dim divisible by a power-of-4 group size —
  rotate + per-channel scale + comfy_quant.convrot stamp.
  Linear: kitchen online act rotate. Conv2d: HSWQ INT8 Conv2d online rotate
  (Params.convrot cleared at load; 4D kitchen dequant is 2D-only).
  Never scalar+stamp on ConvRot layers. Use --no-convrot only to pack plain INT8.

Post-convert bench (default ON): after save, subprocess
  benchmark/qwen_image_edit_traj_compare.py (--fp16 <input> --int8 <output>
  --clip_path --comfy_path; tokenizer from ComfyUI-bundled qwen25_tokenizer;
  steps / seeds / cfg / sampler are the script defaults). Pass --no-bench to skip.
"""
from __future__ import annotations

import argparse
import gc
import importlib.machinery
import json
import math
import os
import subprocess
import sys
import types

import torch
from safetensors.torch import load_file, save_file
from tqdm import tqdm

_DEFAULT_GROUPSIZE = 256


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


_HADAMARD_CACHE = {}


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




def _default_repo_root() -> str:
    """Directory that holds the ComfyUI-master reference checkout."""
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


def _install_comfy_optional_stubs() -> None:
    """comfy_aimdo / psutil fallbacks when the runtime lacks either package."""
    try:
        import comfy_aimdo  # noqa: F401
    except Exception:
        _stub_mod("comfy_aimdo", is_package=True)
        sys.modules["comfy_aimdo.filter"] = _stub_mod("comfy_aimdo.filter")
        sys.modules["comfy_aimdo.filter"].filter_modules = lambda *a, **k: None
    try:
        import psutil  # noqa: F401
    except Exception:

        class _VM:
            total = 64 * 1024**3
            available = 32 * 1024**3

        class _Proc:
            def memory_info(self):
                return types.SimpleNamespace(rss=0)

            def memory_full_info(self):
                return types.SimpleNamespace(uss=0)

            def cpu_percent(self, interval=None):
                return 0.0

            def num_threads(self):
                return 1

        ps = _stub_mod("psutil")
        ps.virtual_memory = lambda: _VM()
        ps.Process = lambda: _Proc()
        sys.modules["psutil"] = ps


def _clear_argv_for_comfy():
    saved = list(sys.argv)
    sys.argv = [sys.argv[0]]
    return saved


def _restore_argv(saved):
    sys.argv = saved


class DualMonitor:
    """Per-layer act moments for Card 1 bias correction."""

    def __init__(self):
        self.output_sum = 0.0
        self.output_sq_sum = 0.0
        self.count = 0
        self.channel_importance = None
        self.channel_act_mean = None
        self.channel_act_sq_mean = None

    def update(self, input_tensor, output_tensor, module, weight: float = 1.0):
        with torch.no_grad():
            out_detached = output_tensor.detach().float()
            out_clamped = torch.clamp(out_detached, -65504.0, 65504.0)
            mean_val = out_clamped.mean().item()
            sq_mean_val = (out_clamped ** 2).mean().item()
            if math.isfinite(mean_val) and math.isfinite(sq_mean_val):
                self.output_sum += mean_val
                self.output_sq_sum += sq_mean_val
            inp_detached = input_tensor.detach().float()
            is_conv2d = isinstance(module, torch.nn.Conv2d)
            if is_conv2d and inp_detached.dim() == 4:
                reduce_dims = (0, 2, 3)
            elif inp_detached.dim() >= 2:
                reduce_dims = tuple(range(inp_detached.dim() - 1))
            else:
                current_imp = torch.ones(
                    1, device=inp_detached.device, dtype=torch.float32
                )
                current_act = torch.zeros(
                    1, device=inp_detached.device, dtype=torch.float32
                )
                current_sq = torch.ones(
                    1, device=inp_detached.device, dtype=torch.float32
                )
                reduce_dims = None
            if reduce_dims is not None:
                current_imp = inp_detached.abs().mean(dim=reduce_dims)
                current_act = inp_detached.mean(dim=reduce_dims)
                current_sq = (inp_detached ** 2).mean(dim=reduce_dims)
            w = float(weight)
            self.output_sum *= self.count / max(self.count + w, 1e-12)
            self.output_sq_sum *= self.count / max(self.count + w, 1e-12)
            self.output_sum += mean_val * w
            self.output_sq_sum += sq_mean_val * w
            if self.channel_importance is None:
                self.channel_importance = current_imp
                self.channel_act_mean = current_act
                self.channel_act_sq_mean = current_sq
            elif current_imp.shape == self.channel_importance.shape:
                self.channel_importance = (
                    self.channel_importance * self.count + current_imp * w
                ) / (self.count + w)
                self.channel_act_mean = (
                    self.channel_act_mean * self.count + current_act * w
                ) / (self.count + w)
                self.channel_act_sq_mean = (
                    self.channel_act_sq_mean * self.count + current_sq * w
                ) / (self.count + w)
            self.count += w


dual_monitors: dict[str, DualMonitor] = {}


def hook_fn(module, input, output, name):
    if name not in dual_monitors:
        dual_monitors[name] = DualMonitor()
    dual_monitors[name].update(input[0], output, module)


def compute_int8_bias_delta(weight_fp, weight_dq, act_mean):
    """bias_delta ≈ (W_q - W) contracted with per-input-channel E[x]."""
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


def _cond_to_cpu(conds):
    """Detach a Comfy conditioning structure onto CPU tensors."""
    if torch.is_tensor(conds):
        return conds.detach().cpu()
    if isinstance(conds, (list, tuple)):
        return type(conds)(_cond_to_cpu(c) for c in conds)
    return conds


def _encode_comfy_quant(config: dict) -> torch.Tensor:
    return torch.tensor(
        list(json.dumps(config, separators=(",", ":")).encode("utf-8")),
        dtype=torch.uint8,
    )


def pack_tensorwise(weight: torch.Tensor):
    """Symmetric per-tensor INT8: scale = amax / 127."""
    w = weight.float()
    amax = max(float(w.abs().max().item()), 1e-6)
    scale = amax / 127.0
    q = (w / scale).round().clamp(-127, 127).to(torch.int8)
    return q, torch.tensor(scale, dtype=torch.float32)


def pack_channelwise(weight: torch.Tensor):
    """Per-out-channel INT8 (Card 3 shape for kitchen dequant)."""
    w = weight.float()
    reduce_dims = tuple(range(1, w.dim()))
    amax = torch.clamp(w.abs().amax(dim=reduce_dims).reshape(-1), min=1e-6)
    scale = amax / 127.0
    if w.dim() == 4:
        scale_view = scale.view(-1, 1, 1, 1)
        amax_view = amax.view(-1, 1, 1, 1)
    elif w.dim() == 2:
        scale_view = scale.view(-1, 1)
        amax_view = amax.view(-1, 1)
    else:
        raise ValueError(f"unsupported weight ndim={w.dim()} for --per_channel_int8")
    clamped = torch.clamp(w, -amax_view, amax_view)
    q = (clamped / scale_view).round().clamp(-127, 127).to(torch.int8)
    return q, scale_view.to(dtype=torch.float32)


def run_card1_calib(
    *,
    input_path: str,
    calib_file: str,
    clip_path: str,
    comfy_path: str | None = None,
    num_calib_samples: int,
    num_inference_steps: int,
    device: str,
):
    """Card 1 only: real CLIP conditioning + DualMonitor → channel_act_mean.

    Self-contained: the diffusion model runs under Comfy CLIP conditioning
    built from the --calib_file prompts. No import of any other script in this
    repository.
    """
    if not str(device).startswith("cuda"):
        raise RuntimeError("Card 1 calibration requires CUDA.")
    if not os.path.isfile(calib_file):
        raise FileNotFoundError(f"calib_file not found: {calib_file}")

    print("Preparing calibration data...")
    with open(calib_file, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f.readlines() if line.strip()]
    if not prompts:
        raise RuntimeError(f"calib_file is empty: {calib_file}")
    if len(prompts) < num_calib_samples:
        prompts = (prompts * (num_calib_samples // len(prompts) + 1))[
            :num_calib_samples
        ]
    else:
        prompts = prompts[:num_calib_samples]

    conditioning_bank, empty_conds = _encode_qwen_calib_conditioning(
        clip_path=clip_path,
        prompts=prompts,
        comfy_path=comfy_path,
    )

    saved_argv = _clear_argv_for_comfy()
    try:
        _ensure_comfyui_on_sys_path(comfy_path)
        _install_comfy_optional_stubs()
        _install_torchaudio_stub()
        import comfy.options  # noqa: E402

        comfy.options.enable_args_parsing(False)
        import comfy.model_management as mm  # noqa: E402
        import comfy.sample as comfy_sample  # noqa: E402
        import comfy.sd  # noqa: E402

        mm.get_torch_device()
        model = comfy.sd.load_diffusion_model(input_path, {})

        print("Preparing calibration (DualMonitor hooks; Card 1 act means)...")
        dual_monitors.clear()
        handles = []
        diffusion = model.model.diffusion_model
        for name, module in diffusion.named_modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                handles.append(
                    module.register_forward_hook(
                        lambda m, i, o, n=name: hook_fn(m, i, o, n)
                    )
                )

        print(
            f"Running calibration ({num_calib_samples} samples, "
            f"{num_inference_steps} steps)..."
        )
        if num_calib_samples != 32 or num_inference_steps != 25:
            print(
                "  [WARN] The r32 recipe is num_calib_samples=32, "
                "num_inference_steps=25. current args differ."
            )
        latent = torch.zeros(
            [1, 16, 1024 // 8, 1024 // 8], device=mm.intermediate_device()
        )
        latent = comfy_sample.fix_empty_latent_channels(model, latent)

        for i, prompt in enumerate(prompts):
            seed = 42 + i
            print(f"\nSample {i + 1}/{num_calib_samples}: {prompt[:50]}...")
            noise = comfy_sample.prepare_noise(latent, seed, None)
            with torch.no_grad():
                comfy_sample.sample(
                    model,
                    noise,
                    int(num_inference_steps),
                    2.5,
                    "euler",
                    "simple",
                    conditioning_bank[i],
                    empty_conds,
                    latent,
                    denoise=1.0,
                    disable_noise=False,
                    start_step=None,
                    last_step=None,
                    force_full_denoise=False,
                    noise_mask=None,
                    disable_pbar=False,
                    seed=seed,
                )
            if (i + 1) % 10 == 0:
                gc.collect()
                torch.cuda.empty_cache()
        for h in handles:
            h.remove()

        act_mean_dict = {}
        for name, mon in dual_monitors.items():
            if mon.channel_act_mean is not None:
                act_mean_dict[name] = mon.channel_act_mean.detach().float().cpu()
        print(
            f"  [Card 1 DualMonitor] act_mean layers={len(act_mean_dict)} "
            f"(full Card 1; no VETO; no Approach A)"
        )

        mm.unload_all_models()
        mm.soft_empty_cache()
        dual_monitors.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"act_mean_dict": act_mean_dict}
    finally:
        _restore_argv(saved_argv)


def _encode_qwen_calib_conditioning(
    *,
    clip_path: str,
    prompts: list[str],
    comfy_path: str | None = None,
) -> tuple[list[object], object]:
    """Encode each calib prompt (and the empty negative) with the Comfy CLIP
    loader. Returns (bank, empty_conds) as CPU conditioning structures. The
    CLIP is unloaded before return so the DiT DualMonitor can own VRAM.
    """
    if not os.path.isfile(clip_path):
        raise FileNotFoundError(f"--clip_path not found: {clip_path}")
    saved_argv = _clear_argv_for_comfy()
    try:
        _ensure_comfyui_on_sys_path(comfy_path)
        _install_comfy_optional_stubs()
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
        bank: list[object] = []
        for i, prompt in enumerate(prompts):
            tokens = clip.tokenize(prompt)
            conds = clip.encode_from_tokens_scheduled(tokens)
            if not conds:
                raise RuntimeError(
                    f"CLIP encode returned empty conditioning for calib sample {i}"
                )
            bank.append(_cond_to_cpu(conds))
            print(f"  [Card 1 calib] CLIP encoded {i + 1}/{len(prompts)}")
        tokens = clip.tokenize("")
        empty = _cond_to_cpu(clip.encode_from_tokens_scheduled(tokens))
        if getattr(clip, "cond_stage_model", None) is not None:
            clip.cond_stage_model.cpu()
        if getattr(clip, "patcher", None) is not None:
            mm.unload_model_and_clones(clip.patcher)
        del clip
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            "  [Card 1 calib] CLIP unloaded; real conditioning on CPU for DiT DualMonitor"
        )
        return bank, empty
    finally:
        _restore_argv(saved_argv)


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


def run_post_convert_qi_int8_bench(
    *,
    script_dir: str,
    fp16_path: str,
    int8_path: str,
    clip_path: str,
    comfy_path: str,
    vae_path: str | None = None,
) -> int:
    """After save: subprocess benchmark/qwen_image_edit_traj_compare.py with its defaults.

    Bench argv: --fp16 <input> --int8 <INT8> --clip_path --comfy_path.
    Steps (25), the fixed 25-seed set, cfg, sampler and scheduler are the
    script's defaults, i.e. the same values as the node's in-node benchmark.
    --attention stays at the script default (sdpa).
    Tokenizer comes from ComfyUI-bundled qwen25_tokenizer under --comfy_path.
    """
    bench_script = os.path.join(
        script_dir, "benchmark", "qwen_image_edit_traj_compare.py"
    )
    if not os.path.isfile(bench_script):
        print(f"[FATAL] Post-convert bench script not found: {bench_script}")
        return 1
    if vae_path:
        print(
            "[FATAL] Post-convert bench takes no --vae: "
            "benchmark/qwen_image_edit_traj_compare.py compares latents only"
        )
        return 1
    if not os.path.isfile(fp16_path):
        print(f"[FATAL] Post-convert bench: FP16 (--model) missing: {fp16_path}")
        return 1
    if not os.path.isfile(int8_path):
        print(
            f"[FATAL] Post-convert bench: INT8 (--output) missing: {int8_path}"
        )
        return 1
    if not clip_path or not os.path.isfile(clip_path):
        print(f"[FATAL] Post-convert bench: --clip_path missing: {clip_path}")
        return 1
    if not comfy_path or not os.path.isdir(comfy_path):
        print(
            f"[FATAL] Post-convert bench: --comfy_path missing: {comfy_path}"
        )
        return 1
    if vae_path and not os.path.isfile(vae_path):
        print(f"[FATAL] Post-convert bench: --vae missing: {vae_path}")
        return 1

    _release_vram("pre-qwen_image_edit_traj_compare subprocess")

    cmd = [
        sys.executable,
        bench_script,
        "--fp16",
        fp16_path,
        "--int8",
        int8_path,
        "--clip_path",
        clip_path,
        "--comfy_path",
        comfy_path,
    ]

    print("=" * 60)
    print("[*] Post-convert QI INT8 bench: benchmark/qwen_image_edit_traj_compare.py (script defaults)")
    print("    " + " ".join(cmd))
    print("=" * 60)
    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


def convert_to_int8(
    input_path,
    output_path,
    per_channel_int8: bool = False,
    bias_correction: bool = False,
    calib_file: str | None = None,
    num_calib_samples: int = 32,
    num_inference_steps: int = 25,
    enable_convrot: bool = True,
    group_size: int = _DEFAULT_GROUPSIZE,
    clip_path: str | None = None,
    comfy_path: str | None = None,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    act_mean_dict = {}
    h_matrix = None
    convrot_linear = 0
    convrot_conv2d = 0

    if enable_convrot:
        print(
            f"  [ConvRot] FULL ON | Linear + Conv2d "
            f"(preferred groupsize={group_size}; adaptive power-of-4 divisor)"
        )
        if bias_correction:
            print(
                "  [ConvRot] WARN: Card 1 DualMonitor means are from unrotated float UNet; "
                "BC uses rotated W vs W_q (approximate for ConvRot)"
            )

    if bias_correction:
        if not calib_file:
            raise ValueError("--bias_correction requires --calib_file")
        if not clip_path:
            raise ValueError("--bias_correction requires --clip_path")
        if not comfy_path:
            raise ValueError("--bias_correction requires --comfy_path")
        if not os.path.isfile(calib_file):
            raise FileNotFoundError(f"calib_file not found: {calib_file}")
        print(
            "  [Bias Correction Card 1] ON | ALL INT8 Linear+Conv | "
            "DualMonitor calib (steps=25) | "
            "mu_x = DualMonitor.channel_act_mean | "
            "bias += -(W_q - W) @ mu_x | "
            "no Approach A / no top_ratio gate"
        )
        calib = run_card1_calib(
            input_path=input_path,
            calib_file=calib_file,
            clip_path=clip_path,
            comfy_path=comfy_path,
            num_calib_samples=int(num_calib_samples),
            num_inference_steps=int(num_inference_steps),
            device=device,
        )
        act_mean_dict = calib["act_mean_dict"]
        print(
            f"  [Bias Correction] Captured act means for {len(act_mean_dict)} layers"
        )

    print(f"Loading model: {input_path}")
    state_dict = load_file(input_path)

    new_state_dict = {}
    quant_meta_layers = {}
    converted_count = 0
    skipped_count = 0
    plain_int8_count = 0
    bias_corr_pending: dict[str, torch.Tensor] = {}
    bias_corr_applied = 0
    bias_corr_skipped_no_bias = 0
    bias_corr_skipped_no_act = 0
    bias_corr_skipped_bad_shape = 0
    mode = "per-channel" if per_channel_int8 else "tensorwise"
    rot_tag = " + ConvRot(Linear+Conv2d)" if enable_convrot else ""
    print(f"Converting UNet Linear/Conv weights to INT8 ({mode}{rot_tag}, amax/127)...")

    for key, tensor in tqdm(state_dict.items()):
        is_unet_matmul_weight = (
            (key.startswith("model.diffusion_model") or key.startswith("transformer_blocks") or key.startswith("img_in") or key.startswith("txt_in") or key.startswith("time_text_embed") or key.startswith("norm_out") or key.startswith("proj_out") or key.startswith("txt_norm"))
            and key.endswith(".weight")
            and tensor.ndim >= 2
        )
        if is_unet_matmul_weight and tensor.dtype in [
            torch.float16,
            torch.float32,
            torch.bfloat16,
        ]:
            if per_channel_int8:
                if tensor.ndim not in (2, 4):
                    new_state_dict[key] = tensor
                    skipped_count += 1
                    continue

            w_fp = tensor.float()
            used_gs = None
            if (
                enable_convrot
                and convrot_group_size_for_features is not None
                and build_hadamard is not None
            ):
                used_gs = convrot_group_size_for_features(int(w_fp.shape[1]), group_size)

            if used_gs is not None and tensor.ndim == 2 and rotate_weight is not None:
                h_matrix = build_hadamard(used_gs, device="cpu", dtype=torch.float32)
                w_fp = rotate_weight(w_fp, h_matrix, used_gs)
                q, scale = pack_channelwise(w_fp)
                quant_config = {
                    "format": "int8_tensorwise",
                    "convrot": True,
                    "convrot_groupsize": int(used_gs),
                }
                convrot_linear += 1
            elif (
                used_gs is not None
                and tensor.ndim == 4
                and rotate_weight_conv2d is not None
            ):
                h_matrix = build_hadamard(used_gs, device="cpu", dtype=torch.float32)
                w_fp = rotate_weight_conv2d(w_fp, h_matrix, used_gs)
                q, scale = pack_channelwise(w_fp)
                quant_config = {
                    "format": "int8_tensorwise",
                    "convrot": True,
                    "convrot_groupsize": int(used_gs),
                }
                convrot_conv2d += 1
            elif per_channel_int8:
                q, scale = pack_channelwise(w_fp)
                quant_config = {"format": "int8_tensorwise"}
                plain_int8_count += 1
            else:
                q, scale = pack_tensorwise(w_fp)
                quant_config = {"format": "int8_tensorwise"}
                plain_int8_count += 1
            weight_dq = q.float() * scale

            module_key = key[: -len(".weight")]
            new_state_dict[key] = q
            new_state_dict[f"{module_key}.weight_scale"] = scale
            new_state_dict[f"{module_key}.comfy_quant"] = _encode_comfy_quant(
                quant_config
            )
            quant_meta_layers[module_key] = dict(quant_config)
            converted_count += 1

            if bias_correction:
                inner_key = key
                for _prefix in (
                    "model.diffusion_model.",
                    "diffusion_model.",
                    "model.",
                ):
                    if key.startswith(_prefix):
                        inner_key = key[len(_prefix):]
                        break
                act_mean = act_mean_dict.get(inner_key[:-len(".weight")])
                if act_mean is None:
                    bias_corr_skipped_no_act += 1
                else:
                    # BC target weight = pre-quant float (rotated when ConvRot).
                    delta = compute_int8_bias_delta(w_fp, weight_dq, act_mean)
                    if delta is None:
                        bias_corr_skipped_bad_shape += 1
                    else:
                        bias_corr_pending[module_key] = (
                            (-delta).detach().float().cpu()
                        )
        else:
            new_state_dict[key] = tensor
            skipped_count += 1

    if bias_correction and bias_corr_pending:
        print(
            f"\n[Bias Correction] Applying deltas to {len(bias_corr_pending)} "
            f"INT8 Linear+Conv layers (full Card 1)..."
        )
        for module_key, delta in bias_corr_pending.items():
            bias_key = f"{module_key}.bias"
            if bias_key not in new_state_dict:
                bias_corr_skipped_no_bias += 1
                continue
            bias = new_state_dict[bias_key]
            corrected = bias.float() + delta.to(
                device=bias.device, dtype=torch.float32
            )
            new_state_dict[bias_key] = corrected.to(dtype=bias.dtype)
            bias_corr_applied += 1
        print(
            f"  [Bias Correction] applied={bias_corr_applied}, "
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

    metadata = {
        "_quantization_metadata": json.dumps(
            {"format_version": "1.0", "layers": quant_meta_layers}
        )
    }

    print(f"Saving to: {output_path}")
    print(f"Converted layers: {converted_count}, Kept layers: {skipped_count}")
    print(f"Per-channel INT8 (Card 3): {per_channel_int8}")
    print(f"Bias correction (Card 1): {bias_correction}")
    if bias_correction:
        print(f"  Bias-corrected INT8 layers: {bias_corr_applied}")
    print(f"ConvRot FULL (Linear+Conv2d): {enable_convrot}")
    if enable_convrot:
        print(
            f"  ConvRot Linear: {convrot_linear}, ConvRot Conv2d: {convrot_conv2d}, "
            f"plain INT8 (no eligible group size): {plain_int8_count}"
        )
    else:
        print(f"  plain INT8: {plain_int8_count}")

    save_file(new_state_dict, output_path, metadata=metadata)
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "UNet INT8 convert with FULL ConvRot (Linear+Conv2d) ON by default. "
            "Card 1 = --bias_correction. Card 3 = --per_channel_int8 for non-ConvRot "
            "plain packs. Use --no-convrot for plain INT8 only. No Approach A / no VETO."
        )
    )
    parser.add_argument(
        "--model",
        "--input",
        dest="model",
        type=str,
        required=True,
        help="Path to input .safetensors",
    )
    parser.add_argument("--output", type=str, required=True, help="Path to output .safetensors")
    parser.add_argument(
        "--per_channel_int8",
        action="store_true",
        help=(
            "Card 3: per-out-channel amax/scale (Linear (O,1), Conv (O,1,1,1)). "
            "Default is symmetric per-tensor. Format tag stays int8_tensorwise."
        ),
    )
    parser.add_argument(
        "--bias_correction",
        action="store_true",
        help=(
            "Card 1 ON: DualMonitor calib; bias += -(W_q - W) @ mu_x on ALL "
            "INT8 Linear+Conv (no top_ratio gate). Calib steps default 25. "
            "Requires --calib_file."
        ),
    )
    parser.add_argument(
        "--calib_file",
        type=str,
        default=None,
        help="Path to calibration prompts text file (required with --bias_correction)",
    )
    parser.add_argument(
        "--num_calib_samples",
        type=int,
        default=32,
        help="Calibration samples (recommended: 32)",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=25,
        help="Denoising steps per calib sample (default 25)",
    )
    parser.add_argument(
        "--convrot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "FULL ConvRot on Linear+Conv2d when in_dim divisible by a power-of-4 "
            "group size: rotate + per-channel scale + stamp. Linear=kitchen online; "
            "Conv2d=HSWQ INT8 online act rotate. Default ON; pass --no-convrot for plain."
        ),
    )
    parser.add_argument(
        "--groupsize",
        type=int,
        default=_DEFAULT_GROUPSIZE,
        help=f"ConvRot Hadamard group size (power of 4, default {_DEFAULT_GROUPSIZE})",
    )
    parser.add_argument(
        "--clip_path",
        type=str,
        default=None,
        help=(
            "Qwen3-4B text encoder path (required when --bench or "
            "--bias_correction; no auto-discovery)"
        ),
    )
    parser.add_argument(
        "--comfy_path",
        type=str,
        default=None,
        help=(
            "ComfyUI root path (required when --bench or --bias_correction; "
            "no auto-discovery)"
        ),
    )
    parser.add_argument(
        "--vae",
        type=str,
        default=None,
        help=(
            "Not accepted: benchmark/qwen_image_edit_traj_compare.py compares "
            "latents and takes no --vae"
        ),
    )
    parser.add_argument(
        "--bench",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After save, run benchmark/qwen_image_edit_traj_compare.py with its "
            "defaults (requires --clip_path/--comfy_path; steps 25, the fixed 25 seeds). "
            "Pass --no-bench to skip."
        ),
    )
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        sys.exit(1)
    if args.bias_correction:
        if not args.calib_file:
            print("Error: --bias_correction requires --calib_file")
            sys.exit(1)
        if not args.clip_path:
            print("Error: --bias_correction requires --clip_path")
            sys.exit(1)
        if not args.comfy_path:
            print("Error: --bias_correction requires --comfy_path")
            sys.exit(1)
        if not os.path.isfile(args.calib_file):
            print(f"Error: --calib_file not found: {args.calib_file}")
            sys.exit(1)
    if args.groupsize < 4 or (args.groupsize & (args.groupsize - 1)) != 0:
        print(f"Error: --groupsize must be a power of 4 (>=4), got {args.groupsize}")
        sys.exit(1)
    if math.log(args.groupsize, 4) % 1 != 0:
        print(f"Error: --groupsize must be a power of 4, got {args.groupsize}")
        sys.exit(1)

    if args.bench:
        missing = []
        if not args.clip_path:
            missing.append("--clip_path")
        if not args.comfy_path:
            missing.append("--comfy_path")
        if missing:
            print(
                "Error: post-convert bench requires "
                + ", ".join(missing)
                + " (pass --no-bench to convert without bench)"
            )
            sys.exit(1)
        if not os.path.isfile(args.clip_path):
            print(f"Error: --clip_path not found: {args.clip_path}")
            sys.exit(1)
        if not os.path.isdir(args.comfy_path):
            print(f"Error: --comfy_path not found: {args.comfy_path}")
            sys.exit(1)
        if args.vae and not os.path.isfile(args.vae):
            print(f"Error: --vae not found: {args.vae}")
            sys.exit(1)

    convert_to_int8(
        args.model,
        args.output,
        per_channel_int8=args.per_channel_int8,
        bias_correction=bool(args.bias_correction),
        calib_file=args.calib_file,
        num_calib_samples=args.num_calib_samples,
        num_inference_steps=args.num_inference_steps,
        enable_convrot=bool(args.convrot),
        group_size=int(args.groupsize),
        clip_path=args.clip_path,
        comfy_path=args.comfy_path,
    )

    if args.bench:
        bench_rc = run_post_convert_qi_int8_bench(
            script_dir=_REPO_ROOT,
            fp16_path=args.model,
            int8_path=args.output,
            clip_path=args.clip_path,
            comfy_path=args.comfy_path,
            vae_path=args.vae,
        )
        if bench_rc != 0:
            print(f"[FATAL] Post-convert bench exited with code {bench_rc}")
            sys.exit(bench_rc)
    else:
        print("[*] Post-convert bench skipped (--no-bench)")
