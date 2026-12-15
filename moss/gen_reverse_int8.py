# -*- coding: utf-8 -*-
"""Reverse hybrid builder for MOSS-Image (HSWQ ConvRot INT8 v1.1): all-INT8 -> bf16/fp16.

The v1.1 HSWQ method builds the protected pack from the COMPLETE ConvRot INT8 pack:
the per-layer trajectory impact from moss/diag_impact.py ranks every layer, and the K
highest-impact (most sensitive) layers are reversed from ConvRot INT8 back to their
original bf16/fp16 dtype. Every other layer stays ConvRot INT8.

  - Input: <src> all-INT8 ConvRot MOSS-Image pack (rotated INT8 weights + .weight_scale
    + .comfy_quant stamps + _quantization_metadata) and <impact.json> from
    moss/diag_impact.py ("impacts": {layer: mean-rel-MSE}; ascending = safest first).
  - Selection: impacts sorted DESCENDING (highest trajectory impact = most sensitive);
    the top K layers that exist as INT8 layers in the source pack are reverted.
  - Restore: the layer's original bf16/fp16 weight is copied from the original base
    checkpoint (--fp16); its .weight_scale and .comfy_quant are deleted and the layer is
    removed from _quantization_metadata.layers. If the base carries .bias for the layer,
    the original bias is restored too (this also undoes a Card 1 bias delta that an
    all-INT8 source pack may have applied to that layer).
  - Kept layers: the source pack's int8 weight, weight_scale and comfy_quant stamp are
    copied unchanged.

Output is the HSWQ ConvRot INT8 v1.1 mixed checkpoint:
    kept layers     : .weight int8 + .weight_scale + .comfy_quant
                      {"format":"int8_tensorwise","convrot":true,"convrot_groupsize":N}
    reversed layers : .weight bf16/fp16 (original dtype from --fp16), no scale, no stamp

Usage:
    python moss/gen_reverse_int8.py <K> <out_name.safetensors> <src_all_int8.safetensors> <impact.json> \\
        --fp16 <base.safetensors> [--out-dir <output-dir>]

    python moss/diag_impact.py <base.safetensors> --clip_path <qwen35> --comfy_path <ComfyUI>
    python benchmark/moss_int8_traj_compare.py --fp16 <base> --int8 <out> --clip_path <qwen35> --comfy_path <ComfyUI>
"""
import argparse
import json
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_PREFIXES = ("model.diffusion_model.", "diffusion_model.")


def _strip_model_prefix(name: str) -> str:
    for p in _PREFIXES:
        if name.startswith(p):
            return name[len(p):]
    return name


def _strip_weight_suffix(name: str) -> str:
    return name[: -len(".weight")] if name.endswith(".weight") else name


def parse_args():
    ap = argparse.ArgumentParser(
        description="MOSS-Image reverse hybrid builder (HSWQ ConvRot INT8 v1.1): "
                    "all-INT8 pack -> K highest-impact layers back to bf16/fp16"
    )
    ap.add_argument("k", type=int,
                    help="number of highest-impact layers to reverse to bf16/fp16")
    ap.add_argument("out_name",
                    help="output filename, e.g. <model>_hswq_convrot_int8_s{K}.safetensors")
    ap.add_argument("src", help="all-INT8 ConvRot MOSS-Image pack (rotated)")
    ap.add_argument("impact", help="impact json from moss/diag_impact.py")
    ap.add_argument("--out-dir", default=".", help="output directory")
    ap.add_argument("--fp16", type=str, required=True,
                    help="original bf16/fp16 MOSS-Image base checkpoint (the same model the "
                         "pack was built from); the reversed layers take their original "
                         "weights from this file")
    return ap.parse_args()


def main():
    a = parse_args()
    OUT = os.path.join(a.out_dir, a.out_name)
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)

    with open(a.impact, encoding="utf-8") as f:
        payload = json.load(f)
    impacts = payload.get("impacts")
    if not isinstance(impacts, dict) or not impacts:
        raise SystemExit(f"Error: impact json has no impacts map: {a.impact}")
    ranked = sorted(
        ((_strip_weight_suffix(str(k)), float(v)) for k, v in impacts.items()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    print(
        f"ranked layers available: {len(ranked)} "
        "(descending trajectory impact, highest/sensitive first)"
    )

    with safe_open(a.src, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        raw_meta = f.metadata() or {}
        meta = json.loads(raw_meta.get("_quantization_metadata", '{"layers":{}}'))
        if "layers" not in meta or not isinstance(meta["layers"], dict):
            meta["layers"] = {}
        sd = {k: f.get_tensor(k) for k in keys}

    key_set = set(keys)
    prefix = "model.diffusion_model." if any(
        k.startswith("model.diffusion_model.") for k in keys
    ) else ""

    n_reverted = 0
    n_skip_not_found = 0
    n_skip_base_missing = 0
    with safe_open(os.path.abspath(a.fp16), framework="pt", device="cpu") as bf:
        bf_keys = set(bf.keys())
        for L, imp_val in ranked[: a.k]:
            L_stripped = _strip_model_prefix(L)
            wk = prefix + L_stripped + ".weight"
            if wk not in key_set:
                wk = L + ".weight"
            if wk not in key_set or sd[wk].dtype != torch.int8:
                n_skip_not_found += 1
                continue
            base_k = wk[: -len(".weight")]
            wk_base = next(
                (c for c in (wk, L + ".weight", prefix + L_stripped + ".weight",
                             L_stripped + ".weight") if c in bf_keys),
                None,
            )
            if wk_base is None:
                n_skip_base_missing += 1
                continue

            w0 = bf.get_tensor(wk_base)
            sd[wk] = w0
            sk = base_k + ".weight_scale"
            if sk in sd:
                del sd[sk]
            qk = base_k + ".comfy_quant"
            if qk in sd:
                del sd[qk]
            bk = base_k + ".bias"
            bk_base = wk_base[: -len(".weight")] + ".bias"
            if bk in sd and bk_base in bf_keys:
                sd[bk] = bf.get_tensor(bk_base)

            for mk in (base_k, L_stripped, L):
                meta["layers"].pop(mk, None)

            n_reverted += 1
            print(
                f"  reverse: {base_k}  impact={imp_val:.6e}  -> {w0.dtype}  "
                f"shape={tuple(w0.shape)}"
            )

    print(
        f"reverted {n_reverted} layers to original dtype "
        f"(skipped: not-int8-in-source={n_skip_not_found}, base-missing={n_skip_base_missing})"
    )
    print(f"remaining INT8 layers in metadata: {len(meta['layers'])}")
    if n_reverted == 0:
        raise SystemExit("Error: 0 layers reverted; refusing to save an unchanged pack")

    out_meta = {}
    for k, v in raw_meta.items():
        if k == "_quantization_metadata":
            out_meta[k] = json.dumps(meta)
        else:
            out_meta[k] = v.decode("utf-8") if isinstance(v, bytes) else v
    if "_quantization_metadata" not in out_meta:
        out_meta["_quantization_metadata"] = json.dumps(meta)
    save_file(sd, OUT, metadata=out_meta)
    print("saved:", OUT, os.path.getsize(OUT) / 1e9, "GB (decimal)")


if __name__ == "__main__":
    main()
