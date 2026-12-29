#!/usr/bin/env python3
"""Zero-copy overlay-shard merge of MAGI-2 Route B Student LoRA for LightX2V.

MAGI-2-Dev/base stores each transformer layer (both Dense attention/mHC weights
and 464B MoE experts) inside 41 safetensors shards (~942 GB total). Route B
distillation freezes 100% of MoE expert weights and only trains Dense + mHC
LoRA adapters (~504 tensors, ~36.5 GB total).

Instead of duplicating 942 GB of shards on disk, this script:
  1. Symlinks all 41 untouched original shards into <output_dir>/base/.
  2. Streams ONLY the touched Dense/mHC tensors from the base shards, merges
     W_new = (W_orig.float() + delta).to(W_orig.dtype), and writes them into
     compact overlay shard(s) (`model-lora-overlay-XXX.safetensors`).
  3. Writes an updated `model.safetensors.index.json` pointing touched keys to
     the overlay shard(s) and all MoE keys to the symlinked original shards.
  4. Symlinks `text_encoder/`, `vae/`, `turbo_vae/`, `ear_vae/`, etc., making
     <output_dir> a complete LightX2V-ready MAGI-2 model directory in ~36.5 GB!
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path


def _read_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(hlen))


def inspect_lora_against_base(base_model_dir: Path, lora_path: Path) -> dict:
    """Fast pure-Python header verification (no GPU/torch required)."""
    base_dir = base_model_dir / "base"
    index_path = base_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint index: {index_path}")

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]

    lora_hdr = _read_safetensors_header(lora_path)
    lora_keys = [k for k in lora_hdr if k != "__metadata__"]
    a_targets = [k[: -len(".lora_A")] + ".weight" for k in lora_keys if k.endswith(".lora_A")]
    d_targets = [k[: -len(".delta")] for k in lora_keys if k.endswith(".delta")]
    targets = a_targets + d_targets

    matched = [k for k in targets if k in weight_map]
    missing = [k for k in targets if k not in weight_map]

    by_shard: dict[str, list[str]] = defaultdict(list)
    for k in matched:
        by_shard[weight_map[k]].append(k)

    overlay_bytes = 0
    for shard, keys in by_shard.items():
        shdr = _read_safetensors_header(base_dir / shard)
        for k in keys:
            o0, o1 = shdr[k]["data_offsets"]
            overlay_bytes += o1 - o0

    return {
        "lora_keys": len(lora_keys),
        "lora_a_targets": len(a_targets),
        "delta_targets": len(d_targets),
        "total_targets": len(targets),
        "matched": len(matched),
        "missing": missing,
        "touched_shards": len(by_shard),
        "total_base_shards": len(set(weight_map.values())),
        "overlay_gb": round(overlay_bytes / 1e9, 2),
    }


def merge_lora_overlay(
    base_model_dir: Path,
    lora_path: Path,
    output_dir: Path,
    *,
    max_shard_gb: float = 5.0,
    overwrite: bool = False,
) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    t0 = time.time()
    base_dir = base_model_dir / "base"
    index_path = base_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint index: {index_path}")

    out_base = output_dir / "base"
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    out_base.mkdir(parents=True, exist_ok=True)

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index_data["weight_map"])

    print(f"[merge] Loading LoRA weights from {lora_path} ...")
    lora_sd = load_file(str(lora_path))
    deltas: dict[str, torch.Tensor] = {}

    for k in list(lora_sd.keys()):
        if k.endswith(".lora_A"):
            prefix = k[: -len(".lora_A")]
            a = lora_sd[k].float()  # [M, r, in]
            b = lora_sd[f"{prefix}.lora_B"].float()  # [M, out, r]
            scale = float(lora_sd[f"{prefix}.scale"].item()) if f"{prefix}.scale" in lora_sd else 1.0
            delta = torch.bmm(b, a) * scale  # [M, out, in]
            deltas[f"{prefix}.weight"] = delta.reshape(delta.shape[0] * delta.shape[1], delta.shape[2])
        elif k.endswith(".delta"):
            base_key = k[: -len(".delta")]
            deltas[base_key] = lora_sd[k].float()
    del lora_sd

    missing = [k for k in deltas if k not in weight_map]
    if missing:
        raise KeyError(f"{len(missing)} LoRA targets not found in base weight_map, e.g. {missing[:5]}")

    by_shard: dict[str, list[str]] = defaultdict(list)
    for k in deltas:
        by_shard[weight_map[k]].append(k)

    # 1. Symlink all 41 original base shards (zero copy of 942 GB!).
    all_base_shards = sorted(set(weight_map.values()))
    for shard_name in all_base_shards:
        src = (base_dir / shard_name).resolve()
        dst = out_base / shard_name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src, dst)

    # 2. Stream ONLY touched tensors, merge in FP32, cast back to original dtype,
    #    and flush into ~max_shard_gb overlay shards for fast parallel LightX2V loading.
    max_shard_bytes = int(max_shard_gb * (1024**3))
    current_tensors: dict[str, torch.Tensor] = {}
    current_bytes = 0
    overlay_idx = 0
    overlay_files: list[str] = []
    updated_tensors = 0

    def _flush_overlay() -> None:
        nonlocal current_tensors, current_bytes, overlay_idx
        if not current_tensors:
            return
        overlay_idx += 1
        fname = f"model-lora-overlay-{overlay_idx:03d}.safetensors"
        save_file(current_tensors, str(out_base / fname))
        for tk in current_tensors:
            weight_map[tk] = fname
        overlay_files.append(fname)
        print(f"[merge] Wrote {fname} ({len(current_tensors)} tensors, {current_bytes / 1e9:.2f} GB)")
        current_tensors = {}
        current_bytes = 0

    for shard_name in sorted(by_shard.keys()):
        keys = sorted(by_shard[shard_name])
        with safe_open(str(base_dir / shard_name), framework="pt", device="cpu") as handle:
            for k in keys:
                orig = handle.get_tensor(k)
                delta = deltas.pop(k)
                if tuple(orig.shape) != tuple(delta.shape):
                    raise ValueError(f"Shape mismatch for {k}: base {tuple(orig.shape)} vs delta {tuple(delta.shape)}")
                merged = (orig.float() + delta).to(orig.dtype).contiguous()
                nbytes = merged.numel() * merged.element_size()
                if current_tensors and current_bytes + nbytes > max_shard_bytes:
                    _flush_overlay()
                current_tensors[k] = merged
                current_bytes += nbytes
                updated_tensors += 1
    _flush_overlay()

    # 3. Write updated model.safetensors.index.json & copy auxiliary base metadata files.
    new_index = dict(index_data)
    new_index["weight_map"] = weight_map
    (out_base / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2, sort_keys=True), encoding="utf-8"
    )
    for item in base_dir.iterdir():
        if item.name in all_base_shards or item.name == "model.safetensors.index.json":
            continue
        dst = out_base / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if item.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir():
            os.symlink(item.resolve(), dst)

    # 4. Symlink top-level MAGI-2 components (text_encoder, vae, turbo_vae, ear_vae, etc.).
    for item in base_model_dir.iterdir():
        if item.name == "base" or item.name.startswith(".balance"):
            continue
        dst = output_dir / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(item.resolve(), dst)

    summary = {
        "base_model_dir": str(base_model_dir),
        "lora_path": str(lora_path),
        "output_dir": str(output_dir),
        "updated_tensors": updated_tensors,
        "overlay_shards": overlay_files,
        "symlinked_base_shards": len(all_base_shards),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (output_dir / "lora_merge_manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[merge] Done in {summary['elapsed_seconds']}s -> {output_dir}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-copy overlay merge of Route B Student LoRA for LightX2V.")
    parser.add_argument("--base-model", type=Path, required=True, help="Base MAGI-2-Dev directory (contains base/, vae/, ...).")
    parser.add_argument("--lora-path", type=Path, required=True, help="Path to student_lora_stepXXXXX.safetensors.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output merged model directory for LightX2V.")
    parser.add_argument("--max-shard-gb", type=float, default=5.0, help="Target size per overlay shard in GB (default: 5.0).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect safetensors headers only without writing files.")
    args = parser.parse_args()

    info = inspect_lora_against_base(args.base_model, args.lora_path)
    print(json.dumps(info, indent=2))
    if info["missing"]:
        print(f"ERROR: {len(info['missing'])} LoRA keys missing from base model!", file=sys.stderr)
        return 1
    if args.dry_run:
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required unless --dry-run is set")
    merge_lora_overlay(
        args.base_model,
        args.lora_path,
        args.output_dir,
        max_shard_gb=args.max_shard_gb,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
