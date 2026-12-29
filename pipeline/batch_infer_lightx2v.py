#!/usr/bin/env python3
"""Single-load multi-prompt LightX2V batch evaluator for MAGI-2 distillation.

Loads the 482B MAGI-2 model ONCE across 8 NPUs (SP8 + EP8) using the optimized
LightX2V runner (`build_runner`), then loops over all prompts in
`prompts/benchmark_12.json` to generate comparable MP4 clips and timing logs.

Run via torchrun inside the LightX2V container, e.g.:
  torchrun --nproc_per_node=8 --master_port=29820 pipeline/batch_infer_lightx2v.py \
      --model-path /data1/weight/magi2/MAGI-2-Dev \
      --config-json configs/lightx2v_bf16_fast.json \
      --prompts-json prompts/benchmark_12.json \
      --output-dir runs/teacher_16s_bf16 \
      --run-id teacher_16s_bf16 \
      --label "Teacher (16-step BF16)" \
      --infer-steps 16 --seconds 5.0
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-load multi-prompt LightX2V MAGI-2 batch runner.")
    p.add_argument("--model-path", required=True, help="MAGI-2-Dev (or zero-copy LoRA merged) directory.")
    p.add_argument("--config-json", required=True, help="LightX2V startup config JSON.")
    p.add_argument("--prompts-json", required=True, help="Path to benchmark_12.json.")
    p.add_argument("--output-dir", required=True, help="Directory to store generated MP4s and metadata.")
    p.add_argument("--run-id", required=True, help="Unique run identifier (e.g. teacher_16s_bf16, student_step0500_8s).")
    p.add_argument("--label", default="", help="Human-readable model label for the dashboard.")
    p.add_argument("--role", default="candidate", choices=["teacher", "student", "baseline", "candidate"], help="Role tag.")
    p.add_argument("--mode", default="bf16", help="Inference backend label (e.g. bf16, mxfp8, mixed).")
    p.add_argument("--checkpoint-step", type=int, default=None, help="Distillation step (optional, for student runs).")
    p.add_argument("--task", default="t2av", choices=["t2av", "i2av"], help="LightX2V MAGI-2 task.")
    p.add_argument("--infer-steps", type=int, default=None, help="Override Euler denoising steps for all prompts.")
    p.add_argument("--seconds", type=float, default=None, help="Override clip duration (seconds) for all prompts.")
    p.add_argument("--resolution", default=None, help="Override resolution (e.g. 720p).")
    p.add_argument("--aspect-ratio", default=None, help="Override aspect ratio (e.g. 16:9).")
    p.add_argument("--video-shift", type=float, default=None, help="Override video flow shift (default 7.0).")
    p.add_argument("--audio-shift", type=float, default=None, help="Override audio flow shift (default 3.0).")
    p.add_argument("--video-decoder", default=None, choices=["turbo", "wan"], help="Override video decoder.")
    p.add_argument("--prompt-ids", default="", help="Comma-separated subset of prompt IDs to run (default: all).")
    p.add_argument("--skip-existing", action="store_true", help="Skip prompts whose MP4 already exists and is non-empty.")
    p.add_argument("--notes", default="", help="Optional experiment notes.")
    return p.parse_args()


def _sync_device(torch_device_module) -> None:
    if hasattr(torch_device_module, "synchronize"):
        torch_device_module.synchronize()


def _reset_peak_mem(torch_device_module) -> None:
    if hasattr(torch_device_module, "reset_peak_memory_stats"):
        try:
            torch_device_module.reset_peak_memory_stats()
        except Exception:
            pass


def _peak_mem_gb(torch_device_module) -> float | None:
    if hasattr(torch_device_module, "max_memory_allocated"):
        try:
            return round(float(torch_device_module.max_memory_allocated()) / (1024**3), 2)
        except Exception:
            return None
    return None


def main() -> int:
    args = _parse_args()

    import torch
    import torch.distributed as dist
    from lightx2v.models.runners.config import validate_config_paths
    from lightx2v.models.runners.registry import get_model_spec
    from lightx2v.models.runners.runner_factory import build_runner
    from lightx2v.utils.parallel import configure_nccl_graph, init_parallel
    from lightx2v.utils.set_config import build_startup_config
    from lightx2v_platform.base.global_var import AI_DEVICE
    from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

    torch_device_module = getattr(torch, AI_DEVICE)

    suite = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    defaults = dict(suite.get("defaults", {}))
    prompts = list(suite["prompts"])

    if args.prompt_ids.strip():
        wanted = {x.strip() for x in args.prompt_ids.split(",") if x.strip()}
        prompts = [p for p in prompts if p["id"] in wanted]
        if not prompts:
            raise ValueError(f"No prompts matched --prompt-ids={args.prompt_ids!r}")

    out_dir = Path(args.output_dir)
    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build startup config, init parallel env, and initialize the 482B LightX2V runner ONCE.
    t_init_start = time.time()
    startup_args = {
        "model_cls": "magi2",
        "task": args.task,
        "model_path": args.model_path,
        "config_json": args.config_json,
    }
    startup_config = build_startup_config(startup_args)
    configure_nccl_graph(startup_config)
    if startup_config.get("parallel", False):
        platform_device = PLATFORM_DEVICE_REGISTER[os.getenv("PLATFORM", "cuda")]
        platform_device.init_parallel_env()
        init_parallel(startup_config)
    validate_config_paths(startup_config)

    runner = build_runner(startup_config)
    prep_ns = SimpleNamespace(**startup_args)
    get_model_spec(startup_config["model_cls"]).prepare_runner(runner, prep_ns)
    if dist.is_initialized():
        dist.barrier()
    init_seconds = round(time.time() - t_init_start, 2)

    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    is_main = rank == 0

    if is_main:
        print(
            f"[batch_eval] Runner ready in {init_seconds}s (world={world_size}) | "
            f"run_id={args.run_id} | prompts={len(prompts)} | steps={args.infer_steps}"
        )

    cfg_defaults = dict(startup_config.get("request_defaults", {}))
    eff_steps = args.infer_steps or int(cfg_defaults.get("infer_steps", 16))
    eff_seconds = args.seconds if args.seconds is not None else float(defaults.get("seconds", cfg_defaults.get("seconds", 5.0)))
    eff_res = args.resolution or str(defaults.get("resolution", "720p"))
    eff_ar = args.aspect_ratio or str(defaults.get("aspect_ratio", cfg_defaults.get("aspect_ratio", "16:9")))
    eff_vshift = args.video_shift if args.video_shift is not None else float(defaults.get("video_shift", cfg_defaults.get("video_shift", 7.0)))
    eff_ashift = args.audio_shift if args.audio_shift is not None else float(defaults.get("audio_shift", cfg_defaults.get("audio_shift", 3.0)))
    eff_decoder = args.video_decoder or str(defaults.get("video_decoder", cfg_defaults.get("video_decoder", "turbo")))

    prompt_results: dict[str, dict] = {}
    meta_path = out_dir / "run_meta.json"
    if meta_path.is_file():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            prompt_results.update(existing_meta.get("prompts", {}))
        except Exception:
            pass

    def _save_meta() -> None:
        if not is_main:
            return
        wall_times = [r["wall_seconds"] for r in prompt_results.values() if isinstance(r.get("wall_seconds"), (int, float))]
        meta = {
            "run_id": args.run_id,
            "label": args.label or args.run_id,
            "role": args.role,
            "mode": args.mode,
            "checkpoint_step": args.checkpoint_step,
            "notes": args.notes,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "world_size": world_size,
            "init_seconds": init_seconds,
            "params": {
                "infer_steps": eff_steps,
                "seconds": eff_seconds,
                "resolution": eff_res,
                "aspect_ratio": eff_ar,
                "video_shift": eff_vshift,
                "audio_shift": eff_ashift,
                "video_decoder": eff_decoder,
                "generate_audio": True,
            },
            "summary": {
                "completed_prompts": len(prompt_results),
                "total_prompts": len(prompts),
                "mean_wall_seconds": round(sum(wall_times) / len(wall_times), 2) if wall_times else None,
            },
            "prompts": prompt_results,
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Loop over prompts with clean per-request state reset and distributed sync.
    for idx, item in enumerate(prompts, start=1):
        pid = item["id"]
        out_mp4 = videos_dir / f"{pid}.mp4"

        if args.skip_existing and out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
            if is_main:
                print(f"[batch_eval] ({idx}/{len(prompts)}) Skipping existing {pid} -> {out_mp4.name}")
                prompt_results.setdefault(pid, {"prompt_id": pid, "video_file": f"videos/{pid}.mp4", "skipped": True})
            if dist.is_initialized():
                dist.barrier()
            continue

        sec = float(args.seconds if args.seconds is not None else item.get("seconds", eff_seconds))
        seed = int(item.get("seed", 42))
        request_data = {
            "task": args.task,
            "prompt": item["prompt"],
            "seconds": sec,
            "resolution": eff_res,
            "aspect_ratio": eff_ar,
            "infer_steps": eff_steps,
            "video_shift": eff_vshift,
            "audio_shift": eff_ashift,
            "generate_audio": True,
            "video_decoder": eff_decoder,
            "seed": seed,
            "save_result_path": str(out_mp4),
        }

        if is_main:
            print(f"[batch_eval] ({idx}/{len(prompts)}) Running {pid} (steps={eff_steps}, sec={sec}, seed={seed}) ...")

        _reset_peak_mem(torch_device_module)
        _sync_device(torch_device_module)
        t0 = time.time()

        input_info = runner.prepare_request(request_data)
        runner.run_request(input_info)

        _sync_device(torch_device_module)
        if dist.is_initialized():
            dist.barrier()
        wall_s = round(time.time() - t0, 2)
        peak_gb = _peak_mem_gb(torch_device_module)

        if is_main:
            size_kb = round(out_mp4.stat().st_size / 1024.0, 1) if out_mp4.is_file() else 0.0
            print(f"[batch_eval] ({idx}/{len(prompts)}) Done {pid}: {wall_s}s | peak_hbm={peak_gb} GiB | size={size_kb} KB")
            prompt_results[pid] = {
                "prompt_id": pid,
                "video_file": f"videos/{pid}.mp4",
                "seed": seed,
                "seconds": sec,
                "infer_steps": eff_steps,
                "wall_seconds": wall_s,
                "peak_hbm_gib": peak_gb,
                "file_size_kb": size_kb,
            }
            _save_meta()

        gc.collect()
        if hasattr(torch_device_module, "empty_cache"):
            torch_device_module.empty_cache()

    _save_meta()
    try:
        if hasattr(runner, "close"):
            runner.close()
    finally:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    if is_main:
        print(f"[batch_eval] All prompts complete! Metadata saved to {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
