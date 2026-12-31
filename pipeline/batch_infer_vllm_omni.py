#!/usr/bin/env python3
"""Standard BF16 MAGI-2-Dev batch evaluator via vllm-omni-sm2 (Magi2BasePipeline + DLO).

Supports both 4-NPU (0,1,2,3, Ulysses=4) and 8-NPU (Ulysses=8) lossless BF16
inference with Distributed Layerwise Offload (DLO), cached Qwen3.5-27B prompt
embeddings, and zero-disk in-memory Student LoRA merging.

Writes `videos/<prompt_id>.mp4` and `run_meta.json` in the exact schema expected
by `compute_metrics.py` and `build_dashboard_data.py`.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from vllm.config import set_current_vllm_config
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.forward_context import set_forward_context
try:
    from vllm_omni.diffusion.models.magi2.configuration import (
        MAGI2_GENERATION_CONFIG as MAGI2_BASE_GENERATION_CONFIG,
    )
    from vllm_omni.diffusion.models.magi2.pipeline import _RequestMedia
    from vllm_omni.diffusion.models.magi2.prompt import prepare_prompt
    from vllm_omni.diffusion.models.magi2.sampler import (
        Magi2EulerSchedule,
        latent_lengths,
    )
    _PIPELINE_CLASS_NAME = "Magi2VideoPipeline"
except ImportError:
    from vllm_omni.diffusion.models.magi2.base_prompt import prepare_prompt
    from vllm_omni.diffusion.models.magi2.configuration_magi2_base import (
        MAGI2_BASE_GENERATION_CONFIG,
    )
    from vllm_omni.diffusion.models.magi2.pipeline_magi2_base import _RequestMedia
    from vllm_omni.diffusion.models.magi2.sampler_magi2_base import (
        Magi2EulerSchedule,
        latent_lengths,
    )
    _PIPELINE_CLASS_NAME = "Magi2BasePipeline"
from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standard BF16 vllm-omni-sm2 MAGI-2 batch evaluator.")
    p.add_argument("--model-path", required=True)
    p.add_argument("--prompts-json", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--text-cache-dir", default="/mnt/share/h00944024/magi2_eval_dashboard/text_cache_12_magi2")
    p.add_argument("--run-id", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--role", default="candidate", choices=["teacher", "student", "baseline", "candidate"])
    p.add_argument("--mode", default="bf16")
    p.add_argument("--lora-path", default="")
    p.add_argument("--checkpoint-step", type=int, default=None)
    p.add_argument("--infer-steps", type=int, default=16)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--video-shift", type=float, default=7.0)
    p.add_argument("--audio-shift", type=float, default=3.0)
    p.add_argument("--moe-chunk-rows", type=int, default=32768)
    p.add_argument("--dlo-resident-layers", type=int, default=0)
    p.add_argument("--dlo-cache-gib", type=int, default=0)
    p.add_argument("--pin-cpu-memory", action="store_true")
    p.add_argument("--disable-mc2", action="store_true", help="Disable MC2 npu_matmul_all_to_all (keep local_moe_ffn_bf16)")
    p.add_argument("--prompt-ids", default="")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--notes", default="")
    return p.parse_args()


@torch.no_grad()
def _apply_lora_in_memory(transformer: torch.nn.Module, lora_path: str, is_rank0: bool) -> int:
    """Losslessly merge Student LoRA safetensors directly into transformer CPU/NPU weights."""
    from safetensors.torch import load_file

    t0 = time.perf_counter()
    lora_sd = load_file(lora_path)
    params = dict(transformer.named_parameters())

    merged = 0
    missing = []
    for k in list(lora_sd.keys()):
        if k.endswith(".lora_A"):
            prefix = k[: -len(".lora_A")]
            target_key = f"{prefix}.weight"
            if target_key not in params:
                missing.append(target_key)
                continue
            a = lora_sd[k].float()  # [M, r, in]
            b = lora_sd[f"{prefix}.lora_B"].float()  # [M, out, r]
            scale = float(lora_sd[f"{prefix}.scale"].item()) if f"{prefix}.scale" in lora_sd else 1.0
            delta = torch.bmm(b, a) * scale  # [M, out, in]
            delta = delta.reshape(delta.shape[0] * delta.shape[1], delta.shape[2])
            p = params[target_key]
            updated = (p.data.float() + delta.to(device=p.device, dtype=torch.float32)).to(p.dtype)
            p.data.copy_(updated)
            merged += 1
        elif k.endswith(".delta"):
            target_key = k[: -len(".delta")]
            if target_key not in params:
                missing.append(target_key)
                continue
            p = params[target_key]
            delta = lora_sd[k].float().to(device=p.device)
            p.data.copy_((p.data.float() + delta).to(p.dtype))
            merged += 1

    del lora_sd
    if missing:
        raise KeyError(f"{len(missing)} LoRA targets missing from transformer: {missing[:5]}")
    if is_rank0:
        print(f"[vllm_eval] Merged {merged} LoRA tensors in-memory from {lora_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    return merged


def _save_mp4(frames_u8: np.ndarray, audio_f32: np.ndarray, out_mp4: Path) -> None:
    video_bytes = mux_video_audio_bytes(
        frames_u8,
        audio_f32.astype(np.float32),
        fps=float(MAGI2_BASE_GENERATION_CONFIG.fps),
        audio_sample_rate=int(MAGI2_BASE_GENERATION_CONFIG.audio_sample_rate),
    )
    out_mp4.write_bytes(video_bytes)


def main() -> int:
    args = _parse_args()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = rank == 0

    if args.disable_mc2 or world_size <= 4:
        try:
            import mindiesd.layers.mhmoe.fused_ops as _mh_ops

            _orig_get_npu_op = _mh_ops._get_npu_op
            _mh_ops._get_npu_op = (
                lambda name: None
                if name in ("npu_matmul_all_to_all", "npu_all_to_all_matmul")
                else _orig_get_npu_op(name)
            )
        except Exception:
            pass

    suite = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    prompts = list(suite["prompts"])
    if args.prompt_ids.strip():
        wanted = {x.strip() for x in args.prompt_ids.split(",") if x.strip()}
        prompts = [p for p in prompts if p["id"] in wanted]
        if not prompts:
            raise ValueError(f"No prompts matched --prompt-ids={args.prompt_ids!r}")

    out_dir = Path(args.output_dir)
    videos_dir = out_dir / "videos"
    text_cache_dir = Path(args.text_cache_dir)
    if is_main:
        videos_dir.mkdir(parents=True, exist_ok=True)
        text_cache_dir.mkdir(parents=True, exist_ok=True)

    parallel_config = DiffusionParallelConfig(
        tensor_parallel_size=1,
        ulysses_degree=world_size,
        ring_degree=1,
        text_encoder_tp_size=world_size,
        vae_patch_parallel_size=world_size,
        vae_parallel_mode="tile",
    )
    custom_args = {}
    if args.dlo_cache_gib > 0:
        custom_args["magi2_dlo_cache_gib"] = int(args.dlo_cache_gib)
    if args.moe_chunk_rows > 0:
        custom_args["magi2_moe_chunk_rows"] = int(args.moe_chunk_rows)

    od_config = OmniDiffusionConfig(
        model=args.model_path,
        model_class_name=_PIPELINE_CLASS_NAME,
        num_gpus=world_size,
        parallel_config=parallel_config,
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=False,
        dlo_resident_layers=int(args.dlo_resident_layers),
        pin_cpu_memory=bool(args.pin_cpu_memory),
        enforce_eager=True,
        dtype=torch.bfloat16,
        vae_use_tiling=True,
        custom_pipeline_args=custom_args or None,
    )

    t_init0 = time.perf_counter()
    worker = DiffusionWorker(
        local_rank=local_rank,
        rank=rank,
        od_config=od_config,
        skip_load_model=False,
        distributed_init_method="env://",
    )
    pipeline = worker.model_runner.pipeline
    if args.moe_chunk_rows > 0:
        for mod in pipeline.transformer.modules():
            if hasattr(mod, "chunk_rows"):
                mod.chunk_rows = int(args.moe_chunk_rows)
    if args.lora_path:
        _apply_lora_in_memory(pipeline.transformer, args.lora_path, is_main)
    if dist.is_initialized():
        dist.barrier()
    init_seconds = round(time.perf_counter() - t_init0, 2)
    if is_main:
        mhmoe_cnt = sum(1 for m in pipeline.transformer.modules() if getattr(m, "use_mhmoe", False))
        print(
            f"[vllm_eval] Ready in {init_seconds}s (world={world_size}, DLO=True, resident={args.dlo_resident_layers}, "
            f"pin={args.pin_cpu_memory}, cache_gib={args.dlo_cache_gib}, mhmoe_layers={mhmoe_cnt}, BF16) | "
            f"run_id={args.run_id} | prompts={len(prompts)} | steps={args.infer_steps} | sec={args.seconds}",
            flush=True,
        )

    cfg = MAGI2_BASE_GENERATION_CONFIG
    prompt_results: dict[str, dict] = {}
    meta_path = out_dir / "run_meta.json"
    if meta_path.is_file():
        try:
            prompt_results.update(json.loads(meta_path.read_text(encoding="utf-8")).get("prompts", {}))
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
            "prompts_json": Path(args.prompts_json).name,
            "params": {
                "infer_steps": args.infer_steps,
                "seconds": args.seconds,
                "resolution": f"{args.width}x{args.height}",
                "aspect_ratio": "16:9",
                "video_shift": args.video_shift,
                "audio_shift": args.audio_shift,
                "video_decoder": "turbo",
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

    with (
        set_forward_context(vllm_config=worker.vllm_config, omni_diffusion_config=od_config),
        set_current_vllm_config(worker.vllm_config),
        torch.no_grad(),
    ):
        for idx, item in enumerate(prompts, start=1):
            pid = item["id"]
            out_mp4 = videos_dir / f"{pid}.mp4"
            if args.skip_existing and out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
                if is_main:
                    print(f"[vllm_eval] ({idx}/{len(prompts)}) Skipping existing {pid}", flush=True)
                    prompt_results.setdefault(pid, {"prompt_id": pid, "video_file": f"videos/{pid}.mp4", "skipped": True})
                if dist.is_initialized():
                    dist.barrier()
                continue

            sec = float(args.seconds)
            seed = int(item.get("seed", 42))
            video_len, audio_len = latent_lengths(sec, cfg)
            grid = (video_len, args.height // cfg.video_vae_stride[1], args.width // cfg.video_vae_stride[2])

            torch.npu.reset_peak_memory_stats()
            torch.npu.synchronize()
            t0 = time.perf_counter()

            cache_pt = text_cache_dir / f"{pid}.pt"
            conditions = None
            if cache_pt.is_file():
                cached = torch.load(cache_pt, map_location="cpu", weights_only=False)
                if cached.get("prompt") == item["prompt"] and isinstance(cached.get("text"), torch.Tensor):
                    conditions = {
                        "text": cached["text"],
                        "audio_parents": [],
                        "first_frame": None,
                        "ref_audios": [],
                        "ref_images": [],
                        "ref_videos": [],
                    }
                    if is_main:
                        print(f"[vllm_eval] ({idx}/{len(prompts)}) Loaded verified text cache for {pid} ({cache_pt.name})", flush=True)
            if conditions is None:
                rendered_prompt = prepare_prompt(item["prompt"])
                if is_main:
                    print(
                        f"[vllm_eval] ({idx}/{len(prompts)}) Encoding {pid} via Qwen3.5-27B "
                        f"(raw={len(item['prompt'])} chars -> rendered={len(rendered_prompt)} chars)",
                        flush=True,
                    )
                conditions = pipeline._shared_conditions(rendered_prompt, _RequestMedia(), args.width, args.height)
                if is_main and isinstance(conditions.get("text"), torch.Tensor):
                    torch.save({"prompt": item["prompt"], "text": conditions["text"].detach().cpu()}, cache_pt)
                if dist.is_initialized():
                    dist.barrier()

            prep_kwargs = dict(grid=grid, audio_len=audio_len, seed=seed)
            if "steps" in inspect.signature(pipeline._prepare_denoise).parameters:
                prep_kwargs["steps"] = args.infer_steps
            sequence, video, audio, _ = pipeline._prepare_denoise(conditions, **prep_kwargs)
            schedule = Magi2EulerSchedule.create(args.infer_steps, args.video_shift, args.audio_shift, video.device)

            if is_main:
                print(
                    f"[vllm_eval] ({idx}/{len(prompts)}) Running {pid} "
                    f"(steps={args.infer_steps}, sec={sec}, grid={grid}, audio={audio_len}, seed={seed})",
                    flush=True,
                )

            with pipeline._resident_layers():
                for s_idx in range(args.infer_steps):
                    st0 = time.perf_counter()
                    video_t = schedule.video_ts[s_idx].repeat(video.shape[1])
                    audio_t = float(schedule.audio_ts[s_idx])
                    v_video, v_audio = sequence.forward(pipeline.transformer, video, video_t, audio, audio_t)
                    video = video - v_video * schedule.video_delta[s_idx]
                    audio = audio - v_audio * schedule.audio_delta[s_idx]
                    torch.npu.synchronize()
                    if is_main:
                        vm = float(video.float().mean().item())
                        vs = float(video.float().std().item())
                        print(
                            f"  [{pid}] step {s_idx + 1}/{args.infer_steps} ({time.perf_counter() - st0:.1f}s) "
                            f"| vid_mean={vm:+.3f} vid_std={vs:.3f}",
                            flush=True,
                        )

            frames_u8, wav = pipeline._decode_outputs(video, audio)
            torch.npu.synchronize()
            if dist.is_initialized():
                dist.barrier()

            wall_s = round(time.perf_counter() - t0, 2)
            peak_gb = round(torch.npu.max_memory_allocated() / (1024**3), 2)

            if is_main:
                assert frames_u8 is not None and wav is not None
                _save_mp4(frames_u8, wav, out_mp4)
                size_kb = round(out_mp4.stat().st_size / 1024.0, 1)
                print(f"[vllm_eval] ({idx}/{len(prompts)}) Done {pid}: {wall_s}s | peak_hbm={peak_gb} GiB | size={size_kb} KB", flush=True)
                prompt_results[pid] = {
                    "prompt_id": pid,
                    "video_file": f"videos/{pid}.mp4",
                    "seed": seed,
                    "seconds": sec,
                    "infer_steps": args.infer_steps,
                    "wall_seconds": wall_s,
                    "peak_hbm_gib": peak_gb,
                    "file_size_kb": size_kb,
                }
                _save_meta()

            del sequence, video, audio, frames_u8, wav
            gc.collect()
            torch.npu.empty_cache()

    _save_meta()
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    if is_main:
        print(f"[vllm_eval] All prompts complete! Metadata saved to {meta_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
