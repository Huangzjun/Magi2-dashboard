#!/usr/bin/env python3
"""Compile sanitized JSON & web media assets for the GitHub Pages dashboard.

Aggregates:
  1. Benchmark prompt suite (`prompts/benchmark_12.json`)
  2. Completed LightX2V evaluation runs under `runs/`
  3. Phase-0 diagnostic clips & metrics (copied into `docs/assets/phase0/`)
  4. Route B1 distillation training telemetry (`metrics.jsonl`)

Sanitizes all paths and metadata so no internal filesystem paths, hostnames,
or secrets ever appear inside `docs/`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


def _sanitize_text(text: str) -> str:
    """Strip internal container names or host filesystem paths before public export."""
    if not text:
        return ""
    s = re.sub(r",?\s*\bzijun-[A-Za-z0-9_.-]+\b", "", text)
    s = re.sub(r"/(?:mnt/share|data1)/[^\s,;)\"']+", "", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,")
    return s


PHASE0_LABELS = {
    "A0_s16_v7.0": {
        "label": "A0 · Teacher 16-step (v_shift=7.0)",
        "group": "Baseline",
        "note": "Official 16-step Euler baseline reference.",
    },
    "A1_s24_v7.0": {
        "label": "A1 · Teacher 24-step (v_shift=7.0)",
        "group": "Baseline",
        "note": "Higher step ceiling reference; sharpest texture & motion.",
    },
    "A3a_s16_v5.5": {
        "label": "A3a · 16-step (v_shift=5.5)",
        "group": "Shift Probe",
        "note": "Lower video shift reduces early-step texture sharpness.",
    },
    "B1_s8_v7.0": {
        "label": "B1 · Naive 8-step (v_shift=7.0)",
        "group": "Step Reduction",
        "note": "Direct 8-step without distillation: temporal motion drops -49%, audio RMS -42%.",
    },
    "B2_s8_v5.5": {
        "label": "B2 · Naive 8-step (v_shift=5.5)",
        "group": "Step Reduction",
        "note": "8-step with lower shift degrades audio cosine further (0.625).",
    },
    "B3_s6_v7.0": {
        "label": "B3 · Naive 6-step (v_shift=7.0)",
        "group": "Step Reduction",
        "note": "Severe detail collapse and 5.2x higher 8kHz+ audio HF artifact ratio.",
    },
    "C1_s16_sparse32k": {
        "label": "C1 · 16-step Sparse Window 32k",
        "group": "Training-Free Speedup",
        "note": "Windowed attention probe at 16 steps.",
    },
    "C2_s16_velcache0.08": {
        "label": "C2 · 16-step Velocity Cache (0.08)",
        "group": "Training-Free Speedup",
        "note": "Step-caching baseline skipping low-drift velocity steps.",
    },
}


def _copy_if_newer(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime or src.stat().st_size != dst.stat().st_size:
        shutil.copy2(src, dst)


def collect_phase0(phase0_dir: Path | None, docs_dir: Path) -> dict | None:
    if phase0_dir is None or not (phase0_dir / "phase0_metrics.json").is_file():
        return None
    raw = json.loads((phase0_dir / "phase0_metrics.json").read_text(encoding="utf-8"))
    assets_out = docs_dir / "assets" / "phase0"
    assets_out.mkdir(parents=True, exist_ok=True)

    runs_list = []
    for run_key, rdata in raw.get("runs", {}).items():
        mp4_src = phase0_dir / f"{run_key}.mp4"
        grid_src = phase0_dir / f"{run_key}_grid.png"
        video_rel = None
        grid_rel = None
        if mp4_src.is_file():
            _copy_if_newer(mp4_src, assets_out / mp4_src.name)
            video_rel = f"assets/phase0/{mp4_src.name}"
        if grid_src.is_file():
            _copy_if_newer(grid_src, assets_out / grid_src.name)
            grid_rel = f"assets/phase0/{grid_src.name}"

        info = PHASE0_LABELS.get(run_key, {"label": run_key, "group": "Probe", "note": ""})
        runs_list.append(
            {
                "id": run_key,
                "label": info["label"],
                "group": info["group"],
                "note": info["note"],
                "steps": rdata.get("steps"),
                "video_shift": rdata.get("video_shift"),
                "audio_shift": rdata.get("audio_shift"),
                "denoise_seconds": rdata.get("denoise_seconds"),
                "mean_step_seconds": rdata.get("mean_step_seconds"),
                "video_sharpness_laplacian": rdata.get("video_sharpness_laplacian"),
                "video_temporal_motion": rdata.get("video_temporal_motion"),
                "video_latent_std": rdata.get("video_latent_std"),
                "audio_latent_std": rdata.get("audio_latent_std"),
                "audio_stats": rdata.get("audio_stats", {}),
                "vs_A0_pixel": rdata.get("vs_A0_pixel"),
                "vs_A0_video_latent": rdata.get("vs_A0_video_latent"),
                "vs_A0_audio_latent": rdata.get("vs_A0_audio_latent"),
                "vs_A0_audio_wav": rdata.get("vs_A0_audio_wav"),
                "video_url": video_rel,
                "grid_url": grid_rel,
            }
        )

    meta = raw.get("meta", {})
    return {
        "prompt": meta.get("prompt", ""),
        "seconds": meta.get("seconds"),
        "seed": meta.get("seed"),
        "resolution": f"{meta.get('width', 1280)}x{meta.get('height', 720)}",
        "video_tokens": meta.get("video_tokens"),
        "audio_len": meta.get("audio_len"),
        "runs": runs_list,
        "probe_a4_single_step_x0": raw.get("probe_a4_single_step_x0", []),
        "probe_c2_step_drift": raw.get("probe_c2_step_drift", []),
    }


def collect_training_telemetry(metrics_jsonl: Path | None) -> dict | None:
    if metrics_jsonl is None or not metrics_jsonl.is_file():
        return None
    records = []
    for line in metrics_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        role = r.get("role")
        if role is None and r.get("phase") is not None:
            role = "student" if float(r["phase"]) >= 0.5 else "critic"
        loss_val = r.get("loss") if r.get("loss") is not None else r.get("total_loss")
        step_time_val = r.get("step_time_s") if r.get("step_time_s") is not None else r.get("seconds")
        hbm_peak_val = r.get("hbm_peak_gib") if r.get("hbm_peak_gib") is not None else r.get("hbm_peak_gb")
        pdmd_val = r.get("pdmd_keep")
        if pdmd_val is None:
            vp = r.get("video_pdmd_keep")
            ap = r.get("audio_pdmd_keep")
            if vp is not None and ap is not None:
                pdmd_val = 0.5 * (float(vp) + float(ap))
            elif vp is not None:
                pdmd_val = vp
            elif ap is not None:
                pdmd_val = ap
        records.append(
            {
                "step": r.get("step"),
                "role": role,
                "loss": round(float(loss_val), 5) if loss_val is not None else None,
                "video_loss": round(float(r["video_loss"]), 5) if r.get("video_loss") is not None else None,
                "audio_loss": round(float(r["audio_loss"]), 5) if r.get("audio_loss") is not None else None,
                "video_dist": round(float(r["video_dist"]), 5) if r.get("video_dist") is not None else None,
                "audio_dist": round(float(r["audio_dist"]), 5) if r.get("audio_dist") is not None else None,
                "video_gap": round(float(r["video_gap"]), 5) if r.get("video_gap") is not None else None,
                "audio_gap": round(float(r["audio_gap"]), 5) if r.get("audio_gap") is not None else None,
                "video_std": round(float(r["video_std"]), 4) if r.get("video_std") is not None else None,
                "audio_std": round(float(r["audio_std"]), 4) if r.get("audio_std") is not None else None,
                "pdmd_keep": round(float(pdmd_val), 4) if pdmd_val is not None else None,
                "video_pdmd_keep": round(float(r["video_pdmd_keep"]), 4) if r.get("video_pdmd_keep") is not None else None,
                "audio_pdmd_keep": round(float(r["audio_pdmd_keep"]), 4) if r.get("audio_pdmd_keep") is not None else None,
                "grad_norm": round(float(r["grad_norm"]), 4) if r.get("grad_norm") is not None else None,
                "step_time_s": round(float(step_time_val), 2) if step_time_val is not None else None,
                "hbm_peak_gib": round(float(hbm_peak_val), 2) if hbm_peak_val is not None else None,
                "lr": r.get("lr"),
            }
        )
    if not records:
        return None

    critic_rows = [r for r in records if r["role"] == "critic"]
    student_rows = [r for r in records if r["role"] == "student"]
    times = [r["step_time_s"] for r in records if isinstance(r.get("step_time_s"), (int, float))]
    peaks = [r["hbm_peak_gib"] for r in records if isinstance(r.get("hbm_peak_gib"), (int, float))]

    return {
        "run_name": "MAGI-2 Official Route B1 v2 · 8-Step Asymmetric DMD2 (Native JSON Prompts)",
        "target_steps": 1000,
        "latest_step": max((r["step"] or 0) for r in records),
        "critic_steps": len(critic_rows),
        "student_steps": len(student_rows),
        "mean_step_time_s": round(sum(times) / len(times), 2) if times else None,
        "max_hbm_peak_gib": round(max(peaks), 2) if peaks else None,
        "latest_student": student_rows[-1] if student_rows else None,
        "latest_critic": critic_rows[-1] if critic_rows else None,
        "critic_series": critic_rows,
        "student_series": student_rows,
    }


def collect_eval_runs(
    runs_dir: Path,
    docs_dir: Path,
    allowed_prompt_ids: set[str] | None = None,
    excluded_run_ids: set[str] | None = None,
    max_asset_mb: float = 25.0,
) -> list[dict]:
    if not runs_dir.is_dir():
        return []
    out_runs = []
    active_run_ids: set[str] = set()
    excluded_run_ids = excluded_run_ids or set()
    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir():
            continue
        meta_path = sub / "run_meta.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metrics_path = sub / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
        run_id = meta.get("run_id", sub.name)
        if run_id in excluded_run_ids or sub.name in excluded_run_ids:
            continue

        raw_prompts = meta.get("prompts", {})
        if allowed_prompt_ids is not None:
            matched_prompts = {pid: pinfo for pid, pinfo in raw_prompts.items() if pid in allowed_prompt_ids}
            if not matched_prompts:
                continue
        else:
            matched_prompts = raw_prompts

        active_run_ids.add(run_id)
        assets_run_dir = docs_dir / "assets" / "runs" / run_id
        items: dict[str, dict] = {}
        for pid, pinfo in matched_prompts.items():
            # Prefer compact web_videos/<pid>.mp4 if available, otherwise videos/<pid>.mp4
            web_mp4 = sub / "web_videos" / f"{pid}.mp4"
            raw_mp4 = sub / "videos" / f"{pid}.mp4"
            chosen_mp4 = web_mp4 if web_mp4.is_file() else raw_mp4
            video_rel = None
            if chosen_mp4.is_file() and chosen_mp4.stat().st_size <= max_asset_mb * 1024 * 1024:
                _copy_if_newer(chosen_mp4, assets_run_dir / f"{pid}.mp4")
                video_rel = f"assets/runs/{run_id}/{pid}.mp4"

            grid_src = sub / "grids" / f"{pid}_grid.png"
            grid_rel = None
            if grid_src.is_file():
                _copy_if_newer(grid_src, assets_run_dir / f"{pid}_grid.png")
                grid_rel = f"assets/runs/{run_id}/{pid}_grid.png"

            pm = metrics.get("prompts", {}).get(pid, {})
            items[pid] = {
                "prompt_id": pid,
                "video_url": video_rel,
                "grid_url": grid_rel,
                "wall_seconds": pinfo.get("wall_seconds", pm.get("wall_seconds")),
                "peak_hbm_gib": pinfo.get("peak_hbm_gib", pm.get("peak_hbm_gib")),
                "video_sharpness_laplacian": pm.get("video_sharpness_laplacian"),
                "video_temporal_motion": pm.get("video_temporal_motion"),
                "audio_stats": pm.get("audio_stats"),
                "vs_ref_pixel": pm.get("vs_ref_pixel"),
                "vs_ref_audio": pm.get("vs_ref_audio"),
            }

        out_runs.append(
            {
                "run_id": run_id,
                "label": _sanitize_text(meta.get("label", run_id)),
                "role": meta.get("role", "candidate"),
                "mode": meta.get("mode", "bf16"),
                "checkpoint_step": meta.get("checkpoint_step"),
                "notes": _sanitize_text(meta.get("notes", "")),
                "updated_at": meta.get("updated_at"),
                "init_seconds": meta.get("init_seconds"),
                "params": meta.get("params", {}),
                "summary": meta.get("summary", {}),
                "aggregate": metrics.get("aggregate", {}),
                "items": items,
            }
        )

    # Remove stale legacy run asset folders from docs/assets/runs/
    assets_runs_root = docs_dir / "assets" / "runs"
    if assets_runs_root.is_dir():
        for child in assets_runs_root.iterdir():
            if child.is_dir() and child.name not in active_run_ids:
                shutil.rmtree(child)

    return out_runs


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_prompts = repo_root / "prompts" / "benchmark_12_magi2.json"
    if not default_prompts.is_file():
        default_prompts = repo_root / "prompts" / "benchmark_12_long.json"
    if not default_prompts.is_file():
        default_prompts = repo_root / "prompts" / "benchmark_12.json"
    parser = argparse.ArgumentParser(description="Build docs/data/dashboard_data.json for GitHub Pages.")
    parser.add_argument("--prompts-json", type=Path, default=default_prompts)
    parser.add_argument("--runs-dir", type=Path, default=repo_root / "runs")
    parser.add_argument("--docs-dir", type=Path, default=repo_root / "docs")
    parser.add_argument(
        "--exclude-runs",
        default="official_teacher_long_16s_bf16",
        help="Comma-separated run_ids to exclude from the public dashboard.",
    )
    default_distill = repo_root.parent / "magi2_distill"
    parser.add_argument(
        "--phase0-dir",
        type=Path,
        default=default_distill / "phase0_out",
        help="Optional Phase-0 output directory containing phase0_metrics.json & MP4s.",
    )
    parser.add_argument(
        "--train-metrics-jsonl",
        type=Path,
        default=default_distill / "run_b1_v2_official_8npu_w8a16" / "metrics.jsonl",
        help="Optional distillation metrics.jsonl file.",
    )
    args = parser.parse_args()

    suite = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    allowed_prompt_ids = {p["id"] for p in suite.get("prompts", [])}
    excluded_run_ids = {x.strip() for x in args.exclude_runs.split(",") if x.strip()}
    eval_runs = collect_eval_runs(
        args.runs_dir,
        args.docs_dir,
        allowed_prompt_ids=allowed_prompt_ids,
        excluded_run_ids=excluded_run_ids,
    )
    phase0 = collect_phase0(args.phase0_dir if args.phase0_dir.is_dir() else None, args.docs_dir)
    training = collect_training_telemetry(args.train_metrics_jsonl if args.train_metrics_jsonl.is_file() else None)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project": {
            "title": "MAGI-2 (482B) Step-Distillation Evaluation Dashboard",
            "subtitle": "LightX2V 8-NPU (SP8+EP8) Inference Comparison · 16-Step Teacher vs 8-Step Student",
            "inference_profiles": [
                {
                    "mode": "bf16",
                    "name": "BF16 Fast Load (Lossless Reference)",
                    "backend": "mindie_fused_bf16 + FlashAttn3",
                    "purpose": "Zero quantization bias; gold-standard Teacher vs Student quality A/B evaluation.",
                },
                {
                    "mode": "mxfp8",
                    "name": "Online MXFP8 + RainFusion Sparse (0.8)",
                    "backend": "mindie_fused_w8a8 + RainFusion FP8",
                    "purpose": "Fast online quantized inference directly from merged BF16 Student checkpoints.",
                },
                {
                    "mode": "mixed",
                    "name": "Online Mixed W4A4/W8A8 Resident",
                    "backend": "mindie_fused (zero CPU offload)",
                    "purpose": "Full-resident 8-NPU high-throughput deployment speed test.",
                },
            ],
        },
        "benchmark": suite,
        "runs": eval_runs,
        "phase0": phase0,
        "training": training,
    }

    out_path = args.docs_dir / "data" / "dashboard_data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[dashboard] Built {out_path} | prompts={len(suite['prompts'])} | "
        f"eval_runs={len(eval_runs)} | phase0_clips={len(phase0['runs']) if phase0 else 0} | "
        f"train_step={training['latest_step'] if training else 'none'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
