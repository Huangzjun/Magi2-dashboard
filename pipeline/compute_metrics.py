#!/usr/bin/env python3
"""Compute objective Video + Audio metrics, 2x2 contact sheets, and web MP4s.

Reads a completed run directory (containing `videos/<prompt_id>.mp4` and
`run_meta.json`), computes sharpness, temporal motion, audio RMS/peak/HF-8kHz
artifact ratio/spectral centroid, optional pixel PSNR/MAE & audio waveform
cosine against a reference run (e.g. Teacher 16-step), and generates 2x2
keyframe contact sheets (`grids/<prompt_id>_grid.png`).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)


def probe_media(mp4_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(mp4_path),
    ]
    out = _run_cmd(cmd).stdout.decode("utf-8", errors="replace")
    data = json.loads(out)
    vstream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    astream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    fps_str = vstream.get("r_frame_rate", "25/1")
    num, den = (int(x) for x in fps_str.split("/")) if "/" in fps_str else (25, 1)
    fps = round(num / max(den, 1), 2)
    return {
        "width": int(vstream.get("width", 0)),
        "height": int(vstream.get("height", 0)),
        "fps": fps,
        "duration_s": round(float(data.get("format", {}).get("duration", 0.0)), 2),
        "audio_sample_rate": int(astream.get("sample_rate", 0)) if astream else 0,
        "has_audio": bool(astream),
    }


def decode_video_rgb(mp4_path: Path, max_width: int = 640, sample_fps: float = 5.0) -> np.ndarray:
    """Decode sampled RGB frames `(T, H, W, 3)` uint8 via ffmpeg for fast metrics."""
    info = probe_media(mp4_path)
    w, h = info["width"], info["height"]
    if w <= 0 or h <= 0:
        return np.zeros((0, 1, 1, 3), dtype=np.uint8)
    scale_w = min(w, max_width)
    scale_h = int(round(h * (scale_w / w)))
    scale_h = max(2, scale_h - (scale_h % 2))
    scale_w = max(2, scale_w - (scale_w % 2))

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(mp4_path),
        "-vf",
        f"fps={sample_fps},scale={scale_w}:{scale_h}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = _run_cmd(cmd).stdout
    frame_bytes = scale_w * scale_h * 3
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        return np.zeros((0, scale_h, scale_w, 3), dtype=np.uint8)
    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8)
    return arr.reshape((n_frames, scale_h, scale_w, 3))


def decode_audio_mono(mp4_path: Path, sr: int = 44100) -> tuple[np.ndarray, int]:
    """Decode mono float32 audio waveform in [-1, 1] via ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(mp4_path),
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "wav",
            tmp.name,
        ]
        try:
            _run_cmd(cmd)
        except subprocess.CalledProcessError:
            return np.zeros(0, dtype=np.float32), sr
        with wave.open(tmp.name, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return pcm, wf.getframerate()


def compute_video_stats(frames: np.ndarray) -> dict:
    if frames.shape[0] == 0:
        return {"video_sharpness_laplacian": None, "video_temporal_motion": None}
    # Grayscale luminance
    gray = (
        0.299 * frames[..., 0].astype(np.float32)
        + 0.587 * frames[..., 1].astype(np.float32)
        + 0.114 * frames[..., 2].astype(np.float32)
    )
    # 4-neighbor Laplacian variance (mean across frames)
    lap = (
        gray[:, :-2, 1:-1]
        + gray[:, 2:, 1:-1]
        + gray[:, 1:-1, :-2]
        + gray[:, 1:-1, 2:]
        - 4.0 * gray[:, 1:-1, 1:-1]
    )
    sharpness = float(np.mean(np.var(lap, axis=(1, 2))))
    if frames.shape[0] > 1:
        motion = float(np.mean(np.abs(np.diff(gray, axis=0))))
    else:
        motion = 0.0
    return {
        "video_sharpness_laplacian": round(sharpness, 2),
        "video_temporal_motion": round(motion, 3),
    }


def compute_audio_stats(wav: np.ndarray, sr: int) -> dict:
    if wav.size == 0:
        return {"rms": None, "peak": None, "hf_energy_ratio_8k": None, "spectral_centroid_hz": None}
    rms = float(np.sqrt(np.mean(wav**2)))
    peak = float(np.max(np.abs(wav)))
    spec = np.abs(np.fft.rfft(wav))
    power = spec**2
    freqs = np.fft.rfftfreq(wav.size, d=1.0 / sr)
    total_power = float(np.sum(power)) + 1e-12
    hf_ratio = float(np.sum(power[freqs >= 8000.0]) / total_power)
    centroid = float(np.sum(freqs * spec) / (float(np.sum(spec)) + 1e-12))
    return {
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "hf_energy_ratio_8k": round(hf_ratio, 5),
        "spectral_centroid_hz": round(centroid, 2),
    }


def compare_pair(
    cand_frames: np.ndarray,
    ref_frames: np.ndarray,
    cand_wav: np.ndarray,
    ref_wav: np.ndarray,
) -> dict:
    out: dict = {}
    t = min(cand_frames.shape[0], ref_frames.shape[0])
    if t > 0 and cand_frames.shape[1:] == ref_frames.shape[1:]:
        diff = cand_frames[:t].astype(np.float32) - ref_frames[:t].astype(np.float32)
        mse = float(np.mean(diff**2))
        mae = float(np.mean(np.abs(diff)))
        psnr = 99.0 if mse < 1e-9 else 10.0 * math.log10((255.0**2) / mse)
        out["vs_ref_pixel"] = {"pixel_psnr": round(psnr, 2), "pixel_mae": round(mae, 2)}

    n = min(cand_wav.size, ref_wav.size)
    if n > 0:
        a = cand_wav[:n]
        b = ref_wav[:n]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
        cos = float(np.dot(a, b) / denom)
        rel_l2 = float(np.linalg.norm(a - b) / (float(np.linalg.norm(b)) + 1e-12))
        out["vs_ref_audio"] = {"cosine": round(cos, 4), "rel_l2": round(rel_l2, 4)}
    return out


def make_contact_sheet(mp4_path: Path, grid_path: Path, duration_s: float) -> None:
    """Create a 2x2 keyframe contact sheet using ffmpeg tile filter."""
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(duration_s, 1.0)
    fps = 4.0 / dur
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(mp4_path),
        "-vf",
        f"fps={fps:.4f},scale=640:-2,tile=2x2:padding=4:color=0x111827",
        "-frames:v",
        "1",
        str(grid_path),
    ]
    _run_cmd(cmd)


def transcode_web_mp4(src: Path, dst: Path, height: int = 540, crf: int = 24) -> None:
    """Create a compact browser-ready H.264/AAC faststart MP4 for GitHub Pages."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        f"scale=-2:{height}",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    _run_cmd(cmd)


def evaluate_run(run_dir: Path, ref_dir: Path | None = None, make_web: bool = False) -> Path:
    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {"run_id": run_dir.name, "prompts": {}}
    videos_dir = run_dir / "videos"
    grids_dir = run_dir / "grids"
    web_dir = run_dir / "web_videos"

    mp4s = sorted(videos_dir.glob("*.mp4")) if videos_dir.is_dir() else []
    metrics_by_prompt: dict[str, dict] = {}

    for mp4 in mp4s:
        pid = mp4.stem
        info = probe_media(mp4)
        frames = decode_video_rgb(mp4)
        wav, sr = decode_audio_mono(mp4)
        vstats = compute_video_stats(frames)
        astats = compute_audio_stats(wav, sr)

        grid_out = grids_dir / f"{pid}_grid.png"
        try:
            make_contact_sheet(mp4, grid_out, info["duration_s"])
        except Exception as exc:
            print(f"[metrics] Warning: contact sheet failed for {pid}: {exc}")

        if make_web:
            try:
                transcode_web_mp4(mp4, web_dir / f"{pid}.mp4")
            except Exception as exc:
                print(f"[metrics] Warning: web transcode failed for {pid}: {exc}")

        entry = {
            "prompt_id": pid,
            "media": info,
            **vstats,
            "audio_stats": astats,
            "grid_file": f"grids/{pid}_grid.png" if grid_out.is_file() else None,
        }
        if pid in meta.get("prompts", {}):
            entry["wall_seconds"] = meta["prompts"][pid].get("wall_seconds")
            entry["peak_hbm_gib"] = meta["prompts"][pid].get("peak_hbm_gib")

        if ref_dir is not None:
            ref_mp4 = ref_dir / "videos" / f"{pid}.mp4"
            if ref_mp4.is_file():
                ref_frames = decode_video_rgb(ref_mp4)
                ref_wav, _ = decode_audio_mono(ref_mp4)
                entry.update(compare_pair(frames, ref_frames, wav, ref_wav))

        metrics_by_prompt[pid] = entry
        print(
            f"[metrics] {pid}: sharp={vstats['video_sharpness_laplacian']} "
            f"motion={vstats['video_temporal_motion']} rms={astats['rms']} "
            f"hf8k={astats['hf_energy_ratio_8k']}"
        )

    def _avg(vals: list[float | None]) -> float | None:
        clean = [v for v in vals if isinstance(v, (int, float))]
        return round(sum(clean) / len(clean), 3) if clean else None

    aggregate = {
        "num_evaluated": len(metrics_by_prompt),
        "mean_wall_seconds": _avg([m.get("wall_seconds") for m in metrics_by_prompt.values()]),
        "mean_sharpness": _avg([m.get("video_sharpness_laplacian") for m in metrics_by_prompt.values()]),
        "mean_motion": _avg([m.get("video_temporal_motion") for m in metrics_by_prompt.values()]),
        "mean_audio_rms": _avg([m["audio_stats"].get("rms") for m in metrics_by_prompt.values()]),
        "mean_audio_hf8k": _avg([m["audio_stats"].get("hf_energy_ratio_8k") for m in metrics_by_prompt.values()]),
        "mean_pixel_psnr_vs_ref": _avg(
            [m.get("vs_ref_pixel", {}).get("pixel_psnr") for m in metrics_by_prompt.values()]
        ),
        "mean_audio_cosine_vs_ref": _avg(
            [m.get("vs_ref_audio", {}).get("cosine") for m in metrics_by_prompt.values()]
        ),
    }

    out = {
        "run_id": meta.get("run_id", run_dir.name),
        "ref_run_id": ref_dir.name if ref_dir else None,
        "aggregate": aggregate,
        "prompts": metrics_by_prompt,
    }
    out_path = run_dir / "metrics.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[metrics] Saved {out_path}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MAGI-2 run outputs (video/audio metrics + contact sheets).")
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed run directory (e.g. runs/teacher_16s_bf16).")
    parser.add_argument("--ref-dir", type=Path, default=None, help="Optional reference run directory for PSNR/cosine.")
    parser.add_argument("--make-web-mp4", action="store_true", help="Also transcode compact 540p web MP4s for GitHub Pages.")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("ffmpeg and ffprobe are required on PATH")

    evaluate_run(args.run_dir, args.ref_dir, make_web=args.make_web_mp4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
