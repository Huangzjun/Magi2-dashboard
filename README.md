# MAGI-2 (482B) Step-Distillation Evaluation Pipeline & GitHub Pages Dashboard

Reusable inference comparison pipeline and interactive web dashboard for evaluating **MAGI-2-Dev (482B)** Teacher (16-step) vs Distilled Student (8-step) audio-video models on 8× Ascend NPU using the optimized **LightX2V** inference stack.

## Key Features

- **Reuses Optimized LightX2V Runner (`SP8 + EP8`)**: Single-load multi-prompt batch execution (`pipeline/batch_infer_lightx2v.py`) loads the 482B model **once** and runs all 12 curated benchmark prompts sequentially.
- **3 Ready-to-Use Inference Profiles**:
  - `bf16` (`configs/lightx2v_bf16_fast.json`): Lossless `mindie_fused_bf16 + FlashAttn3 + magi2_fast_load` — gold-standard quality A/B comparison.
  - `mxfp8` (`configs/lightx2v_mxfp8_online.json`): `mindie_fused_w8a8 + RainFusion FP8 (sparsity=0.8)` — fast online quantization straight from BF16 weights.
  - `mixed` (`configs/lightx2v_mixed_online.json`): `mindie_fused` full-resident (zero CPU offload) — peak deployment speed benchmark.
- **Zero-Copy Overlay-Shard LoRA Merge (`pipeline/merge_lora_checkpoint.py`)**: Route B freezes 100% of the 464B MoE experts and only updates 504 Dense/mHC tensors (~36.5 GB). The merger symlinks all 41 original shards untouched and writes only ~36.5 GB of overlay shards + updated `model.safetensors.index.json` (saving >900 GB disk I/O per checkpoint!).
- **12 Diverse Audio-Video Benchmark Prompts (`prompts/benchmark_12.json`)**: Covers lip-sync, musical instruments, fast sports, night reflections, fluid/fur physics, fire/particles, multi-speaker dialogue, mechanical vehicles, macro textures, native Chinese Peking Opera vocals, aerial parallax, and chalkboard text rendering.
- **Interactive GitHub Pages Dashboard (`docs/index.html`)**:
  - Synchronized side-by-side video playback (lockstep play/pause/seek + instant A/B audio solo switching)
  - 2×2 contact sheet view & per-prompt video/audio metrics
  - Phase-0 diagnostic probe showcase (8 real clips + Probe A4 / C2 charts)
  - Live Route B1 distillation training telemetry charts

## Quick Start

> **Note**: Wait until the 8 NPUs are idle before launching inference (the script automatically checks for active training jobs).

### 1. Generate 16-Step Teacher Reference (10s@720p Standard BF16, All 12 Prompts)
```bash
bash pipeline/run_compare.sh \
  --run-id teacher_16s_bf16 \
  --label "Teacher 16-step (BF16 · 10s@720p)" \
  --role teacher --mode bf16 --steps 16 --seconds 10.0
```

### 2. Evaluate a Distilled 8-Step Student LoRA Checkpoint (Auto Zero-Copy Merge, 10s@720p)
```bash
bash pipeline/run_compare.sh \
  --run-id student_step0200_8s_bf16 \
  --label "Student Step 200 (8-step BF16)" \
  --role student --mode bf16 --steps 8 --seconds 10.0 \
  --checkpoint-step 200 \
  --lora-path /path/to/student_lora_step00200.safetensors \
  --ref-run teacher_16s_bf16
```

### 3. Fast 4-Prompt Flagship Wave (10s@720p Standard BF16)
```bash
bash pipeline/run_compare.sh \
  --run-id student_step0200_8s_bf16 \
  --label "Student Step 200 (8-step BF16)" \
  --role student --mode bf16 --steps 8 --seconds 10.0 \
  --checkpoint-step 200 \
  --lora-path /path/to/student_lora_step00200.safetensors \
  --prompt-ids P01_lipsync_cafe,P03_basketball_dribble,P06_wok_flames_kitchen,P10_chinese_peking_opera \
  --ref-run teacher_16s_bf16
```

### 4. Rebuild & Publish Updates to GitHub Pages
```bash
GITHUB_TOKEN=<your_token> bash pipeline/publish_pages.sh "Add Step 500 Student vs Teacher 12-prompt results"
```
