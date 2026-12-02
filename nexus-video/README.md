# Nexus Video Studio (v1.0.0)

Standalone video generation studio and Google Colab workflow for **LTX-2.5** and **HunyuanVideo-1.5** (plus optional **FLUX.2-klein-4B** keyframes), isolated from DeepSeek Harness and Nexus Model Lab.

## Features
- **Capability-Driven Registry (`/api/models`)**: Verifies actual Google Drive weights and exposes only real, supported capabilities per model (no fake settings or simulated progress).
- **LTX-2.5 (22B Distilled)**: Text-to-Video, Image-to-Video, First & Last Frame interpolation (`FLF2V`), synchronized audio-video generation, and 2x latent spatial upscaling.
- **HunyuanVideo-1.5 (8.3B)**: All 11 verified variants (480p/720p T2V & I2V, distilled & step-distilled), Qwen2.5-VL + ByT5 quoted-text glyph rendering, SigLIP I2V, `_bf16_cache` reuse, deferred latent 720p/1080p SR, and an automatic OOM memory-profile ladder (`A → B → C → D`).
- **Scene / Storyboard Director**: Multi-shot sequencing with `Last-Frame Handoff` continuity chaining, selective shot regeneration, and FFmpeg mastering (`cut`, `xfade`, `fade_black`, `-14 LUFS` audio normalization).
- **Desktop-First React + Vite UI (`ui/`)**: Restrained dark creative-tool interface served directly by FastAPI on port `7865`.

## Local Development

```bash
# 1. Start the FastAPI backend in dry-run mode (no GPU required)
NEXUS_VIDEO_DRY_RUN=1 NEXUS_VIDEO_DRIVE_ROOT=/tmp/nexus-video-demo python nexus-video/src/main.py

# 2. Run the Vite frontend dev server (proxies /api -> 127.0.0.1:7865)
cd nexus-video/ui
npm install
npm run dev
```

## Production UI Build

```bash
cd nexus-video/ui
npm run typecheck
npm run build
```

FastAPI automatically serves `nexus-video/ui/dist` when present.
