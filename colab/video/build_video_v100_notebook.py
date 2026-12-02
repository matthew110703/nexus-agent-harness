"""Reproducible generator for colab/Nexus_Video_Studio_v1.0.0.ipynb."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any


def _md(text: str) -> dict[str, Any]:
    lines = text.strip("\n").splitlines(keepends=True)
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code(text: str) -> dict[str, Any]:
    body = text.strip("\n")
    ast.parse(body)
    lines = body.splitlines(keepends=True)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def build_video_v100_notebook() -> dict[str, Any]:
    cells: list[dict[str, Any]] = [
        _md(
            """
# Nexus Video Studio — Standalone Video Generation Notebook (v1.0.0)

Dedicated Colab runtime for **LTX-2.5 (22B Distilled)** and **HunyuanVideo-1.5 (8.3B)**, completely isolated from Nexus Model Lab (`v2.4.0`) and DeepSeek Harness.

### What this notebook runs
- **Drive Integrity Audit**: Verifies `LTX-2.5/`, `HunyuanVideo-1.5/`, `Qwen2.5-VL-7B-Instruct/`, `byt5-small/`, `Glyph-SDXL-v2/`, `FLUX.1-Redux-dev/`, and optional `FLUX.2-klein-4B/`.
- **Isolated Python 3.12 Worker Venvs (`uv`)**: Separate dependency trees for LTX-2.5 and HunyuanVideo-1.5 (`transformers==4.57.1`, `diffusers==0.35.0`, `numpy==1.26.4`) so neither conflicts with Colab's Python 3.13 environment.
- **Standalone FastAPI Backend (`127.0.0.1:7865`) + React Studio SPA**: Exposed securely via Cloudflare Quick Tunnel with Single-Clip (T2V / I2V / FLF2V), Last-Frame Handoff, Scene Storyboard Director, and Drive-persisted outputs (`MyDrive/Nexus/video-studio/`).
"""
        ),
        _md("## 1. Configuration and paths"),
        _code(
            """
# @title
import os
import secrets
from pathlib import Path

NEXUS_DRIVE_ROOT = Path("/content/drive/MyDrive/Nexus")
NEXUS_REPO_URL = "https://github.com/matthew110703/nexus-agent-harness.git"
NEXUS_GIT_REF = ""  # Empty -> origin/main

NEXUS_REPO_DIR = Path("/content/nexus-video-repo")
NEXUS_VIDEO_STAGE_DIR = Path("/content/nexus-video-staged")
NEXUS_VIDEO_VENVS_DIR = Path("/content/nexus-video-venvs")
NEXUS_VIDEO_HOST = "127.0.0.1"
NEXUS_VIDEO_PORT = 7865

# Optional auth token (leave empty for open tunnel URL or set a secret token)
NEXUS_VIDEO_API_KEY = os.environ.get("NEXUS_VIDEO_API_KEY", "")

os.environ["NEXUS_VIDEO_DRIVE_ROOT"] = str(NEXUS_DRIVE_ROOT)
os.environ["NEXUS_VIDEO_MODELS_ROOT"] = str(NEXUS_DRIVE_ROOT / "models")
os.environ["NEXUS_VIDEO_STUDIO_ROOT"] = str(NEXUS_DRIVE_ROOT / "video-studio")
os.environ["NEXUS_VIDEO_STAGE_DIR"] = str(NEXUS_VIDEO_STAGE_DIR)
os.environ["NEXUS_VIDEO_VENVS_DIR"] = str(NEXUS_VIDEO_VENVS_DIR)
os.environ["NEXUS_VIDEO_HOST"] = NEXUS_VIDEO_HOST
os.environ["NEXUS_VIDEO_PORT"] = str(NEXUS_VIDEO_PORT)
os.environ["NEXUS_VIDEO_API_KEY"] = NEXUS_VIDEO_API_KEY
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

NEXUS_VIDEO_PROCS = {}
print("[CONFIG] Nexus Video Studio v1.0.0 paths configured.")
"""
        ),
        _md("## 2. Mount Drive, Checkout Repo, Detect Hardware & Verify Video Models"),
        _code(
            """
# @title
import shutil
import subprocess
import sys
from google.colab import drive

drive.mount("/content/drive", force_remount=False)
assert NEXUS_DRIVE_ROOT.is_dir(), f"Expected Drive directory not found: {NEXUS_DRIVE_ROOT}"

for d in (NEXUS_VIDEO_STAGE_DIR, NEXUS_VIDEO_VENVS_DIR, NEXUS_DRIVE_ROOT / "video-studio"):
    d.mkdir(parents=True, exist_ok=True)

if not NEXUS_REPO_DIR.exists():
    subprocess.run(
        ["git", "clone", "--branch", "main", "--single-branch", NEXUS_REPO_URL, str(NEXUS_REPO_DIR)],
        check=True,
    )
subprocess.run(["git", "-C", str(NEXUS_REPO_DIR), "fetch", "origin", "main"], check=True)
target_ref = NEXUS_GIT_REF.strip() or "origin/main"
sha = subprocess.check_output(["git", "-C", str(NEXUS_REPO_DIR), "rev-parse", target_ref], text=True).strip()
subprocess.run(["git", "-C", str(NEXUS_REPO_DIR), "checkout", "--detach", sha], check=True)
print(f"[GIT] Checked out {target_ref} -> {sha}")

for p in (NEXUS_REPO_DIR / "nexus-video" / "src", NEXUS_REPO_DIR / "colab"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core.hardware import detect_hardware
from core.registry import ModelRegistry

hw = detect_hardware(Path("/content"))
print(
    f"[HW] GPU: {hw.gpu_name or 'CPU only'} | VRAM: {hw.vram_total_gib} GiB | "
    f"RAM Free: {hw.ram_available_gib:.1f}/{hw.ram_total_gib:.1f} GiB | Disk Free: {hw.disk_free_gib:.1f} GiB"
)

registry = ModelRegistry(NEXUS_DRIVE_ROOT / "models")
print("\\n=== Drive Video Model Inventory ===")
for m in registry.list_models():
    print(f"- {m.name} [{m.id}]: {m.status.upper()} ({m.size_gib:.1f} GiB)")
    if m.missing_files:
        print(f"    Missing: {', '.join(m.missing_files)}")
    for note in m.notes:
        print(f"    * {note}")
fk = registry.keyframe_status()
if fk:
    print(f"- Storyboard Keyframes ({fk.id}): {'READY' if fk.available else fk.reason}")
"""
        ),
        _md("## 3. Select Model (Automatic Venv & SSD Staging)"),
        _code(
            """
# @title
ACTIVE_MODEL = "auto (on-demand in UI)"  # @param ["auto (on-demand in UI)", "hunyuan-1.5", "ltx-2.5", "both"]
HUNYUAN_VARIANTS = "480p_t2v_distilled,480p_i2v_step_distilled,720p_sr_distilled"  # @param {type:"string"}

import os
import shutil
import subprocess
from pathlib import Path
from video.staging import stage_hunyuan15, stage_ltx25

# Ensure uv and lightweight server deps are installed
if shutil.which("uv") is None:
    subprocess.run(["pip", "install", "-q", "uv"], check=True)

subprocess.run(
    ["pip", "install", "-q", "-r", str(NEXUS_REPO_DIR / "nexus-video" / "requirements.txt")],
    check=True,
)

want_hunyuan = ACTIVE_MODEL in ("hunyuan-1.5", "both")
want_ltx25 = ACTIVE_MODEL in ("ltx-2.5", "both")

free_gib = shutil.disk_usage("/content").free / (1024 ** 3)
print(f"[AUTO] Mode: {ACTIVE_MODEL} | /content free SSD: {free_gib:.1f} GiB")

if ACTIVE_MODEL == "auto (on-demand in UI)":
    print("[AUTO] Skipping upfront staging. The Studio server will automatically provision the matching Python 3.12 venv and load the model you pick in the UI.")
else:
    if want_hunyuan and want_ltx25 and free_gib < 155.0:
        print(f"[WARN] Only {free_gib:.1f} GiB free on /content; staging both models needs ~145 GiB. Consider selecting one model or 'auto (on-demand in UI)'.")

    if want_hunyuan:
        hy_venv = NEXUS_VIDEO_VENVS_DIR / "py312-hunyuan15"
        if not (hy_venv / "bin" / "python").is_file():
            print("[VENV] Creating isolated Python 3.12 venv for HunyuanVideo-1.5...")
            subprocess.run(["uv", "venv", "--python", "3.12", str(hy_venv)], check=True)
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(hy_venv / "bin" / "python"),
                    "torch==2.6.0",
                    "torchvision",
                    "transformers==4.57.1",
                    "diffusers==0.35.0",
                    "accelerate",
                    "safetensors",
                    "numpy==1.26.4",
                    "Pillow",
                    "imageio[ffmpeg]",
                    "einops",
                    "sentencepiece",
                ],
                check=True,
            )
        os.environ["NEXUS_VIDEO_HUNYUAN15_PYTHON"] = str(hy_venv / "bin" / "python")
        variants = [v.strip() for v in HUNYUAN_VARIANTS.split(",") if v.strip()]
        stage_hunyuan15(NEXUS_DRIVE_ROOT / "models", NEXUS_VIDEO_STAGE_DIR, variants=variants, on_status=print)

    if want_ltx25:
        ltx_venv = NEXUS_VIDEO_VENVS_DIR / "py312-ltx25"
        if not (ltx_venv / "bin" / "python").is_file():
            print("[VENV] Creating isolated Python 3.12 venv for LTX-2.5...")
            subprocess.run(["uv", "venv", "--python", "3.12", str(ltx_venv)], check=True)
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(ltx_venv / "bin" / "python"),
                    "torch>=2.6.0",
                    "torchvision",
                    "torchaudio",
                    "diffusers>=0.36.0",
                    "transformers>=4.57.0",
                    "accelerate",
                    "safetensors",
                    "Pillow",
                    "imageio[ffmpeg]",
                    "einops",
                ],
                check=True,
            )
        os.environ["NEXUS_VIDEO_LTX25_PYTHON"] = str(ltx_venv / "bin" / "python")
        stage_ltx25(NEXUS_DRIVE_ROOT / "models", NEXUS_VIDEO_STAGE_DIR, on_status=print)

print("[READY] Automatic environment setup complete.")
"""
        ),
        _md("## 4. Build UI (if needed), Start Nexus Video Studio (port 7865) & Open Tunnel"),
        _code(
            """
# @title
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ui_dir = NEXUS_REPO_DIR / "nexus-video" / "ui"
ui_dist = ui_dir / "dist"
if not (ui_dist / "index.html").is_file():
    print("[UI] Building standalone React + Vite frontend...")
    subprocess.run(["npm", "ci", "--silent"], cwd=str(ui_dir), check=True)
    subprocess.run(["npm", "run", "build"], cwd=str(ui_dir), check=True)

# Ensure cloudflared is installed
if shutil.which("cloudflared") is None:
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            "-o",
            "/usr/local/bin/cloudflared",
        ],
        check=True,
    )
    subprocess.run(["chmod", "+x", "/usr/local/bin/cloudflared"], check=True)

# Stop any prior instance
for name, proc in list(NEXUS_VIDEO_PROCS.items()):
    if proc.poll() is None:
        proc.terminate()
NEXUS_VIDEO_PROCS.clear()

server_log = open("/content/nexus-video-server.log", "w")
server_proc = subprocess.Popen(
    [
        sys.executable,
        str(NEXUS_REPO_DIR / "nexus-video" / "src" / "main.py"),
        "--host",
        NEXUS_VIDEO_HOST,
        "--port",
        str(NEXUS_VIDEO_PORT),
    ],
    stdout=server_log,
    stderr=subprocess.STDOUT,
)
NEXUS_VIDEO_PROCS["server"] = server_proc

# Wait for /api/health
health_url = f"http://{NEXUS_VIDEO_HOST}:{NEXUS_VIDEO_PORT}/api/health"
for _ in range(40):
    try:
        with urllib.request.urlopen(health_url, timeout=2) as resp:
            if resp.status == 200:
                print(f"[SERVER] Nexus Video Studio online at {health_url}")
                break
    except Exception:
        time.sleep(0.5)
else:
    raise RuntimeError("Nexus Video Studio failed to start; inspect /content/nexus-video-server.log")

tunnel_log_path = Path("/content/nexus-video-tunnel.log")
tunnel_log = open(tunnel_log_path, "w")
tunnel_proc = subprocess.Popen(
    ["cloudflared", "tunnel", "--url", f"http://{NEXUS_VIDEO_HOST}:{NEXUS_VIDEO_PORT}", "--no-autoupdate"],
    stdout=tunnel_log,
    stderr=subprocess.STDOUT,
)
NEXUS_VIDEO_PROCS["tunnel"] = tunnel_proc

public_url = None
url_re = re.compile(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com")
for _ in range(40):
    text = tunnel_log_path.read_text(encoding="utf-8", errors="ignore")
    m = url_re.search(text)
    if m:
        public_url = m.group(0)
        break
    time.sleep(0.5)

print("\\n========================================================")
print(f"  Nexus Video Studio URL: {public_url or 'Check /content/nexus-video-tunnel.log'}")
print("========================================================")
"""
        ),
        _md("## 5. Graceful Shutdown"),
        _code(
            """
# @title
for name, proc in list(NEXUS_VIDEO_PROCS.items()):
    if proc.poll() is None:
        print(f"[SHUTDOWN] Terminating {name} (pid={proc.pid})...")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
NEXUS_VIDEO_PROCS.clear()
print("[SHUTDOWN] All Nexus Video Studio processes stopped cleanly.")
"""
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(output_path: Path) -> Path:
    nb = build_video_v100_notebook()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output_path


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "Nexus_Video_Studio_v1.0.0.ipynb"
    write_notebook(out)
    print(f"Wrote {out}")
