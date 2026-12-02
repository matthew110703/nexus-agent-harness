"""Isolated GPU worker subprocess entrypoint speaking JSON-lines over stdin/stdout."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

from workers.protocol import WorkerEvent


def _emit(evt: WorkerEvent) -> None:
    sys.stdout.write(json.dumps(evt.to_json_dict()) + "\n")
    sys.stdout.flush()


class DryRunBackend:
    """Deterministic local test backend (no GPU required) emitting real progress & valid MP4."""

    def generate(self, payload: dict[str, Any], emit_progress: Any) -> dict[str, Any]:
        steps = max(2, min(int(payload.get("steps") or 6), 12))
        width = int(payload.get("width") or 848)
        height = int(payload.get("height") or 480)
        fps = int(payload.get("fps") or 24)
        num_frames = int(payload.get("num_frames") or 49)
        duration_s = round(max(1.0, num_frames / max(fps, 1)), 2)
        out_path = Path(str(payload["output_path"]))
        out_path.parent.mkdir(parents=True, exist_ok=True)

        emit_progress("loading_model", f"[Dry-Run] Loading {payload.get('model_id')}", None, None)
        time.sleep(0.05)

        for step in range(1, steps + 1):
            emit_progress("generating", f"Denoising step {step} / {steps}", step, steps)
            time.sleep(0.03)

        if payload.get("enable_sr"):
            emit_progress("upscaling", f"Running latent SR ({payload.get('sr_target')})", None, None)
            time.sleep(0.04)

        has_audio = bool(payload.get("generate_audio"))
        if shutil.which("ffmpeg"):
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_s}",
            ]
            if has_audio:
                cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_s}"]
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
            if has_audio:
                cmd += ["-c:a", "aac", "-shortest"]
            cmd.append(str(out_path))
            subprocess.run(cmd, check=True, timeout=30)
        else:
            # Minimal MP4 header stub when ffmpeg is absent in unit-test environments
            out_path.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x00\x00\x08free")

        return {
            "output_path": str(out_path),
            "width": width,
            "height": height,
            "fps": fps,
            "duration_s": duration_s,
            "has_audio": has_audio,
        }


def _load_backend(name: str) -> Any:
    if name == "dry_run":
        return DryRunBackend()
    if name == "ltx25":
        from workers.ltx25_backend import LTX25Backend

        return LTX25Backend()
    if name == "hunyuan15":
        from workers.hunyuan15_backend import Hunyuan15Backend

        return Hunyuan15Backend()
    if name == "flux":
        from workers.flux_keyframe import FluxKeyframeBackend

        return FluxKeyframeBackend()
    raise ValueError(f"Unknown worker backend: {name!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nexus Video Studio isolated GPU worker")
    parser.add_argument("--backend", required=True, choices=["ltx25", "hunyuan15", "flux", "dry_run"])
    args = parser.parse_args()

    backend = _load_backend(args.backend)
    _emit(WorkerEvent(event="ready", message=f"Worker {args.backend} ready"))

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit(WorkerEvent(event="error", error=f"Invalid JSON command: {exc}"))
            continue

        req_id = str(cmd.get("request_id") or "")
        op = str(cmd.get("op") or "")
        payload = cmd.get("payload") if isinstance(cmd.get("payload"), dict) else {}

        if op == "shutdown":
            _emit(WorkerEvent(event="result", request_id=req_id, data={"ok": True}))
            break
        if op == "ping":
            _emit(WorkerEvent(event="result", request_id=req_id, data={"pong": True}))
            continue

        def _emit_progress(
            phase: str,
            message: str,
            current_step: Optional[int],
            total_steps: Optional[int],
        ) -> None:
            _emit(
                WorkerEvent(
                    event="progress",
                    request_id=req_id,
                    phase=phase,
                    message=message,
                    current_step=current_step,
                    total_steps=total_steps,
                )
            )

        try:
            if op == "generate":
                result = backend.generate(payload, _emit_progress)
            elif op == "keyframe":
                result = backend.generate_keyframe(payload, _emit_progress)
            else:
                raise ValueError(f"Unsupported worker op: {op!r}")
            _emit(WorkerEvent(event="result", request_id=req_id, data=result))
        except Exception as exc:
            tb = traceback.format_exc()
            sys.stderr.write(tb + "\n")
            sys.stderr.flush()
            _emit(WorkerEvent(event="error", request_id=req_id, error=str(exc)))


if __name__ == "__main__":
    main()
