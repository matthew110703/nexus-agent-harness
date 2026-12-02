"""Exclusive single-GPU subprocess worker manager with deterministic cancellation."""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from config import StudioConfig
from workers.protocol import WorkerBackend, WorkerCommand

ProgressCallback = Callable[[str, str, Optional[int], Optional[int]], None]


class WorkerCancelledError(RuntimeError):
    """Raised when the active worker subprocess is cancelled by the user."""


class WorkerExecutionError(RuntimeError):
    """Raised when the worker subprocess fails or exits unexpectedly."""


class WorkerManager:
    """Spawns and manages one isolated GPU worker subprocess at a time."""

    def __init__(self, config: StudioConfig) -> None:
        self._config = config
        self._src_dir = Path(__file__).resolve().parents[1]
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._backend: Optional[WorkerBackend] = None
        self._active_model_id: Optional[str] = None
        self._cancel_requested = False

    @property
    def active_backend(self) -> Optional[WorkerBackend]:
        return self._backend

    @property
    def active_model_id(self) -> Optional[str]:
        return self._active_model_id

    def _python_for_backend(
        self,
        backend: WorkerBackend,
        on_progress: Optional[ProgressCallback] = None,
    ) -> str:
        if backend == "ltx25" and self._config.ltx25_python:
            return self._config.ltx25_python
        if backend == "hunyuan15" and self._config.hunyuan15_python:
            return self._config.hunyuan15_python
        if backend == "flux" and self._config.flux_python:
            return self._config.flux_python

        # Automatic on-demand isolated Python 3.12 venv provisioning when NEXUS_VIDEO_VENVS_DIR is configured
        venvs_root_raw = os.environ.get("NEXUS_VIDEO_VENVS_DIR", "").strip()
        if venvs_root_raw and backend in ("ltx25", "hunyuan15"):
            import shutil

            venvs_root = Path(venvs_root_raw)
            venv_dir = venvs_root / (f"py312-{backend}")
            py_bin = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            if py_bin.is_file():
                return str(py_bin)
            if shutil.which("uv") is not None:
                if on_progress:
                    on_progress(
                        "loading_model",
                        f"Provisioning isolated Python 3.12 runtime for {backend} (first use)...",
                        None,
                        None,
                    )
                venvs_root.mkdir(parents=True, exist_ok=True)
                subprocess.run(["uv", "venv", "--python", "3.12", str(venv_dir)], check=True)
                pkgs = (
                    [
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
                    ]
                    if backend == "hunyuan15"
                    else [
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
                    ]
                )
                subprocess.run(["uv", "pip", "install", "--python", str(py_bin), *pkgs], check=True)
                return str(py_bin)
        return sys.executable

    def _kill_process_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._backend = None
        self._active_model_id = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if os.name == "nt":
                    proc.terminate()
                else:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if os.name == "nt":
                        proc.kill()
                    else:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    proc.wait(timeout=3)
        except Exception:
            pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def stop(self) -> None:
        """Terminate any running worker subprocess and release GPU memory."""
        with self._lock:
            self._kill_process_locked()

    def cancel_active(self) -> bool:
        """Immediately terminate the active worker to cancel an in-flight generation."""
        with self._lock:
            self._cancel_requested = True
            if self._proc is None:
                return False
            self._kill_process_locked()
            return True

    def _ensure_worker_started(
        self,
        backend: WorkerBackend,
        on_progress: Optional[ProgressCallback] = None,
    ) -> subprocess.Popen[str]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._backend == backend:
                return self._proc
            # Switching backend -> cleanly stop old process to guarantee VRAM release
            self._kill_process_locked()
            self._cancel_requested = False

            py_exe = self._python_for_backend(backend, on_progress=on_progress)
            runner_path = self._src_dir / "workers" / "runner.py"
            env = os.environ.copy()
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = str(self._src_dir) + (os.pathsep + existing_pp if existing_pp else "")
            env["PYTHONUNBUFFERED"] = "1"

            popen_kwargs: dict[str, Any] = {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "encoding": "utf-8",
                "bufsize": 1,
                "env": env,
            }
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True

            proc = subprocess.Popen([py_exe, str(runner_path), "--backend", backend], **popen_kwargs)
            self._proc = proc
            self._backend = backend
            return proc

    def execute(
        self,
        backend: WorkerBackend,
        op: str,
        payload: dict[str, Any],
        *,
        model_id: Optional[str] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        """Run a single RPC operation on the isolated worker and return its result payload."""
        effective_backend: WorkerBackend = "dry_run" if self._config.dry_run_worker else backend
        proc = self._ensure_worker_started(effective_backend, on_progress=on_progress)
        request_id = f"req_{secrets.token_hex(6)}"
        cmd = WorkerCommand(op=op, request_id=request_id, payload=payload)  # type: ignore[arg-type]

        if proc.stdin is None or proc.stdout is None:
            raise WorkerExecutionError("Worker process pipes unavailable.")

        try:
            proc.stdin.write(json.dumps(cmd.to_json_dict()) + "\n")
            proc.stdin.flush()
        except Exception as exc:
            self.stop()
            raise WorkerExecutionError(f"Failed to dispatch command to {effective_backend} worker: {exc}") from exc

        if model_id:
            self._active_model_id = model_id

        while True:
            line = proc.stdout.readline()
            if not line:
                stderr_tail = ""
                if proc.stderr is not None:
                    try:
                        stderr_tail = proc.stderr.read().strip()[-1000:]
                    except Exception:
                        pass
                was_cancelled = self._cancel_requested
                self.stop()
                if was_cancelled:
                    raise WorkerCancelledError("Generation cancelled by user.")
                raise WorkerExecutionError(
                    f"Worker '{effective_backend}' exited unexpectedly."
                    + (f"\n{stderr_tail}" if stderr_tail else "")
                )

            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue

            kind = evt.get("event")
            if kind == "progress":
                if on_progress is not None:
                    on_progress(
                        str(evt.get("phase") or ""),
                        str(evt.get("message") or ""),
                        evt.get("current_step"),
                        evt.get("total_steps"),
                    )
            elif kind == "result" and evt.get("request_id") == request_id:
                data = evt.get("data")
                return data if isinstance(data, dict) else {}
            elif kind == "error" and evt.get("request_id") == request_id:
                raise WorkerExecutionError(str(evt.get("error") or "Unknown worker error"))
