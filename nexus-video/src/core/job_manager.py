"""Single-GPU job queue, real state machine, SSE event bus, and cancellation."""

from __future__ import annotations

import asyncio
import queue
import random
import secrets
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from config import StudioConfig
from core.registry import ModelRegistry
from core.storage import StudioStorage, utc_now_iso
from core.worker_manager import WorkerCancelledError, WorkerExecutionError, WorkerManager
from pipeline.post_production import extract_poster_thumbnail, probe_video_metadata
from pipeline.schemas import (
    ClipJobRequest,
    JobRecord,
    OutputRecord,
    RuntimeState,
    StoryboardProject,
)
from workers.protocol import WorkerBackend


class EventBus:
    """Thread-safe fan-out bus delivering real SSE events to connected clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers = [(lp, sub) for (lp, sub) in self._subscribers if sub is not q]

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        payload = {"type": event_type, "data": data}
        with self._lock:
            subs = list(self._subscribers)
        for loop, q in subs:
            if loop.is_closed():
                continue

            def _put(target_q: asyncio.Queue[dict[str, Any]] = q, item: dict[str, Any] = payload) -> None:
                try:
                    target_q.put_nowait(item)
                except asyncio.QueueFull:
                    try:
                        target_q.get_nowait()
                        target_q.put_nowait(item)
                    except Exception:
                        pass

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass


class JobManager:
    """Executes single-clip and storyboard jobs sequentially on the single GPU."""

    def __init__(
        self,
        config: StudioConfig,
        registry: ModelRegistry,
        storage: StudioStorage,
        worker: WorkerManager,
        bus: EventBus,
    ) -> None:
        self._config = config
        self._registry = registry
        self._storage = storage
        self._worker = worker
        self._bus = bus

        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._queue: queue.Queue[tuple[str, Callable[[JobRecord], None]]] = queue.Queue()
        self._active_job_id: Optional[str] = None
        self._runtime_state: RuntimeState = "ready"
        self._cancelled_ids: set[str] = set()
        self._stop_flag = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, name="nexus-video-jobs", daemon=True)
        self._thread.start()

    @property
    def runtime_state(self) -> RuntimeState:
        return self._runtime_state

    @property
    def active_job_id(self) -> Optional[str]:
        return self._active_job_id

    def shutdown(self) -> None:
        self._stop_flag.set()
        self._worker.stop()

    def _set_runtime_state(self, state: RuntimeState) -> None:
        self._runtime_state = state
        self._bus.publish(
            "runtime_state",
            {
                "state": state,
                "active_job_id": self._active_job_id,
                "active_model_id": self._worker.active_model_id,
            },
        )

    def _emit_job(self, job: JobRecord) -> None:
        self._bus.publish("job_updated", job.model_dump(mode="json"))

    def list_jobs(self, *, limit: int = 30) -> list[JobRecord]:
        with self._lock:
            items = list(self._jobs.values())
        return sorted(items, key=lambda j: j.created_at, reverse=True)[:limit]

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def submit_clip_job(self, req: ClipJobRequest) -> JobRecord:
        job_id = f"job_{secrets.token_hex(6)}"
        job = JobRecord(
            id=job_id,
            kind="clip",
            status="queued",
            phase="queued",
            message="Queued for GPU execution",
            cancellable=True,
            created_at=utc_now_iso(),
            request=req.model_dump(mode="json"),
        )
        with self._lock:
            self._jobs[job_id] = job
        self._emit_job(job)
        self._queue.put((job_id, lambda rec: self._execute_clip_job(rec, req)))
        return job

    def submit_custom_job(
        self,
        *,
        kind: str,
        project_id: Optional[str] = None,
        shot_id: Optional[str] = None,
        request_meta: Optional[dict[str, Any]] = None,
        runner: Callable[[JobRecord], None],
    ) -> JobRecord:
        job_id = f"job_{secrets.token_hex(6)}"
        job = JobRecord(
            id=job_id,
            kind=kind,  # type: ignore[arg-type]
            status="queued",
            phase="queued",
            message="Queued",
            cancellable=True,
            created_at=utc_now_iso(),
            request=request_meta or {},
            project_id=project_id,
            shot_id=shot_id,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._emit_job(job)
        self._queue.put((job_id, runner))
        return job

    def cancel_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in ("completed", "failed", "cancelled"):
                return job
            self._cancelled_ids.add(job_id)
            is_active = self._active_job_id == job_id
            if job.status == "queued":
                job.status = "cancelled"
                job.phase = "cancelled"
                job.message = "Cancelled before start"
                job.cancellable = False
                job.finished_at = utc_now_iso()
                self._emit_job(job)
                return job
        if is_active:
            self._worker.cancel_active()
        return job

    def _run_loop(self) -> None:
        while not self._stop_flag.is_set():
            try:
                job_id, fn = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job_id in self._cancelled_ids:
                    if job is not None and job.status != "cancelled":
                        job.status = "cancelled"
                        job.phase = "cancelled"
                        job.message = "Cancelled"
                        job.cancellable = False
                        job.finished_at = utc_now_iso()
                        self._emit_job(job)
                    continue
                self._active_job_id = job_id
                job.started_at = utc_now_iso()

            try:
                fn(job)
            except WorkerCancelledError:
                job.status = "cancelled"
                job.phase = "cancelled"
                job.message = "Generation cancelled"
                job.cancellable = False
                job.finished_at = utc_now_iso()
                self._emit_job(job)
            except Exception as exc:
                job.status = "failed"
                job.phase = "failed"
                job.error = str(exc)
                job.message = str(exc)
                job.cancellable = False
                job.finished_at = utc_now_iso()
                self._emit_job(job)
            finally:
                with self._lock:
                    self._active_job_id = None
                self._set_runtime_state("ready")

    def execute_clip_sync(self, job: JobRecord, req: ClipJobRequest) -> OutputRecord:
        """Execute a clip generation inside the current worker turn and return its OutputRecord."""
        model = self._registry.get_model(req.model_id)
        if model is None:
            raise WorkerExecutionError(f"Unknown model_id '{req.model_id}'.")

        caps = model.capabilities
        variant_id = self._registry.resolve_variant_id(req.model_id, req.mode, req.variant_id)
        variant_obj = next((v for v in caps.variants if v.id == variant_id), None)

        default_w, default_h = (848, 480)
        if variant_obj and "x" in variant_obj.default_resolution:
            parts = variant_obj.default_resolution.lower().split("x")
            default_w, default_h = int(parts[0]), int(parts[1])
        elif caps.resolutions:
            default_w, default_h = caps.resolutions[0].width, caps.resolutions[0].height

        width = req.width or default_w
        height = req.height or default_h
        fps = req.fps or caps.default_fps
        num_frames = req.num_frames or caps.default_frames
        steps = req.steps or (variant_obj.default_steps if variant_obj else caps.default_steps)
        guidance = req.guidance_scale if req.guidance_scale is not None else caps.default_guidance
        seed = req.seed if req.seed is not None else random.randint(1, 2_147_483_647)

        start_image_path: Optional[str] = None
        end_image_path: Optional[str] = None
        if req.start_image_id:
            p = self._storage.resolve_upload_path(req.start_image_id)
            if p is None:
                raise WorkerExecutionError(f"Start image upload '{req.start_image_id}' not found.")
            start_image_path = str(p)
        if req.end_image_id:
            p = self._storage.resolve_upload_path(req.end_image_id)
            if p is None:
                raise WorkerExecutionError(f"End image upload '{req.end_image_id}' not found.")
            end_image_path = str(p)

        output_id = f"vid_{secrets.token_hex(6)}"
        out_video_path = self._storage.outputs_dir / f"{output_id}.mp4"
        out_thumb_path = self._storage.outputs_dir / f"{output_id}.jpg"

        backend: WorkerBackend = "ltx25" if model.family == "ltx25" else "hunyuan15"

        def _on_progress(
            phase: str,
            message: str,
            current_step: Optional[int],
            total_steps: Optional[int],
        ) -> None:
            if phase == "loading_model":
                job.status = "loading_model"
                self._set_runtime_state("loading_model")
            elif phase == "upscaling":
                job.status = "upscaling"
                self._set_runtime_state("upscaling")
            elif phase == "post_processing":
                job.status = "post_processing"
                self._set_runtime_state("post_processing")
            else:
                job.status = "generating"
                self._set_runtime_state("generating")
            job.phase = phase or job.status
            job.message = message
            job.current_step = current_step
            job.total_steps = total_steps
            self._emit_job(job)

        job.status = "loading_model"
        job.phase = "loading_model"
        job.message = f"Preparing {model.name} worker..."
        self._set_runtime_state("loading_model")
        self._emit_job(job)

        worker_payload: dict[str, Any] = {
            "model_id": model.id,
            "family": model.family,
            "variant_id": variant_id,
            "models_root": str(self._config.models_root),
            "stage_root": str(self._config.stage_root),
            "mode": req.mode,
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "start_image_path": start_image_path,
            "end_image_path": end_image_path,
            "width": width,
            "height": height,
            "fps": fps,
            "num_frames": num_frames,
            "steps": steps,
            "guidance_scale": guidance,
            "seed": seed,
            "generate_audio": bool(req.generate_audio and caps.supports_audio),
            "enable_sr": bool(req.enable_sr and caps.supports_sr),
            "sr_target": req.sr_target or (caps.sr_targets[0] if (req.enable_sr and caps.sr_targets) else None),
            "memory_profile": req.memory_profile,
            "output_path": str(out_video_path),
        }

        result = self._worker.execute(
            backend,
            "generate",
            worker_payload,
            model_id=model.id,
            on_progress=_on_progress,
        )

        if not out_video_path.is_file():
            raise WorkerExecutionError("Worker completed without producing an output video file.")

        # Extract real metadata + poster thumbnail
        meta = probe_video_metadata(out_video_path)
        actual_w = int(result.get("width") or meta.get("width") or width)
        actual_h = int(result.get("height") or meta.get("height") or height)
        actual_fps = int(round(float(result.get("fps") or meta.get("fps") or fps)))
        duration_s = round(
            float(result.get("duration_s") or meta.get("duration_s") or (num_frames / max(actual_fps, 1))),
            2,
        )
        has_audio = bool(result.get("has_audio", meta.get("has_audio", False)))

        thumb_ok = extract_poster_thumbnail(out_video_path, out_thumb_path)
        video_rel = out_video_path.relative_to(self._storage.studio_root).as_posix()
        thumb_rel = out_thumb_path.relative_to(self._storage.studio_root).as_posix() if thumb_ok else None

        output_rec = OutputRecord(
            id=output_id,
            job_id=job.id,
            created_at=utc_now_iso(),
            model_id=model.id,
            model_name=model.name,
            variant_id=variant_id,
            mode=req.mode,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            width=actual_w,
            height=actual_h,
            fps=actual_fps,
            num_frames=num_frames,
            duration_s=duration_s,
            steps=steps,
            guidance_scale=guidance,
            seed=seed,
            has_audio=has_audio,
            sr_applied=worker_payload["sr_target"] if worker_payload["enable_sr"] else None,
            video_rel_path=video_rel,
            video_url=f"/api/media/{video_rel}",
            thumbnail_rel_path=thumb_rel,
            thumbnail_url=f"/api/media/{thumb_rel}" if thumb_rel else None,
            drive_path=str(out_video_path),
            file_size_bytes=out_video_path.stat().st_size,
            settings={
                "variant_id": variant_id,
                "mode": req.mode,
                "width": width,
                "height": height,
                "fps": fps,
                "num_frames": num_frames,
                "steps": steps,
                "guidance_scale": guidance,
                "seed": seed,
                "generate_audio": worker_payload["generate_audio"],
                "enable_sr": worker_payload["enable_sr"],
                "sr_target": worker_payload["sr_target"],
                "memory_profile": req.memory_profile,
            },
        )
        self._storage.add_output(output_rec)
        self._bus.publish("output_created", output_rec.model_dump(mode="json"))
        return output_rec

    def _execute_clip_job(self, job: JobRecord, req: ClipJobRequest) -> None:
        output_rec = self.execute_clip_sync(job, req)
        job.status = "completed"
        job.phase = "completed"
        job.message = f"Completed ({output_rec.width}x{output_rec.height}, {output_rec.duration_s:.1f}s)"
        job.cancellable = False
        job.output_id = output_rec.id
        job.output = output_rec
        job.finished_at = utc_now_iso()
        self._emit_job(job)

    def publish_project_update(self, project: StoryboardProject) -> None:
        self._bus.publish("project_updated", project.model_dump(mode="json"))
