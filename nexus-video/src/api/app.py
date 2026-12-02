"""FastAPI application for Nexus Video Studio (port 7865)."""

from __future__ import annotations

import asyncio
import json
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from api.auth import make_auth_dependency
from config import APP_VERSION, StudioConfig
from core.hardware import detect_hardware
from core.job_manager import EventBus, JobManager
from core.registry import ModelRegistry
from core.storage import StudioStorage
from core.worker_manager import WorkerManager
from pipeline.post_production import extract_last_frame
from pipeline.schemas import (
    ClipJobRequest,
    CreateProjectRequest,
    JobRecord,
    ModelsResponse,
    OutputRecord,
    RuntimeResponse,
    StoryboardProject,
    UpdateProjectRequest,
    UploadResponse,
)
from pipeline.storyboard import StoryboardOrchestrator


def _stream_file_range(path: Path, range_header: Optional[str]) -> Response:
    """Serve media files with full HTTP Range (206 Partial Content) support for video scrubbing."""
    file_size = path.stat().st_size
    media_type, _ = mimetypes.guess_type(path.name)
    media_type = media_type or "application/octet-stream"

    if not range_header or not range_header.startswith("bytes="):
        return FileResponse(
            path,
            media_type=media_type,
            headers={"Accept-Ranges": "bytes", "Cache-Control": "no-cache"},
        )

    range_spec = range_header.replace("bytes=", "", 1).split(",")[0].strip()
    parts = range_spec.split("-", 1)
    try:
        start = int(parts[0]) if parts[0] else 0
        end = int(parts[1]) if (len(parts) > 1 and parts[1]) else file_size - 1
    except ValueError:
        raise HTTPException(status_code=416, detail="Invalid Range header")

    if start >= file_size or end < start:
        raise HTTPException(status_code=416, detail="Requested Range Not Satisfiable")
    end = min(end, file_size - 1)
    chunk_length = end - start + 1

    def _iter_chunks() -> Any:
        with path.open("rb") as fh:
            fh.seek(start)
            remaining = chunk_length
            while remaining > 0:
                chunk = fh.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_length),
        "Cache-Control": "no-cache",
    }
    return StreamingResponse(_iter_chunks(), status_code=206, media_type=media_type, headers=headers)


def create_app(
    config: StudioConfig,
    *,
    min_file_bytes: bool = True,
) -> FastAPI:
    """Create and wire the standalone Nexus Video Studio FastAPI application."""
    config.ensure_directories()

    registry = ModelRegistry(config.models_root, min_file_bytes=min_file_bytes)
    storage = StudioStorage(config.studio_root)
    worker = WorkerManager(config)
    bus = EventBus()
    jobs = JobManager(config, registry, storage, worker, bus)
    storyboard = StoryboardOrchestrator(storage, registry, jobs)
    require_auth = make_auth_dependency(config.api_key)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            jobs.shutdown()

    app = FastAPI(title="Nexus Video Studio", version=APP_VERSION, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:7865", "http://localhost:7865"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.config = config
    app.state.registry = registry
    app.state.storage = storage
    app.state.worker = worker
    app.state.jobs = jobs
    app.state.storyboard = storyboard
    app.state.bus = bus

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": APP_VERSION}

    @app.get("/api/runtime", response_model=RuntimeResponse)
    def get_runtime(_auth: None = Depends(require_auth)) -> RuntimeResponse:
        hw = detect_hardware(config.stage_root if config.stage_root.exists() else config.studio_root)
        return RuntimeResponse(
            version=APP_VERSION,
            state=jobs.runtime_state,
            active_model_id=worker.active_model_id,
            active_job_id=jobs.active_job_id,
            cancellable=True,
            dry_run=config.dry_run_worker,
            gpu_name=hw.gpu_name,
            vram_used_gib=hw.vram_used_gib,
            vram_total_gib=hw.vram_total_gib,
            ram_used_gib=hw.ram_used_gib,
            ram_total_gib=hw.ram_total_gib,
            ram_available_gib=hw.ram_available_gib,
            disk_free_gib=hw.disk_free_gib,
            hardware_tier=hw.tier,
            drive_root=str(config.drive_root),
            outputs_dir=str(config.outputs_dir),
        )

    @app.get("/api/models", response_model=ModelsResponse)
    def get_models(refresh: bool = False, _auth: None = Depends(require_auth)) -> ModelsResponse:
        models = registry.refresh() if refresh else registry.list_models()
        return ModelsResponse(
            models=models,
            keyframe_model=registry.keyframe_status(),
            models_root=str(config.models_root),
        )

    @app.post("/api/uploads", response_model=UploadResponse)
    async def upload_media(
        file: UploadFile = File(...),
        _auth: None = Depends(require_auth),
    ) -> UploadResponse:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(content) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Reference image exceeds 25 MB limit.")
        try:
            return storage.save_upload_bytes(file.filename or "frame.png", content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/jobs", response_model=JobRecord, status_code=201)
    def create_job(
        req: ClipJobRequest,
        _auth: None = Depends(require_auth),
    ) -> JobRecord:
        errors = registry.validate_request(req, allow_incomplete=config.dry_run_worker)
        if errors:
            raise HTTPException(status_code=422, detail={"errors": errors})
        if req.start_image_id and storage.resolve_upload_path(req.start_image_id) is None:
            raise HTTPException(status_code=422, detail={"errors": [f"Start image '{req.start_image_id}' not found."]})
        if req.end_image_id and storage.resolve_upload_path(req.end_image_id) is None:
            raise HTTPException(status_code=422, detail={"errors": [f"End image '{req.end_image_id}' not found."]})
        return jobs.submit_clip_job(req)

    @app.get("/api/jobs", response_model=list[JobRecord])
    def list_jobs(_auth: None = Depends(require_auth)) -> list[JobRecord]:
        return jobs.list_jobs()

    @app.get("/api/jobs/{job_id}", response_model=JobRecord)
    def get_job(job_id: str, _auth: None = Depends(require_auth)) -> JobRecord:
        rec = jobs.get_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return rec

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobRecord)
    def cancel_job(job_id: str, _auth: None = Depends(require_auth)) -> JobRecord:
        rec = jobs.cancel_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return rec

    @app.get("/api/outputs", response_model=list[OutputRecord])
    def list_outputs(_auth: None = Depends(require_auth)) -> list[OutputRecord]:
        return storage.list_outputs()

    @app.delete("/api/outputs/{output_id}")
    def delete_output(output_id: str, _auth: None = Depends(require_auth)) -> dict[str, Any]:
        ok = storage.delete_output(output_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Output '{output_id}' not found.")
        return {"deleted": True, "id": output_id}

    @app.post("/api/outputs/{output_id}/extract-frame", response_model=UploadResponse)
    def extract_output_last_frame(
        output_id: str,
        _auth: None = Depends(require_auth),
    ) -> UploadResponse:
        rec = storage.get_output(output_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Output '{output_id}' not found.")
        video_path = storage.studio_root / rec.video_rel_path
        tmp_png = storage.uploads_dir / f".extract_{output_id}.png"
        ok = extract_last_frame(video_path, tmp_png)
        if not ok or not tmp_png.is_file():
            raise HTTPException(status_code=500, detail="Failed to extract last frame from video.")
        try:
            return storage.register_upload_from_path(tmp_png, prefix="lastframe")
        finally:
            tmp_png.unlink(missing_ok=True)

    # ---- Storyboard Projects ----

    @app.get("/api/projects", response_model=list[StoryboardProject])
    def list_projects(_auth: None = Depends(require_auth)) -> list[StoryboardProject]:
        return storage.list_projects()

    @app.post("/api/projects", response_model=StoryboardProject, status_code=201)
    def create_project(
        req: CreateProjectRequest,
        _auth: None = Depends(require_auth),
    ) -> StoryboardProject:
        return storyboard.create_project(req)

    @app.get("/api/projects/{project_id}", response_model=StoryboardProject)
    def get_project(project_id: str, _auth: None = Depends(require_auth)) -> StoryboardProject:
        proj = storage.get_project(project_id)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        return proj

    @app.put("/api/projects/{project_id}", response_model=StoryboardProject)
    def update_project(
        project_id: str,
        req: UpdateProjectRequest,
        _auth: None = Depends(require_auth),
    ) -> StoryboardProject:
        proj = storyboard.update_project(project_id, req)
        if proj is None:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        return proj

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str, _auth: None = Depends(require_auth)) -> dict[str, Any]:
        if not storage.delete_project(project_id):
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        return {"deleted": True, "id": project_id}

    @app.post("/api/projects/{project_id}/shots/{shot_id}/generate", response_model=JobRecord, status_code=201)
    def generate_shot(
        project_id: str,
        shot_id: str,
        _auth: None = Depends(require_auth),
    ) -> JobRecord:
        try:
            return storyboard.enqueue_shot_generation(project_id, shot_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/render", response_model=JobRecord, status_code=201)
    def render_project(
        project_id: str,
        stitch_only: bool = False,
        _auth: None = Depends(require_auth),
    ) -> JobRecord:
        try:
            return storyboard.enqueue_project_render(project_id, stitch_only=stitch_only)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---- SSE Real-Time Events ----

    @app.get("/api/events")
    async def sse_events(request: Request, _auth: None = Depends(require_auth)) -> StreamingResponse:
        loop = asyncio.get_running_loop()
        q = bus.subscribe(loop)

        async def _stream() -> AsyncIterator[str]:
            try:
                # Send initial real runtime snapshot immediately on connect
                init_payload = {
                    "state": jobs.runtime_state,
                    "active_job_id": jobs.active_job_id,
                    "active_model_id": worker.active_model_id,
                }
                yield f"event: runtime_state\ndata: {json.dumps(init_payload)}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        evt = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"event: {evt['type']}\ndata: {json.dumps(evt['data'])}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                bus.unsubscribe(q)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ---- Media Streaming (HTTP Range) ----

    @app.get("/api/media/{rel_path:path}")
    def serve_media(
        rel_path: str,
        request: Request,
        _auth: None = Depends(require_auth),
    ) -> Response:
        media_path = storage.resolve_media_path(rel_path)
        if media_path is None:
            raise HTTPException(status_code=404, detail="Media file not found.")
        return _stream_file_range(media_path, request.headers.get("range"))

    # ---- Static React SPA Serving ----

    ui_dist = config.ui_dist_dir
    if ui_dist.is_dir() and (ui_dist / "index.html").is_file():

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> Response:
            if full_path.startswith("api/"):
                return JSONResponse({"detail": "Not found"}, status_code=404)
            candidate = (ui_dist / full_path).resolve()
            try:
                candidate.relative_to(ui_dist.resolve())
                if candidate.is_file():
                    return FileResponse(candidate)
            except ValueError:
                pass
            return FileResponse(ui_dist / "index.html")

    return app
