"""Scene-based Storyboard orchestrator with continuity handoff and selective regen."""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path
from typing import Optional

from core.job_manager import JobManager
from core.registry import ModelRegistry
from core.storage import StudioStorage, utc_now_iso
from pipeline.post_production import extract_last_frame, stitch_storyboard_clips
from pipeline.schemas import (
    ClipJobRequest,
    CreateProjectRequest,
    JobRecord,
    ShotSpec,
    StoryboardProject,
    UpdateProjectRequest,
)


def compute_shot_hash(shot: ShotSpec, *, prev_shot_last_frame: Optional[str] = None) -> str:
    """Stable hash of a shot's effective generation inputs for selective regeneration."""
    payload = {
        "prompt": shot.prompt,
        "negative_prompt": shot.negative_prompt,
        "model_id": shot.model_id,
        "variant_id": shot.variant_id,
        "mode": shot.mode,
        "continuity": shot.continuity,
        "width": shot.width,
        "height": shot.height,
        "num_frames": shot.num_frames,
        "fps": shot.fps,
        "steps": shot.steps,
        "guidance_scale": shot.guidance_scale,
        "seed": shot.seed,
        "generate_audio": shot.generate_audio,
        "enable_sr": shot.enable_sr,
        "sr_target": shot.sr_target,
        "start_image_id": prev_shot_last_frame if shot.continuity == "last_frame_handoff" else shot.start_image_id,
        "end_image_id": shot.end_image_id,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class StoryboardOrchestrator:
    """Manages multi-scene Storyboard projects, continuity chaining, and master stitching."""

    def __init__(
        self,
        storage: StudioStorage,
        registry: ModelRegistry,
        jobs: JobManager,
    ) -> None:
        self._storage = storage
        self._registry = registry
        self._jobs = jobs

    def create_project(self, req: CreateProjectRequest) -> StoryboardProject:
        now = utc_now_iso()
        project_id = f"proj_{secrets.token_hex(5)}"
        shots: list[ShotSpec] = []
        for idx, shot in enumerate(req.shots):
            if not shot.id:
                shot.id = f"shot_{idx + 1:02d}_{secrets.token_hex(3)}"
            shots.append(shot)
        project = StoryboardProject(
            id=project_id,
            title=req.title.strip(),
            description=req.description.strip(),
            created_at=now,
            updated_at=now,
            shots=shots,
        )
        self._storage.save_project(project)
        self._jobs.publish_project_update(project)
        return project

    def update_project(self, project_id: str, req: UpdateProjectRequest) -> Optional[StoryboardProject]:
        project = self._storage.get_project(project_id)
        if project is None:
            return None
        if req.title is not None:
            project.title = req.title.strip() or project.title
        if req.description is not None:
            project.description = req.description.strip()
        if req.shots is not None:
            # Mark shots whose effective inputs changed as pending
            prev_last_frame: Optional[str] = None
            updated_shots: list[ShotSpec] = []
            for idx, shot in enumerate(req.shots):
                if not shot.id:
                    shot.id = f"shot_{idx + 1:02d}_{secrets.token_hex(3)}"
                new_hash = compute_shot_hash(shot, prev_shot_last_frame=prev_last_frame)
                if shot.status == "completed" and shot.effective_hash and shot.effective_hash != new_hash:
                    shot.status = "pending"
                    shot.last_error = None
                updated_shots.append(shot)
                prev_last_frame = shot.last_frame_upload_id
            project.shots = updated_shots
        self._storage.save_project(project)
        self._jobs.publish_project_update(project)
        return project

    def _prepare_shot_request(self, project: StoryboardProject, shot_idx: int) -> ClipJobRequest:
        shot = project.shots[shot_idx]
        start_img_id = shot.start_image_id
        mode = shot.mode

        if shot.continuity == "last_frame_handoff" and shot_idx > 0:
            prev_shot = project.shots[shot_idx - 1]
            if prev_shot.last_frame_upload_id:
                start_img_id = prev_shot.last_frame_upload_id
                if mode == "t2v":
                    mode = "i2v"

        return ClipJobRequest(
            model_id=shot.model_id,
            variant_id=shot.variant_id,
            mode=mode,
            prompt=shot.prompt,
            negative_prompt=shot.negative_prompt,
            start_image_id=start_img_id,
            end_image_id=shot.end_image_id,
            width=shot.width,
            height=shot.height,
            num_frames=shot.num_frames,
            fps=shot.fps,
            steps=shot.steps,
            guidance_scale=shot.guidance_scale,
            seed=shot.seed,
            generate_audio=shot.generate_audio,
            enable_sr=shot.enable_sr,
            sr_target=shot.sr_target,
        )

    def _run_single_shot(self, job: JobRecord, project: StoryboardProject, shot_idx: int) -> None:
        shot = project.shots[shot_idx]
        shot.status = "generating"
        shot.last_error = None
        self._storage.save_project(project)
        self._jobs.publish_project_update(project)

        try:
            req = self._prepare_shot_request(project, shot_idx)
            output_rec = self._jobs.execute_clip_sync(job, req)
            shot.status = "completed"
            shot.output_id = output_rec.id
            shot.output_video_url = output_rec.video_url
            shot.output_thumbnail_url = output_rec.thumbnail_url
            shot.seed = output_rec.seed

            # Extract last frame automatically for downstream last_frame_handoff shots
            video_path = self._storage.studio_root / output_rec.video_rel_path
            tmp_last = self._storage.projects_dir / project.id / f"{shot.id}_last.png"
            if extract_last_frame(video_path, tmp_last):
                upl = self._storage.register_upload_from_path(tmp_last, prefix="handoff")
                shot.last_frame_upload_id = upl.upload_id

            prev_lf = project.shots[shot_idx - 1].last_frame_upload_id if shot_idx > 0 else None
            shot.effective_hash = compute_shot_hash(shot, prev_shot_last_frame=prev_lf)
            self._storage.save_project(project)
            self._jobs.publish_project_update(project)
        except Exception as exc:
            shot.status = "failed"
            shot.last_error = str(exc)
            self._storage.save_project(project)
            self._jobs.publish_project_update(project)
            raise

    def enqueue_shot_generation(self, project_id: str, shot_id: str) -> JobRecord:
        project = self._storage.get_project(project_id)
        if project is None:
            raise ValueError(f"Project '{project_id}' not found.")
        shot_idx = next((i for i, s in enumerate(project.shots) if s.id == shot_id), None)
        if shot_idx is None:
            raise ValueError(f"Shot '{shot_id}' not found in project '{project_id}'.")

        def _runner(job: JobRecord) -> None:
            live_proj = self._storage.get_project(project_id)
            if live_proj is None:
                raise RuntimeError(f"Project '{project_id}' disappeared.")
            idx = next((i for i, s in enumerate(live_proj.shots) if s.id == shot_id), None)
            if idx is None:
                raise RuntimeError(f"Shot '{shot_id}' disappeared.")
            self._run_single_shot(job, live_proj, idx)
            job.status = "completed"
            job.phase = "completed"
            job.message = f"Shot '{live_proj.shots[idx].title}' completed"
            job.cancellable = False
            job.output_id = live_proj.shots[idx].output_id
            job.finished_at = utc_now_iso()
            self._jobs._emit_job(job)

        return self._jobs.submit_custom_job(
            kind="shot",
            project_id=project_id,
            shot_id=shot_id,
            request_meta={"project_id": project_id, "shot_id": shot_id},
            runner=_runner,
        )

    def enqueue_project_render(self, project_id: str, *, stitch_only: bool = False) -> JobRecord:
        project = self._storage.get_project(project_id)
        if project is None:
            raise ValueError(f"Project '{project_id}' not found.")
        if not project.shots:
            raise ValueError("Project has no shots to render.")

        def _runner(job: JobRecord) -> None:
            live_proj = self._storage.get_project(project_id)
            if live_proj is None:
                raise RuntimeError(f"Project '{project_id}' disappeared.")

            if not stitch_only:
                for idx, shot in enumerate(live_proj.shots):
                    prev_lf = live_proj.shots[idx - 1].last_frame_upload_id if idx > 0 else None
                    expected_hash = compute_shot_hash(shot, prev_shot_last_frame=prev_lf)
                    if shot.status == "completed" and shot.output_id and shot.effective_hash == expected_hash:
                        continue
                    self._run_single_shot(job, live_proj, idx)

            # Stitch completed shots in order
            job.status = "post_processing"
            job.phase = "post_processing"
            job.message = "Stitching storyboard shots into master MP4..."
            self._jobs._set_runtime_state("post_processing")
            self._jobs._emit_job(job)

            clip_specs: list[dict[str, object]] = []
            for shot in live_proj.shots:
                if not shot.output_id:
                    raise RuntimeError(f"Shot '{shot.title}' has no rendered video clip.")
                out_rec = self._storage.get_output(shot.output_id)
                if out_rec is None:
                    raise RuntimeError(f"Output '{shot.output_id}' for shot '{shot.title}' is missing.")
                clip_specs.append(
                    {
                        "path": self._storage.studio_root / out_rec.video_rel_path,
                        "transition": shot.transition,
                        "transition_duration_s": shot.transition_duration_s,
                    }
                )

            master_path = self._storage.projects_dir / project_id / "master.mp4"
            meta = stitch_storyboard_clips(clip_specs, master_path)
            rel_master = master_path.relative_to(self._storage.studio_root).as_posix()
            live_proj.master_video_url = f"/api/media/{rel_master}"
            live_proj.master_drive_path = str(master_path)
            live_proj.master_duration_s = float(meta.get("duration_s") or 0.0)
            live_proj.last_error = None
            self._storage.save_project(live_proj)
            self._jobs.publish_project_update(live_proj)

            job.status = "completed"
            job.phase = "completed"
            job.message = f"Master storyboard rendered ({len(clip_specs)} shots)"
            job.cancellable = False
            job.finished_at = utc_now_iso()
            self._jobs._emit_job(job)

        return self._jobs.submit_custom_job(
            kind="storyboard_stitch" if stitch_only else "storyboard_render",
            project_id=project_id,
            request_meta={"project_id": project_id, "stitch_only": stitch_only},
            runner=_runner,
        )
