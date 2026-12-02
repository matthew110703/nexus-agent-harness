"""Tests for Storyboard project CRUD, selective regeneration hashing, and rendering."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app
from config import StudioConfig
from pipeline.schemas import ShotSpec
from pipeline.storyboard import compute_shot_hash


def _make_config(tmp_path: Path) -> StudioConfig:
    return StudioConfig(
        host="127.0.0.1",
        port=7865,
        drive_root=tmp_path,
        models_root=tmp_path / "models",
        studio_root=tmp_path / "video-studio",
        outputs_dir=tmp_path / "video-studio" / "outputs",
        projects_dir=tmp_path / "video-studio" / "projects",
        uploads_dir=tmp_path / "video-studio" / "uploads",
        stage_root=tmp_path / "staged",
        ui_dist_dir=tmp_path / "no-ui",
        dry_run_worker=True,
    )


def test_shot_hash_changes_on_prompt_or_handoff() -> None:
    s1 = ShotSpec(id="sh1", prompt="A harbor at dawn", continuity="last_frame_handoff")
    h1 = compute_shot_hash(s1, prev_shot_last_frame="upl_a")
    h2 = compute_shot_hash(s1, prev_shot_last_frame="upl_b")
    assert h1 != h2


def test_storyboard_render_and_selective_invalidation(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, min_file_bytes=False)

    with TestClient(app) as client:
        create_res = client.post(
            "/api/projects",
            json={
                "title": "Harbor Sequence",
                "shots": [
                    {
                        "id": "sh_01",
                        "title": "Opening",
                        "prompt": "Wide shot of harbor fog",
                        "model_id": "ltx-2.5",
                        "mode": "t2v",
                        "continuity": "independent",
                        "steps": 4,
                        "num_frames": 49,
                    },
                    {
                        "id": "sh_02",
                        "title": "Follow",
                        "prompt": "Boat emerging from fog",
                        "model_id": "ltx-2.5",
                        "mode": "i2v",
                        "continuity": "last_frame_handoff",
                        "transition": "xfade",
                        "steps": 4,
                        "num_frames": 49,
                    },
                ],
            },
        )
        assert create_res.status_code == 201
        proj = create_res.json()
        pid = proj["id"]

        # Render full storyboard
        ren = client.post(f"/api/projects/{pid}/render")
        assert ren.status_code == 201
        job_id = ren.json()["id"]

        final_job = None
        for _ in range(80):
            j = client.get(f"/api/jobs/{job_id}").json()
            if j["status"] in ("completed", "failed", "cancelled"):
                final_job = j
                break
            time.sleep(0.1)

        assert final_job is not None and final_job["status"] == "completed", final_job

        updated_proj = client.get(f"/api/projects/{pid}").json()
        assert updated_proj["master_video_url"] is not None
        assert updated_proj["shots"][0]["status"] == "completed"
        assert updated_proj["shots"][0]["last_frame_upload_id"] is not None
        assert updated_proj["shots"][1]["status"] == "completed"

        # Editing Shot 2 prompt invalidates ONLY Shot 2 (Shot 1 remains completed)
        shots = updated_proj["shots"]
        shots[1]["prompt"] = "Boat approaching wooden pier in fog"
        put_res = client.put(f"/api/projects/{pid}", json={"shots": shots})
        assert put_res.status_code == 200
        after_edit = put_res.json()
        assert after_edit["shots"][0]["status"] == "completed"
        assert after_edit["shots"][1]["status"] == "pending"
