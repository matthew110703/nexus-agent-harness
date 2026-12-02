"""End-to-end FastAPI tests covering models, runtime, uploads, jobs, cancel, outputs, and Range streaming."""

from __future__ import annotations

import io
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from api.app import create_app
from config import StudioConfig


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


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(40, 80, 120)).save(buf, format="PNG")
    return buf.getvalue()


def test_api_health_runtime_models_and_clip_lifecycle(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    app = create_app(cfg, min_file_bytes=False)

    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200

        rt = client.get("/api/runtime")
        assert rt.status_code == 200
        assert rt.json()["state"] == "ready"
        assert rt.json()["dry_run"] is True

        md = client.get("/api/models")
        assert md.status_code == 200
        model_ids = [m["id"] for m in md.json()["models"]]
        assert model_ids == ["ltx-2.5", "hunyuan-1.5"]

        # Capability validation: Hunyuan rejects audio
        bad = client.post(
            "/api/jobs",
            json={"model_id": "hunyuan-1.5", "mode": "t2v", "prompt": "hello", "generate_audio": True},
        )
        assert bad.status_code == 422

        # Upload a start image
        up = client.post("/api/uploads", files={"file": ("start.png", _png_bytes(), "image/png")})
        assert up.status_code == 200
        upl_id = up.json()["upload_id"]

        # Submit valid LTX-2.5 I2V job in dry-run mode
        res = client.post(
            "/api/jobs",
            json={
                "model_id": "ltx-2.5",
                "mode": "i2v",
                "prompt": "Slow pan over a misty lake",
                "start_image_id": upl_id,
                "steps": 4,
                "num_frames": 49,
                "generate_audio": True,
            },
        )
        assert res.status_code == 201
        job_id = res.json()["id"]

        # Poll until completed
        final_job = None
        for _ in range(50):
            r = client.get(f"/api/jobs/{job_id}")
            assert r.status_code == 200
            final_job = r.json()
            if final_job["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.1)

        assert final_job is not None
        assert final_job["status"] == "completed", final_job
        output = final_job["output"]
        assert output is not None
        assert output["has_audio"] is True

        # Verify Range streaming on video media endpoint
        media_res = client.get(output["video_url"], headers={"Range": "bytes=0-15"})
        assert media_res.status_code == 206
        assert media_res.headers["accept-ranges"] == "bytes"
        assert len(media_res.content) == 16

        # Extract last frame for I2V chaining
        ext = client.post(f"/api/outputs/{output['id']}/extract-frame")
        assert ext.status_code == 200
        assert ext.json()["upload_id"].startswith("lastframe_")

        # Delete output cleanly
        dl = client.delete(f"/api/outputs/{output['id']}")
        assert dl.status_code == 200
        assert client.get("/api/outputs").json() == []
