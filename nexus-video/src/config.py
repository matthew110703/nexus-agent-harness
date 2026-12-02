"""Configuration loader for Nexus Video Studio (port 7865)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

APP_VERSION = "1.0.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7865


@dataclass(frozen=True)
class StudioConfig:
    """Resolved runtime paths and server settings for Nexus Video Studio."""

    host: str
    port: int
    drive_root: Path
    models_root: Path
    studio_root: Path
    outputs_dir: Path
    projects_dir: Path
    uploads_dir: Path
    stage_root: Path
    ui_dist_dir: Path
    api_key: Optional[str] = None
    dry_run_worker: bool = False
    ltx25_python: Optional[str] = None
    hunyuan15_python: Optional[str] = None
    flux_python: Optional[str] = None

    def ensure_directories(self) -> None:
        """Create required local and Drive-backed studio directories."""
        for directory in (
            self.studio_root,
            self.outputs_dir,
            self.projects_dir,
            self.uploads_dir,
            self.stage_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_studio_config() -> StudioConfig:
    """Build StudioConfig from environment variables with safe local defaults."""
    repo_root = Path(__file__).resolve().parents[1]
    drive_root = Path(
        os.environ.get("NEXUS_VIDEO_DRIVE_ROOT")
        or os.environ.get("NEXUS_DRIVE_ROOT")
        or "/content/drive/MyDrive/Nexus"
    )
    models_root = Path(os.environ.get("NEXUS_VIDEO_MODELS_ROOT") or str(drive_root / "models"))
    studio_root = Path(os.environ.get("NEXUS_VIDEO_STUDIO_ROOT") or str(drive_root / "video-studio"))
    stage_root = Path(os.environ.get("NEXUS_VIDEO_STAGE_DIR") or "/content/nexus-video-staged")
    ui_dist_dir = Path(os.environ.get("NEXUS_VIDEO_UI_DIST") or str(repo_root / "ui" / "dist"))

    api_key_raw = os.environ.get("NEXUS_VIDEO_API_KEY", "").strip()
    dry_run_raw = os.environ.get("NEXUS_VIDEO_DRY_RUN", "").strip().lower()

    return StudioConfig(
        host=os.environ.get("NEXUS_VIDEO_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST,
        port=int(os.environ.get("NEXUS_VIDEO_PORT", str(DEFAULT_PORT))),
        drive_root=drive_root,
        models_root=models_root,
        studio_root=studio_root,
        outputs_dir=studio_root / "outputs",
        projects_dir=studio_root / "projects",
        uploads_dir=studio_root / "uploads",
        stage_root=stage_root,
        ui_dist_dir=ui_dist_dir,
        api_key=api_key_raw or None,
        dry_run_worker=dry_run_raw in ("1", "true", "yes", "on"),
        ltx25_python=os.environ.get("NEXUS_VIDEO_LTX25_PYTHON", "").strip() or None,
        hunyuan15_python=os.environ.get("NEXUS_VIDEO_HUNYUAN15_PYTHON", "").strip() or None,
        flux_python=os.environ.get("NEXUS_VIDEO_FLUX_PYTHON", "").strip() or None,
    )
