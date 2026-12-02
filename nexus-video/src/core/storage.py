"""Atomic Drive-backed persistence for outputs, uploads, and storyboard projects."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from PIL import Image

from pipeline.schemas import OutputRecord, StoryboardProject, UploadResponse


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class StudioStorage:
    """Manages Drive-backed outputs index, uploaded frames, and storyboard manifests."""

    def __init__(self, studio_root: Path) -> None:
        self.studio_root = studio_root
        self.outputs_dir = studio_root / "outputs"
        self.projects_dir = studio_root / "projects"
        self.uploads_dir = studio_root / "uploads"
        self.outputs_index_path = self.outputs_dir / "index.json"
        self._lock = threading.Lock()
        for d in (self.outputs_dir, self.projects_dir, self.uploads_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ---- Uploads ----

    def save_upload_bytes(self, filename: str, content: bytes) -> UploadResponse:
        upload_id = f"upl_{secrets.token_hex(6)}"
        suffix = Path(filename).suffix.lower()
        if suffix not in (".png", ".jpg", ".jpeg", ".webp"):
            suffix = ".png"
        dest = self.uploads_dir / f"{upload_id}{suffix}"
        dest.write_bytes(content)
        try:
            with Image.open(dest) as img:
                width, height = img.size
        except Exception:
            dest.unlink(missing_ok=True)
            raise ValueError("Uploaded file is not a valid image.")

        rel = dest.relative_to(self.studio_root).as_posix()
        return UploadResponse(
            upload_id=upload_id,
            filename=dest.name,
            url=f"/api/media/{rel}",
            width=width,
            height=height,
            size_bytes=dest.stat().st_size,
        )

    def register_upload_from_path(self, source_image: Path, *, prefix: str = "frame") -> UploadResponse:
        if not source_image.is_file():
            raise FileNotFoundError(f"Image not found: {source_image}")
        upload_id = f"{prefix}_{secrets.token_hex(6)}"
        suffix = source_image.suffix.lower() or ".png"
        dest = self.uploads_dir / f"{upload_id}{suffix}"
        shutil.copy2(source_image, dest)
        with Image.open(dest) as img:
            width, height = img.size
        rel = dest.relative_to(self.studio_root).as_posix()
        return UploadResponse(
            upload_id=upload_id,
            filename=dest.name,
            url=f"/api/media/{rel}",
            width=width,
            height=height,
            size_bytes=dest.stat().st_size,
        )

    def resolve_upload_path(self, upload_id: str) -> Optional[Path]:
        if not upload_id:
            return None
        matches = sorted(self.uploads_dir.glob(f"{upload_id}.*"))
        return matches[0] if matches else None

    # ---- Outputs ----

    def _read_outputs_unlocked(self) -> list[OutputRecord]:
        if not self.outputs_index_path.is_file():
            return []
        try:
            raw = json.loads(self.outputs_index_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return []
            records: list[OutputRecord] = []
            for item in raw:
                try:
                    records.append(OutputRecord.model_validate(item))
                except Exception:
                    continue
            return records
        except Exception:
            return []

    def _write_outputs_unlocked(self, records: list[OutputRecord]) -> None:
        _atomic_write_json(self.outputs_index_path, [r.model_dump(mode="json") for r in records])

    def list_outputs(self) -> list[OutputRecord]:
        with self._lock:
            records = self._read_outputs_unlocked()
            # Keep only records whose video file still exists on disk
            live = [r for r in records if (self.studio_root / r.video_rel_path).is_file()]
            return sorted(live, key=lambda r: r.created_at, reverse=True)

    def get_output(self, output_id: str) -> Optional[OutputRecord]:
        for rec in self.list_outputs():
            if rec.id == output_id:
                return rec
        return None

    def add_output(self, record: OutputRecord) -> OutputRecord:
        with self._lock:
            records = self._read_outputs_unlocked()
            records = [r for r in records if r.id != record.id]
            records.insert(0, record)
            self._write_outputs_unlocked(records)
        return record

    def delete_output(self, output_id: str) -> bool:
        with self._lock:
            records = self._read_outputs_unlocked()
            target = next((r for r in records if r.id == output_id), None)
            if target is None:
                return False
            remaining = [r for r in records if r.id != output_id]
            self._write_outputs_unlocked(remaining)
        (self.studio_root / target.video_rel_path).unlink(missing_ok=True)
        if target.thumbnail_rel_path:
            (self.studio_root / target.thumbnail_rel_path).unlink(missing_ok=True)
        return True

    # ---- Storyboard Projects ----

    def _project_manifest(self, project_id: str) -> Path:
        return self.projects_dir / project_id / "manifest.json"

    def list_projects(self) -> list[StoryboardProject]:
        projects: list[StoryboardProject] = []
        if not self.projects_dir.is_dir():
            return projects
        for child in sorted(self.projects_dir.iterdir()):
            manifest = child / "manifest.json"
            if manifest.is_file():
                try:
                    data = json.loads(manifest.read_text(encoding="utf-8"))
                    projects.append(StoryboardProject.model_validate(data))
                except Exception:
                    continue
        return sorted(projects, key=lambda p: p.updated_at, reverse=True)

    def get_project(self, project_id: str) -> Optional[StoryboardProject]:
        manifest = self._project_manifest(project_id)
        if not manifest.is_file():
            return None
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            return StoryboardProject.model_validate(data)
        except Exception:
            return None

    def save_project(self, project: StoryboardProject) -> StoryboardProject:
        project.updated_at = utc_now_iso()
        manifest = self._project_manifest(project.id)
        _atomic_write_json(manifest, project.model_dump(mode="json"))
        return project

    def delete_project(self, project_id: str) -> bool:
        pdir = self.projects_dir / project_id
        if not pdir.is_dir():
            return False
        shutil.rmtree(pdir, ignore_errors=True)
        return True

    def resolve_media_path(self, rel_path: str) -> Optional[Path]:
        """Safely resolve a relative media path inside studio_root (blocks traversal)."""
        candidate = (self.studio_root / rel_path).resolve()
        root_resolved = self.studio_root.resolve()
        try:
            candidate.relative_to(root_resolved)
        except ValueError:
            return None
        return candidate if candidate.is_file() else None
