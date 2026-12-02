"""JSON-line RPC protocol between Nexus Video Studio server and isolated GPU workers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

WorkerBackend = Literal["ltx25", "hunyuan15", "flux", "dry_run"]


@dataclass
class WorkerCommand:
    """Command sent from WorkerManager to a worker subprocess over stdin."""

    op: Literal["load", "generate", "keyframe", "ping", "shutdown"]
    request_id: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorkerEvent:
    """Line-delimited JSON event emitted by a worker subprocess over stdout."""

    event: Literal["ready", "progress", "result", "error"]
    request_id: str = ""
    phase: str = ""
    message: str = ""
    current_step: Optional[int] = None
    total_steps: Optional[int] = None
    data: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)
