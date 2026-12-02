"""Dedicated GGUF runtime for Mistral Small 3 / 3.2 (v7-Tekken) GGUF checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Optional

from core.capabilities import resolve_curated_template_path
from models.gguf_metadata import inspect_gguf_directory
from models.language.gguf_common import LlamaServerRuntimeBase


def select_mistral_template_file(model_path: Path) -> Optional[Path]:
    """Use the GGUF's native Mistral Jinja template when tool-capable; fall back to curated v7-Tekken template otherwise."""
    layout = inspect_gguf_directory(model_path if model_path.is_dir() else model_path.parent)
    hdr = layout.header
    if hdr is None or not hdr.template_has_tools or hdr.template_style != "mistral":
        return resolve_curated_template_path("mistral_small_3_2_nexus.jinja")
    return None


class GgufMistralModel:
    """Dedicated GGUF runtime wrapping `llama-server` for Mistral Small 3.x / Tekken GGUFs."""

    implementation = "gguf_mistral"

    def __init__(
        self,
        *,
        model_id: str,
        model_path: Path,
        architecture: str = "llama",
        port: int = 0,
        n_ctx: int = 16384,
        n_gpu_layers: int = 999,
        batch_size: int = 2048,
        ubatch_size: int = 512,
        threads: int = 0,
    ) -> None:
        self.model_id = model_id
        self.model_path = model_path
        self.architecture = architecture
        self.server = LlamaServerRuntimeBase(
            model_id=model_id,
            model_path=model_path,
            port=port,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            batch_size=batch_size,
            ubatch_size=ubatch_size,
            threads=threads,
            reasoning_format=None,
            merge_consecutive_roles=True,
            chat_template_file=select_mistral_template_file(model_path),
        )

    @property
    def last_usage(self) -> Optional[dict[str, int]]:
        return self.server.last_usage

    def is_ready(self) -> bool:
        return self.server.is_ready()

    def load(self, *, precision: Optional[str] = None) -> None:
        self.server.start()

    def unload(self) -> None:
        self.server.stop()

    def generate_stream(self, req: dict[str, Any]) -> Iterator[str]:
        yield from self.server.generate_chat_stream(req)
