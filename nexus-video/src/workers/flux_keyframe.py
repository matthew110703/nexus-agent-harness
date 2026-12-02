"""Optional FLUX.2-klein-4B keyframe generator for Storyboard mode."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Callable, Optional

ProgressFn = Callable[[str, str, Optional[int], Optional[int]], None]


class FluxKeyframeBackend:
    """Generates fast 6-step storyboard keyframes from Drive FLUX.2-klein-4B."""

    def __init__(self) -> None:
        self._pipe: Any = None
        self._loaded_root: Optional[Path] = None

    def generate_keyframe(self, payload: dict[str, Any], emit_progress: ProgressFn) -> dict[str, Any]:
        import torch
        from diffusers import Flux2KleinPipeline  # type: ignore[import-not-found]

        models_root = Path(str(payload["models_root"]))
        stage_root = Path(str(payload["stage_root"]))
        staged = stage_root / "FLUX.2-klein-4B"
        model_dir = staged if (staged / "model_index.json").is_file() else (models_root / "FLUX.2-klein-4B")

        if self._pipe is None or self._loaded_root != model_dir:
            emit_progress("loading_model", "Loading FLUX.2-klein-4B keyframe generator...", None, None)
            pipe = Flux2KleinPipeline.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16)
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            self._pipe = pipe
            self._loaded_root = model_dir

        width = int(payload.get("width") or 848)
        height = int(payload.get("height") or 480)
        steps = int(payload.get("steps") or 6)
        seed = int(payload.get("seed") or 42)
        out_path = Path(str(payload["output_path"]))
        out_path.parent.mkdir(parents=True, exist_ok=True)

        emit_progress("generating", f"Generating keyframe ({width}x{height})...", 0, steps)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        image = self._pipe(
            prompt=str(payload["prompt"]),
            width=width,
            height=height,
            num_inference_steps=steps,
            generator=generator,
        ).images[0]
        image.save(out_path, format="PNG")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"output_path": str(out_path), "width": width, "height": height}
