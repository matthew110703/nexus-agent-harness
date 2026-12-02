"""Dedicated official FLUX.2-dev Diffusers image-generation runtime (32B DiT + 24B Mistral3) with L4/A100 auto-fit."""

from __future__ import annotations

import base64
import gc
import inspect
import io
import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Optional

from models.base import GenerationCancelledError, ImageQualityProfile, QualityProfileSpec
from models.image.flux1_dev import (
    _enable_vae_memory_savers,
    discover_embedded_lora,
    resolve_lora_weight_file,
)

FLUX2_DEV_QUALITY_PROFILES: dict[ImageQualityProfile, QualityProfileSpec] = {
    "normal": QualityProfileSpec(name="normal", width=768, height=768, steps=20, guidance_scale=4.0),
    "detailed": QualityProfileSpec(name="detailed", width=1024, height=1024, steps=28, guidance_scale=4.0),
    "maximum": QualityProfileSpec(name="maximum", width=1024, height=1024, steps=50, guidance_scale=4.0),
}

# Hardware-tier thresholds (live free VRAM):
# - A100-80GB (>= 72 GiB free): Native BF16 + model CPU offload (~62–70 GiB peak, zero quantization loss).
# - Colab L4 (22.5 GiB) & A100-40GB (< 72 GiB free): 4-bit NF4 bitsandbytes (DiT + Mistral3) + CPU offload (~18–20 GiB peak).
BF16_OFFLOAD_FREE_VRAM_BYTES = 72 * 1024 ** 3


def resolve_flux2_dev_params(
    *,
    quality: ImageQualityProfile = "detailed",
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    num_images: int = 1,
) -> dict[str, Any]:
    if quality not in FLUX2_DEV_QUALITY_PROFILES:
        raise ValueError(f"Unsupported image quality profile {quality!r}; choose normal, detailed, or maximum")
    if num_images != 1:
        raise ValueError("Nexus enforces exactly 1 image per generation call (num_images must be 1)")
    spec = FLUX2_DEV_QUALITY_PROFILES[quality]
    w = int(width) if width is not None else spec.width
    h = int(height) if height is not None else spec.height
    s = int(steps) if steps is not None else spec.steps
    if w < 256 or w > 1536 or w % 16 != 0:
        raise ValueError("width must be a multiple of 16 between 256 and 1536 for FLUX.2-dev")
    if h < 256 or h > 1536 or h % 16 != 0:
        raise ValueError("height must be a multiple of 16 between 256 and 1536 for FLUX.2-dev")
    if s < 1 or s > 60:
        raise ValueError("steps must be between 1 and 60 for FLUX.2-dev")
    return {
        "quality": quality,
        "width": w,
        "height": h,
        "steps": s,
        "num_images": 1,
        "guidance_scale": spec.guidance_scale,
        "profile_spec": asdict(spec),
    }


def is_prequantized_flux2_checkpoint(model_path: Path) -> bool:
    """Return True if the FLUX.2-dev transformer config already declares `quantization_config` (e.g. bnb-4bit)."""
    cfg_path = model_path / "transformer" / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and bool(data.get("quantization_config"))
    except Exception:
        return False


class Flux2DevImageModel:
    """Dedicated Diffusers runtime for official `black-forest-labs/FLUX.2-dev` (`Flux2Pipeline`)."""

    implementation = "flux2_dev"

    def __init__(
        self,
        *,
        model_id: str,
        model_path: Path,
        architecture: str = "Flux2Pipeline",
        lora_path: Optional[str] = None,
        lora_scale: float = 0.85,
    ) -> None:
        self.model_id = model_id
        self.model_path = model_path
        self.architecture = architecture
        self.lora_path: Optional[Path] = Path(lora_path) if lora_path else discover_embedded_lora(model_path)
        self.lora_scale = max(0.0, min(2.0, float(lora_scale)))
        self.lora_loaded = False
        self.loaded_mode: str = "unloaded"
        self.pipe: Any = None

    def is_ready(self) -> bool:
        return self.pipe is not None

    def load(self, *, precision: Optional[str] = None) -> None:
        import torch  # type: ignore[import-not-found]
        from diffusers import Flux2Pipeline  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            raise RuntimeError("FLUX.2-dev image generation requires a CUDA GPU runtime")

        dtype = torch.bfloat16 if (precision == "bf16" or (precision is None and torch.cuda.is_bf16_supported())) else torch.float16
        try:
            free_vram, _ = torch.cuda.mem_get_info(0)
        except Exception:
            free_vram = 0

        if is_prequantized_flux2_checkpoint(self.model_path):
            pipe = Flux2Pipeline.from_pretrained(str(self.model_path), torch_dtype=dtype, local_files_only=True)
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            self.loaded_mode = "prequantized_cpu_offload"
        elif free_vram >= BF16_OFFLOAD_FREE_VRAM_BYTES:
            # A100-80GB / H100: native BF16 + model CPU offload (~62–70 GiB peak VRAM, zero quant loss).
            pipe = Flux2Pipeline.from_pretrained(
                str(self.model_path),
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            self.loaded_mode = "bf16_cpu_offload"
        else:
            # Colab L4 (22.5 GiB) or A100-40GB: 4-bit NF4 bitsandbytes (32B DiT + 24B Mistral3) + CPU offload (~18–20 GiB peak).
            pipe = self._load_nf4_quantized(dtype=dtype)

        _enable_vae_memory_savers(pipe)

        if self.lora_path is not None and self.lora_path.exists():
            lora_dir, weight_name = resolve_lora_weight_file(self.lora_path)
            pipe.load_lora_weights(str(lora_dir), weight_name=weight_name)
            self.lora_loaded = True
        else:
            self.lora_loaded = False

        self.pipe = pipe

    def _load_nf4_quantized(self, *, dtype: Any) -> Any:
        from diffusers import Flux2Pipeline  # type: ignore[import-not-found]

        try:
            from diffusers import BitsAndBytesConfig as DiffusersBnbConfig  # type: ignore[import-not-found]
            from diffusers import Flux2Transformer2DModel  # type: ignore[import-not-found]
            from transformers import AutoModelForImageTextToText  # type: ignore[import-not-found]
            from transformers import BitsAndBytesConfig as HfBnbConfig  # type: ignore[import-not-found]

            dit_bnb = DiffusersBnbConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            )
            txt_bnb = HfBnbConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            )
            transformer = Flux2Transformer2DModel.from_pretrained(
                str(self.model_path),
                subfolder="transformer",
                quantization_config=dit_bnb,
                torch_dtype=dtype,
                local_files_only=True,
            )
            extra_kwargs: dict[str, Any] = {"transformer": transformer}
            text_encoder_dir = self.model_path / "text_encoder"
            if text_encoder_dir.is_dir():
                try:
                    from transformers import Mistral3ForConditionalGeneration  # type: ignore[import-not-found]

                    extra_kwargs["text_encoder"] = Mistral3ForConditionalGeneration.from_pretrained(
                        str(self.model_path),
                        subfolder="text_encoder",
                        quantization_config=txt_bnb,
                        torch_dtype=dtype,
                        local_files_only=True,
                    )
                except Exception:
                    extra_kwargs["text_encoder"] = AutoModelForImageTextToText.from_pretrained(
                        str(self.model_path),
                        subfolder="text_encoder",
                        quantization_config=txt_bnb,
                        torch_dtype=dtype,
                        local_files_only=True,
                    )

            pipe = Flux2Pipeline.from_pretrained(
                str(self.model_path),
                torch_dtype=dtype,
                local_files_only=True,
                **extra_kwargs,
            )
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            self.loaded_mode = "nf4_cpu_offload"
            return pipe
        except Exception:
            pipe = Flux2Pipeline.from_pretrained(
                str(self.model_path),
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
            if hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
                self.loaded_mode = "bf16_sequential_offload"
            elif hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
                self.loaded_mode = "bf16_cpu_offload"
            else:
                pipe.to("cuda")
                self.loaded_mode = "bf16_cuda"
            return pipe

    def generate(
        self,
        req: dict[str, Any],
        *,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict[str, Any]:
        if self.pipe is None:
            raise RuntimeError(f"Flux2DevImageModel ({self.model_id}) is not loaded")

        prompt = str(req.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        params = resolve_flux2_dev_params(
            quality=req.get("quality") or "detailed",
            width=req.get("width"),
            height=req.get("height"),
            steps=req.get("steps"),
            num_images=int(req.get("num_images") or 1),
        )

        generator = None
        seed = req.get("seed")
        if isinstance(seed, int):
            try:
                import torch  # type: ignore[import-not-found]

                generator = torch.Generator(device="cpu").manual_seed(seed)
            except Exception:
                generator = None

        steps_total = params["steps"]

        def _on_step_end(pipe_obj: Any, step: int, _timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
            if cancel_event is not None and cancel_event.is_set():
                setattr(pipe_obj, "_interrupt", True)
                raise GenerationCancelledError("Image generation cancelled during denoising")
            completed = min(steps_total, int(step) + 1)
            pct = round(completed / max(1, steps_total) * 100.0, 2)
            if on_progress is not None:
                on_progress({
                    "phase": "denoising",
                    "step": completed,
                    "steps_total": steps_total,
                    "progress": pct,
                    "indeterminate": False,
                    "message": f"Denoising step {completed}/{steps_total}",
                })
            return callback_kwargs

        try:
            sig_params = inspect.signature(self.pipe.__call__).parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        except (TypeError, ValueError):
            sig_params = {}
            accepts_var_kw = False

        def _supports(name: str) -> bool:
            return name in sig_params or accepts_var_kw

        ref_image = None
        ref_b64 = req.get("reference_image_b64")
        if isinstance(ref_b64, str) and ref_b64.strip():
            from PIL import Image

            raw_b64 = ref_b64.split(",", 1)[1] if "," in ref_b64 and ref_b64.startswith("data:") else ref_b64
            ref_image = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
            ref_image = ref_image.resize((params["width"], params["height"]), Image.Resampling.LANCZOS)

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "width": params["width"],
            "height": params["height"],
            "num_inference_steps": steps_total,
        }
        if ref_image is not None and _supports("image"):
            call_kwargs["image"] = ref_image
        if _supports("num_images_per_prompt"):
            call_kwargs["num_images_per_prompt"] = 1
        if params.get("guidance_scale") is not None and _supports("guidance_scale"):
            call_kwargs["guidance_scale"] = params["guidance_scale"]
        if self.lora_loaded and _supports("joint_attention_kwargs"):
            req_scale = req.get("lora_scale")
            scale = max(0.0, min(2.0, float(req_scale))) if req_scale is not None else self.lora_scale
            call_kwargs["joint_attention_kwargs"] = {"scale": scale}
        if generator is not None and _supports("generator"):
            call_kwargs["generator"] = generator
        if _supports("callback_on_step_end"):
            call_kwargs["callback_on_step_end"] = _on_step_end
        elif on_progress is not None:
            on_progress({
                "phase": "denoising",
                "step": 0,
                "steps_total": steps_total,
                "progress": 0.0,
                "indeterminate": True,
                "message": f"Denoising with {self.model_id}",
            })

        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelledError("Image generation cancelled before start")

        result = self.pipe(**call_kwargs)
        images = getattr(result, "images", None) or []
        if not images:
            raise RuntimeError("FLUX.2-dev pipeline returned no images")

        buf = io.BytesIO()
        images[0].save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")
        return {
            "model": self.model_id,
            "architecture": self.architecture,
            "quality": params["quality"],
            "width": params["width"],
            "height": params["height"],
            "steps": steps_total,
            "seed": seed if isinstance(seed, int) else None,
            "lora_loaded": self.lora_loaded,
            "b64_png": b64_png,
        }

    def unload(self) -> None:
        self.pipe = None
        self.lora_loaded = False
        self.loaded_mode = "unloaded"
        gc.collect()
