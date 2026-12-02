"""Dedicated FLUX.1-dev Diffusers image-generation runtime with PEFT LoRA & L4/A100 VRAM auto-fit."""

from __future__ import annotations

import base64
import gc
import inspect
import io
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Optional

from models.base import GenerationCancelledError, ImageQualityProfile, QualityProfileSpec

FLUX1_DEV_QUALITY_PROFILES: dict[ImageQualityProfile, QualityProfileSpec] = {
    "normal": QualityProfileSpec(name="normal", width=768, height=768, steps=20, guidance_scale=3.5),
    "detailed": QualityProfileSpec(name="detailed", width=1024, height=1024, steps=28, guidance_scale=3.5),
    "maximum": QualityProfileSpec(name="maximum", width=1024, height=1024, steps=40, guidance_scale=3.5),
}

# Hardware-tier thresholds (live free VRAM):
# - A100-80GB (>= 38 GiB free): Native BF16 directly on CUDA (maximum speed).
# - A100-40GB (28–37 GiB free): Native BF16 + model CPU offload (~26 GiB peak, zero quant loss).
# - Colab L4 (22.5 GiB) / co-resident (< 28 GiB free): 4-bit NF4 bitsandbytes + CPU offload (~10–12 GiB peak).
DIRECT_CUDA_FREE_VRAM_BYTES = 38 * 1024 ** 3
BF16_OFFLOAD_FREE_VRAM_BYTES = 28 * 1024 ** 3
QUANTIZE_T5_BELOW_FREE_VRAM_BYTES = 20 * 1024 ** 3
MAX_LORA_WEIGHT_BYTES = 2 * 1024 ** 3


def resolve_flux1_dev_params(
    *,
    quality: ImageQualityProfile = "detailed",
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    num_images: int = 1,
) -> dict[str, Any]:
    if quality not in FLUX1_DEV_QUALITY_PROFILES:
        raise ValueError(f"Unsupported image quality profile {quality!r}; choose normal, detailed, or maximum")
    if num_images != 1:
        raise ValueError("Nexus enforces exactly 1 image per generation call (num_images must be 1)")
    spec = FLUX1_DEV_QUALITY_PROFILES[quality]
    w = int(width) if width is not None else spec.width
    h = int(height) if height is not None else spec.height
    s = int(steps) if steps is not None else spec.steps
    if w < 256 or w > 1536 or w % 16 != 0:
        raise ValueError("width must be a multiple of 16 between 256 and 1536 for FLUX.1-dev")
    if h < 256 or h > 1536 or h % 16 != 0:
        raise ValueError("height must be a multiple of 16 between 256 and 1536 for FLUX.1-dev")
    if s < 1 or s > 60:
        raise ValueError("steps must be between 1 and 60 for FLUX.1-dev")
    return {
        "quality": quality,
        "width": w,
        "height": h,
        "steps": s,
        "num_images": 1,
        "guidance_scale": spec.guidance_scale,
        "profile_spec": asdict(spec),
    }


def resolve_lora_weight_file(lora_path: Path) -> tuple[Path, str]:
    """Resolve a LoRA file or directory (e.g. `Shar514/Flux-Uncensored-V2/lora.safetensors`) to `(dir, filename)`."""
    if lora_path.is_file():
        return lora_path.parent, lora_path.name
    if not lora_path.is_dir():
        raise FileNotFoundError(f"LoRA path not found: {lora_path}")
    preferred = lora_path / "lora.safetensors"
    if preferred.is_file():
        return lora_path, preferred.name
    candidates = sorted(
        (
            p
            for p in lora_path.rglob("*.safetensors")
            if p.is_file() and p.stat().st_size <= MAX_LORA_WEIGHT_BYTES
        ),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No .safetensors LoRA weights found in {lora_path}")
    chosen = candidates[0]
    return chosen.parent, chosen.name


def discover_embedded_lora(model_path: Path) -> Optional[Path]:
    """Auto-discover a bundled LoRA (`loras/*.safetensors` or `lora.safetensors`) inside a model directory."""
    if not model_path.is_dir():
        return None
    direct = model_path / "lora.safetensors"
    if direct.is_file():
        return direct
    loras_dir = model_path / "loras"
    if loras_dir.is_dir():
        found = sorted(p for p in loras_dir.glob("*.safetensors") if p.is_file())
        if found:
            return found[0]
    return None


def _enable_vae_memory_savers(pipe: Any) -> None:
    vae = getattr(pipe, "vae", None)
    if vae is None:
        return
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()


class Flux1DevImageModel:
    """Dedicated Diffusers runtime for `black-forest-labs/FLUX.1-dev` with optional PEFT LoRA."""

    implementation = "flux1_dev"

    def __init__(
        self,
        *,
        model_id: str,
        model_path: Path,
        architecture: str = "FluxPipeline",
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
        from diffusers import FluxPipeline  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            raise RuntimeError("FLUX.1-dev image generation requires a CUDA GPU runtime")

        dtype = torch.bfloat16 if (precision == "bf16" or (precision is None and torch.cuda.is_bf16_supported())) else torch.float16
        try:
            free_vram, _ = torch.cuda.mem_get_info(0)
        except Exception:
            free_vram = 0

        pipe: Any = None
        if free_vram >= DIRECT_CUDA_FREE_VRAM_BYTES:
            pipe = FluxPipeline.from_pretrained(str(self.model_path), torch_dtype=dtype, local_files_only=True)
            pipe.to("cuda")
            self.loaded_mode = "bf16_cuda"
        elif free_vram >= BF16_OFFLOAD_FREE_VRAM_BYTES:
            pipe = FluxPipeline.from_pretrained(str(self.model_path), torch_dtype=dtype, local_files_only=True)
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            self.loaded_mode = "bf16_cpu_offload"
        else:
            # L4 (22.5 GiB) or co-resident A100-40GB: 4-bit NF4 quantization + CPU offload (~10-12 GiB peak VRAM).
            pipe = self._load_quantized_or_sequential(dtype=dtype, free_vram=free_vram)

        _enable_vae_memory_savers(pipe)

        if self.lora_path is not None and self.lora_path.exists():
            lora_dir, weight_name = resolve_lora_weight_file(self.lora_path)
            pipe.load_lora_weights(str(lora_dir), weight_name=weight_name)
            self.lora_loaded = True
        else:
            self.lora_loaded = False

        self.pipe = pipe

    def _load_quantized_or_sequential(self, *, dtype: Any, free_vram: int) -> Any:
        from diffusers import FluxPipeline  # type: ignore[import-not-found]

        try:
            from diffusers import BitsAndBytesConfig as DiffusersBnbConfig  # type: ignore[import-not-found]
            from diffusers import FluxTransformer2DModel  # type: ignore[import-not-found]

            bnb_cfg = DiffusersBnbConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            )
            transformer = FluxTransformer2DModel.from_pretrained(
                str(self.model_path),
                subfolder="transformer",
                quantization_config=bnb_cfg,
                torch_dtype=dtype,
                local_files_only=True,
            )
            extra_kwargs: dict[str, Any] = {"transformer": transformer}
            if free_vram < QUANTIZE_T5_BELOW_FREE_VRAM_BYTES:
                try:
                    from transformers import BitsAndBytesConfig as HfBnbConfig  # type: ignore[import-not-found]
                    from transformers import T5EncoderModel  # type: ignore[import-not-found]

                    t5_cfg = HfBnbConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=dtype,
                    )
                    extra_kwargs["text_encoder_2"] = T5EncoderModel.from_pretrained(
                        str(self.model_path),
                        subfolder="text_encoder_2",
                        quantization_config=t5_cfg,
                        torch_dtype=dtype,
                        local_files_only=True,
                    )
                except Exception:
                    pass
            pipe = FluxPipeline.from_pretrained(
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
            pipe = FluxPipeline.from_pretrained(str(self.model_path), torch_dtype=dtype, local_files_only=True)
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
            raise RuntimeError(f"Flux1DevImageModel ({self.model_id}) is not loaded")

        prompt = str(req.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt is required")
        params = resolve_flux1_dev_params(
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

                # CPU generator works identically under model_cpu_offload and direct CUDA in Diffusers FLUX.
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

        ref_image = None
        ref_b64 = req.get("reference_image_b64")
        active_pipe = self.pipe
        if isinstance(ref_b64, str) and ref_b64.strip():
            from PIL import Image

            raw_b64 = ref_b64.split(",", 1)[1] if "," in ref_b64 and ref_b64.startswith("data:") else ref_b64
            ref_image = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
            ref_image = ref_image.resize((params["width"], params["height"]), Image.Resampling.LANCZOS)
            try:
                from diffusers import FluxImg2ImgPipeline  # type: ignore[import-not-found]

                if not isinstance(self.pipe, FluxImg2ImgPipeline):
                    active_pipe = FluxImg2ImgPipeline.from_pipe(self.pipe)
            except Exception:
                active_pipe = self.pipe

        try:
            sig_params = inspect.signature(active_pipe.__call__).parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        except (TypeError, ValueError):
            sig_params = {}
            accepts_var_kw = False

        def _supports(name: str) -> bool:
            return name in sig_params or accepts_var_kw

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "width": params["width"],
            "height": params["height"],
            "num_inference_steps": steps_total,
        }
        if ref_image is not None and _supports("image"):
            call_kwargs["image"] = ref_image
            if _supports("strength"):
                strength = req.get("strength")
                call_kwargs["strength"] = max(0.1, min(1.0, float(strength))) if strength is not None else 0.75
        if _supports("num_images_per_prompt"):
            call_kwargs["num_images_per_prompt"] = 1
        if params.get("guidance_scale") is not None and _supports("guidance_scale"):
            call_kwargs["guidance_scale"] = params["guidance_scale"]
        if _supports("max_sequence_length"):
            call_kwargs["max_sequence_length"] = 512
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

        result = active_pipe(**call_kwargs)
        images = getattr(result, "images", None) or []
        if not images:
            raise RuntimeError("FLUX.1-dev pipeline returned no images")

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
