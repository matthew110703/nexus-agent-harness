"""Capability-driven model registry for Nexus Video Studio.

Single source of truth for model metadata, supported modes, parameter bounds,
and validation rules for LTX-2.5 and HunyuanVideo-1.5.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.inventory import GIB, Hunyuan15Inspection, LTX25Inspection, VideoDriveInventory, scan_video_inventory
from pipeline.schemas import (
    ClipJobRequest,
    GenerationMode,
    KeyframeModelStatus,
    ModelCapabilities,
    ModelDescriptor,
    ModelVariant,
    ResolutionOption,
)

HUNYUAN_VARIANT_META: dict[str, dict[str, object]] = {
    "480p_t2v_distilled": {
        "label": "480p Text-to-Video (Distilled · Fast)",
        "modes": ["t2v"],
        "default_resolution": "848x480",
        "default_steps": 12,
        "is_distilled": True,
        "notes": "Fast distilled 480p T2V; pair with 720p latent SR for sharp output.",
    },
    "480p_t2v": {
        "label": "480p Text-to-Video (Full)",
        "modes": ["t2v"],
        "default_resolution": "848x480",
        "default_steps": 30,
        "is_distilled": False,
        "notes": "Full-step 480p T2V.",
    },
    "720p_t2v": {
        "label": "720p Text-to-Video (Native)",
        "modes": ["t2v"],
        "default_resolution": "1280x720",
        "default_steps": 30,
        "is_distilled": False,
        "notes": "Native 720p T2V; supports 1080p latent SR.",
    },
    "480p_i2v_step_distilled": {
        "label": "480p Image-to-Video (Step-Distilled · Fastest)",
        "modes": ["i2v"],
        "default_resolution": "848x480",
        "default_steps": 8,
        "is_distilled": True,
        "notes": "8-step distilled 480p I2V (recommended for fast iterations & storyboards).",
    },
    "480p_i2v_distilled": {
        "label": "480p Image-to-Video (Distilled)",
        "modes": ["i2v"],
        "default_resolution": "848x480",
        "default_steps": 12,
        "is_distilled": True,
        "notes": "12-step distilled 480p I2V.",
    },
    "480p_i2v": {
        "label": "480p Image-to-Video (Full)",
        "modes": ["i2v"],
        "default_resolution": "848x480",
        "default_steps": 30,
        "is_distilled": False,
        "notes": "Full-step 480p I2V.",
    },
    "720p_i2v_distilled": {
        "label": "720p Image-to-Video (Distilled)",
        "modes": ["i2v"],
        "default_resolution": "1280x720",
        "default_steps": 12,
        "is_distilled": True,
        "notes": "Distilled 720p I2V; pairs with 1080p latent SR.",
    },
    "720p_i2v": {
        "label": "720p Image-to-Video (Full)",
        "modes": ["i2v"],
        "default_resolution": "1280x720",
        "default_steps": 30,
        "is_distilled": False,
        "notes": "Full-step 720p I2V.",
    },
}


def _build_ltx25_descriptor(info: LTX25Inspection) -> ModelDescriptor:
    sr_targets = ["2x"] if info.has_spatial_upscaler else []
    capabilities = ModelCapabilities(
        modes=["t2v", "i2v", "flf2v"],
        supports_negative_prompt=True,
        supports_audio=True,
        supports_flf2v=True,
        supports_sr=info.has_spatial_upscaler,
        sr_targets=sr_targets,
        supports_memory_profile=True,
        variants=[
            ModelVariant(
                id="22b_distilled",
                label="LTX-2.5 22B Distilled (BF16 / Adaptive Offload)",
                modes=["t2v", "i2v", "flf2v"],
                default_resolution="768x512",
                default_steps=8,
                is_distilled=True,
                available=info.status == "ready",
                notes="22B distilled DiT with Gemma 4 12B text encoder and native synced audio.",
            )
        ],
        resolutions=[
            ResolutionOption(label="768 × 512 (3:2 Fast)", width=768, height=512),
            ResolutionOption(label="832 × 480 (16:9)", width=832, height=480),
            ResolutionOption(label="1024 × 576 (16:9 HD)", width=1024, height=576),
            ResolutionOption(label="512 × 768 (Portrait)", width=512, height=768),
            ResolutionOption(label="1280 × 704 (720p)", width=1280, height=704),
        ],
        fps_options=[24, 25, 30],
        default_fps=24,
        frame_presets=[49, 97, 121, 161, 241],
        default_frames=121,
        step_min=4,
        step_max=40,
        default_steps=8,
        guidance_min=1.0,
        guidance_max=8.0,
        default_guidance=3.0,
        example_prompts=[
            "Slow dolly-in on a rain-slicked Tokyo alleyway at dusk, warm lantern reflections shimmering in puddles, distant muffled train rumble and soft rainfall.",
            "Handheld documentary shot of a ceramicist shaping wet clay on a spinning wheel in a sunlit studio, subtle wheel hum and gentle breathing.",
            "Aerial tracking shot gliding over misty pine ridges at golden hour as low clouds drift through the valley, wind rustling through trees.",
        ],
    )
    return ModelDescriptor(
        id="ltx-2.5",
        name="LTX-2.5 (22B Distilled)",
        family="ltx25",
        description="Lightricks 22B distilled audio-video foundation model with native synchronized audio, FLF2V interpolation, and 2x latent spatial upscaling.",
        status=info.status,  # type: ignore[arg-type]
        source_path=str(info.root),
        size_gib=round(info.size_bytes / GIB, 2),
        min_vram_gib=22.0,
        missing_files=info.missing_files,
        notes=info.notes,
        capabilities=capabilities,
    )


def _build_hunyuan15_descriptor(info: Hunyuan15Inspection) -> ModelDescriptor:
    variants: list[ModelVariant] = []
    supported_modes: set[GenerationMode] = set()

    for var_id, meta in HUNYUAN_VARIANT_META.items():
        var_modes = list(meta["modes"])  # type: ignore[arg-type]
        if "i2v" in var_modes and not info.has_i2v_vision_encoder:
            continue
        is_present = var_id in info.available_variants
        if is_present:
            supported_modes.update(var_modes)  # type: ignore[arg-type]
        variants.append(
            ModelVariant(
                id=var_id,
                label=str(meta["label"]),
                modes=var_modes,  # type: ignore[arg-type]
                default_resolution=str(meta["default_resolution"]),
                default_steps=int(meta["default_steps"]),  # type: ignore[arg-type]
                is_distilled=bool(meta["is_distilled"]),
                available=is_present,
                notes=str(meta["notes"]),
            )
        )

    ordered_modes: list[GenerationMode] = [m for m in ("t2v", "i2v") if m in supported_modes]
    if not ordered_modes:
        ordered_modes = ["t2v"]

    sr_targets: list[str] = []
    if info.has_720p_sr:
        sr_targets.append("720p")
    if info.has_1080p_sr:
        sr_targets.append("1080p")

    capabilities = ModelCapabilities(
        modes=ordered_modes,
        supports_negative_prompt=True,
        supports_audio=False,
        supports_flf2v=False,
        supports_sr=bool(sr_targets),
        sr_targets=sr_targets,
        supports_memory_profile=True,
        variants=variants,
        resolutions=[
            ResolutionOption(label="848 × 480 (16:9 · 480p)", width=848, height=480),
            ResolutionOption(label="480 × 848 (9:16 · 480p)", width=480, height=848),
            ResolutionOption(label="1280 × 720 (16:9 · 720p)", width=1280, height=720),
            ResolutionOption(label="720 × 1280 (9:16 · 720p)", width=720, height=1280),
        ],
        fps_options=[24],
        default_fps=24,
        frame_presets=[61, 85, 121, 129],
        default_frames=121,
        step_min=4,
        step_max=50,
        default_steps=12,
        guidance_min=1.0,
        guidance_max=10.0,
        default_guidance=6.0,
        example_prompts=[
            "Cinematic medium tracking shot of a coffee shop storefront at twilight with a glowing neon sign reading \"MIDNIGHT ROAST\" reflecting on wet pavement, shallow depth of field, 35mm film grain.",
            "Slow push-in on an antique brass compass resting on a weathered nautical map beside a flickering oil lamp, warm volumetric dust motes.",
            "Smooth steadicam shot following a lone runner crossing a fog-covered suspension bridge at sunrise, cool teal shadows and warm amber horizon.",
        ],
    )
    return ModelDescriptor(
        id="hunyuan-1.5",
        name="HunyuanVideo-1.5 (8.3B)",
        family="hunyuan15",
        description="Tencent 8.3B 3D DiT with Qwen2.5-VL semantic conditioning, ByT5 quoted-text glyph rendering, SigLIP I2V, and cascaded latent super-resolution.",
        status=info.status,  # type: ignore[arg-type]
        source_path=str(info.root),
        size_gib=round(info.size_bytes / GIB, 2),
        min_vram_gib=16.0,
        missing_files=info.missing_files,
        notes=info.notes,
        capabilities=capabilities,
    )


class ModelRegistry:
    """In-memory view over verified Drive video models."""

    def __init__(self, models_root: Path, *, min_file_bytes: bool = True) -> None:
        self.models_root = models_root
        self._min_file_bytes = min_file_bytes
        self._inventory: Optional[VideoDriveInventory] = None
        self._models: dict[str, ModelDescriptor] = {}
        self.refresh()

    def refresh(self) -> list[ModelDescriptor]:
        inv = scan_video_inventory(self.models_root, min_file_bytes=self._min_file_bytes)
        self._inventory = inv
        ltx = _build_ltx25_descriptor(inv.ltx25)
        hy = _build_hunyuan15_descriptor(inv.hunyuan15)
        self._models = {ltx.id: ltx, hy.id: hy}
        return self.list_models()

    def list_models(self) -> list[ModelDescriptor]:
        return list(self._models.values())

    def get_model(self, model_id: str) -> Optional[ModelDescriptor]:
        return self._models.get(model_id)

    def keyframe_status(self) -> Optional[KeyframeModelStatus]:
        if self._inventory is None:
            return None
        fk = self._inventory.flux_keyframe
        return KeyframeModelStatus(
            id="flux2-klein-4b",
            available=fk.available,
            source_path=str(fk.root),
            size_gib=round(fk.size_bytes / GIB, 2),
            reason=fk.reason,
        )

    def validate_request(self, req: ClipJobRequest, *, allow_incomplete: bool = False) -> list[str]:
        """Validate a ClipJobRequest strictly against the selected model's real capabilities."""
        errors: list[str] = []
        model = self.get_model(req.model_id)
        if model is None:
            return [f"Unknown model_id '{req.model_id}'."]

        if not allow_incomplete and model.status != "ready":
            missing_preview = ", ".join(model.missing_files[:3])
            errors.append(
                f"Model '{model.name}' is {model.status} on Drive"
                + (f" (missing: {missing_preview})." if missing_preview else ".")
            )

        caps = model.capabilities
        if req.mode not in caps.modes:
            errors.append(f"Mode '{req.mode}' is not supported by {model.name} (supported: {', '.join(caps.modes)}).")

        if req.mode == "i2v" and not req.start_image_id:
            errors.append("Image-to-Video mode requires a start reference image.")

        if req.mode == "flf2v":
            if not caps.supports_flf2v:
                errors.append(f"{model.name} does not support First & Last Frame interpolation.")
            if not req.start_image_id or not req.end_image_id:
                errors.append("First & Last Frame mode requires both a start image and an end image.")

        if req.generate_audio and not caps.supports_audio:
            errors.append(f"{model.name} does not support synchronized audio generation.")

        if req.enable_sr:
            if not caps.supports_sr:
                errors.append(f"{model.name} does not have latent super-resolution weights available.")
            elif req.sr_target and req.sr_target not in caps.sr_targets:
                errors.append(f"SR target '{req.sr_target}' is unavailable (available: {', '.join(caps.sr_targets)}).")

        if req.variant_id:
            matching = [v for v in caps.variants if v.id == req.variant_id]
            if not matching:
                errors.append(f"Unknown variant '{req.variant_id}' for {model.name}.")
            else:
                v = matching[0]
                if not allow_incomplete and not v.available:
                    errors.append(f"Variant '{v.label}' weights are not present on Drive.")
                if req.mode not in v.modes:
                    errors.append(f"Variant '{v.label}' does not support mode '{req.mode}'.")

        if req.steps is not None and not (caps.step_min <= req.steps <= caps.step_max):
            errors.append(f"Steps must be between {caps.step_min} and {caps.step_max} for {model.name}.")

        if req.guidance_scale is not None and not (caps.guidance_min <= req.guidance_scale <= caps.guidance_max):
            errors.append(
                f"Guidance scale must be between {caps.guidance_min} and {caps.guidance_max} for {model.name}."
            )

        if req.fps is not None and caps.fps_options and req.fps not in caps.fps_options:
            errors.append(f"FPS {req.fps} is not supported by {model.name} (allowed: {caps.fps_options}).")

        return errors

    def resolve_variant_id(self, model_id: str, mode: GenerationMode, requested: Optional[str]) -> Optional[str]:
        """Select the explicit or best available default variant for model + mode."""
        model = self.get_model(model_id)
        if model is None:
            return requested
        if requested:
            return requested
        candidates = [v for v in model.capabilities.variants if mode in v.modes and v.available]
        if not candidates:
            candidates = [v for v in model.capabilities.variants if mode in v.modes]
        if not candidates:
            return None
        # Prefer distilled variants by default for interactive Colab speed
        distilled = [v for v in candidates if v.is_distilled]
        return (distilled[0] if distilled else candidates[0]).id
