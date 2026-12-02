"""Pydantic schemas shared across the Nexus Video Studio backend and API."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

GenerationMode = Literal["t2v", "i2v", "flf2v"]
ModelFamily = Literal["ltx25", "hunyuan15"]
ModelAvailability = Literal["ready", "incomplete", "unavailable"]
JobStatus = Literal[
    "queued",
    "loading_model",
    "generating",
    "upscaling",
    "post_processing",
    "completed",
    "failed",
    "cancelled",
]
RuntimeState = Literal[
    "ready",
    "loading_model",
    "generating",
    "upscaling",
    "post_processing",
]
MemoryProfile = Literal["auto", "A", "B", "C", "D"]
ContinuityMode = Literal["independent", "last_frame_handoff", "keyframe_anchored"]
TransitionKind = Literal["cut", "xfade", "fade_black"]


class ResolutionOption(BaseModel):
    label: str
    width: int
    height: int


class ModelVariant(BaseModel):
    id: str
    label: str
    modes: list[GenerationMode]
    default_resolution: str
    default_steps: int
    is_distilled: bool = False
    available: bool = True
    notes: str = ""


class ModelCapabilities(BaseModel):
    modes: list[GenerationMode]
    supports_negative_prompt: bool
    supports_audio: bool
    supports_flf2v: bool
    supports_sr: bool
    sr_targets: list[str] = Field(default_factory=list)
    supports_memory_profile: bool = True
    variants: list[ModelVariant] = Field(default_factory=list)
    resolutions: list[ResolutionOption] = Field(default_factory=list)
    fps_options: list[int] = Field(default_factory=list)
    default_fps: int = 24
    frame_presets: list[int] = Field(default_factory=list)
    default_frames: int = 121
    step_min: int = 4
    step_max: int = 50
    default_steps: int = 20
    guidance_min: float = 1.0
    guidance_max: float = 12.0
    default_guidance: float = 3.0
    example_prompts: list[str] = Field(default_factory=list)


class ModelDescriptor(BaseModel):
    id: str
    name: str
    family: ModelFamily
    description: str
    status: ModelAvailability
    source_path: str
    size_gib: float = 0.0
    min_vram_gib: float = 20.0
    missing_files: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    capabilities: ModelCapabilities


class KeyframeModelStatus(BaseModel):
    id: str
    available: bool
    source_path: str
    size_gib: float = 0.0
    reason: str = ""


class ModelsResponse(BaseModel):
    models: list[ModelDescriptor]
    keyframe_model: Optional[KeyframeModelStatus] = None
    models_root: str


class RuntimeResponse(BaseModel):
    version: str
    state: RuntimeState
    active_model_id: Optional[str] = None
    active_job_id: Optional[str] = None
    cancellable: bool = True
    dry_run: bool = False
    gpu_name: Optional[str] = None
    vram_used_gib: Optional[float] = None
    vram_total_gib: Optional[float] = None
    ram_used_gib: float
    ram_total_gib: float
    ram_available_gib: float
    disk_free_gib: float
    hardware_tier: str
    drive_root: str
    outputs_dir: str


class UploadResponse(BaseModel):
    upload_id: str
    filename: str
    url: str
    width: int
    height: int
    size_bytes: int


class ClipJobRequest(BaseModel):
    model_id: str
    variant_id: Optional[str] = None
    mode: GenerationMode = "t2v"
    prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: Optional[str] = None
    start_image_id: Optional[str] = None
    end_image_id: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    num_frames: Optional[int] = None
    fps: Optional[int] = None
    steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = None
    generate_audio: bool = False
    enable_sr: bool = False
    sr_target: Optional[str] = None
    memory_profile: MemoryProfile = "auto"


class OutputRecord(BaseModel):
    id: str
    job_id: str
    created_at: str
    model_id: str
    model_name: str
    variant_id: Optional[str] = None
    mode: GenerationMode
    prompt: str
    negative_prompt: Optional[str] = None
    width: int
    height: int
    fps: int
    num_frames: int
    duration_s: float
    steps: int
    guidance_scale: float
    seed: int
    has_audio: bool = False
    sr_applied: Optional[str] = None
    video_rel_path: str
    video_url: str
    thumbnail_rel_path: Optional[str] = None
    thumbnail_url: Optional[str] = None
    drive_path: str
    file_size_bytes: int = 0
    settings: dict[str, Any] = Field(default_factory=dict)


class JobRecord(BaseModel):
    id: str
    kind: Literal["clip", "shot", "storyboard_render", "storyboard_stitch"] = "clip"
    status: JobStatus
    phase: str = ""
    message: str = ""
    current_step: Optional[int] = None
    total_steps: Optional[int] = None
    cancellable: bool = True
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    request: dict[str, Any] = Field(default_factory=dict)
    output_id: Optional[str] = None
    output: Optional[OutputRecord] = None
    project_id: Optional[str] = None
    shot_id: Optional[str] = None
    error: Optional[str] = None


class ShotSpec(BaseModel):
    id: str
    title: str = "Shot"
    prompt: str = ""
    negative_prompt: Optional[str] = None
    model_id: str = "ltx-2.5"
    variant_id: Optional[str] = None
    mode: GenerationMode = "t2v"
    continuity: ContinuityMode = "independent"
    transition: TransitionKind = "cut"
    transition_duration_s: float = 0.5
    width: Optional[int] = None
    height: Optional[int] = None
    num_frames: Optional[int] = None
    fps: Optional[int] = None
    steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = None
    generate_audio: bool = False
    enable_sr: bool = False
    sr_target: Optional[str] = None
    start_image_id: Optional[str] = None
    end_image_id: Optional[str] = None
    status: Literal["pending", "generating", "completed", "failed"] = "pending"
    output_id: Optional[str] = None
    output_video_url: Optional[str] = None
    output_thumbnail_url: Optional[str] = None
    last_frame_upload_id: Optional[str] = None
    last_error: Optional[str] = None
    effective_hash: Optional[str] = None


class StoryboardProject(BaseModel):
    id: str
    title: str
    description: str = ""
    created_at: str
    updated_at: str
    shots: list[ShotSpec] = Field(default_factory=list)
    master_video_url: Optional[str] = None
    master_drive_path: Optional[str] = None
    master_duration_s: Optional[float] = None
    last_error: Optional[str] = None


class CreateProjectRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    description: str = ""
    shots: list[ShotSpec] = Field(default_factory=list)


class UpdateProjectRequest(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    shots: Optional[list[ShotSpec]] = None
