/** Exact TypeScript mirror of Nexus Video Studio FastAPI Pydantic schemas. */

export type GenerationMode = "t2v" | "i2v" | "flf2v";
export type ModelFamily = "ltx25" | "hunyuan15";
export type ModelAvailability = "ready" | "incomplete" | "unavailable";
export type JobStatus =
  | "queued"
  | "loading_model"
  | "generating"
  | "upscaling"
  | "post_processing"
  | "completed"
  | "failed"
  | "cancelled";
export type RuntimeState =
  | "ready"
  | "loading_model"
  | "generating"
  | "upscaling"
  | "post_processing";
export type ConnectionState = "disconnected" | "connecting" | "connected";
export type MemoryProfile = "auto" | "A" | "B" | "C" | "D";
export type ContinuityMode = "independent" | "last_frame_handoff" | "keyframe_anchored";
export type TransitionKind = "cut" | "xfade" | "fade_black";

export interface ResolutionOption {
  label: string;
  width: number;
  height: number;
}

export interface ModelVariant {
  id: string;
  label: string;
  modes: GenerationMode[];
  default_resolution: string;
  default_steps: number;
  is_distilled: boolean;
  available: boolean;
  notes: string;
}

export interface ModelCapabilities {
  modes: GenerationMode[];
  supports_negative_prompt: boolean;
  supports_audio: boolean;
  supports_flf2v: boolean;
  supports_sr: boolean;
  sr_targets: string[];
  supports_memory_profile: boolean;
  variants: ModelVariant[];
  resolutions: ResolutionOption[];
  fps_options: number[];
  default_fps: number;
  frame_presets: number[];
  default_frames: number;
  step_min: number;
  step_max: number;
  default_steps: number;
  guidance_min: number;
  guidance_max: number;
  default_guidance: number;
  example_prompts: string[];
}

export interface ModelDescriptor {
  id: string;
  name: string;
  family: ModelFamily;
  description: string;
  status: ModelAvailability;
  source_path: string;
  size_gib: number;
  min_vram_gib: number;
  missing_files: string[];
  notes: string[];
  capabilities: ModelCapabilities;
}

export interface KeyframeModelStatus {
  id: string;
  available: boolean;
  source_path: string;
  size_gib: number;
  reason: string;
}

export interface ModelsResponse {
  models: ModelDescriptor[];
  keyframe_model: KeyframeModelStatus | null;
  models_root: string;
}

export interface RuntimeResponse {
  version: string;
  state: RuntimeState;
  active_model_id: string | null;
  active_job_id: string | null;
  cancellable: boolean;
  dry_run: boolean;
  gpu_name: string | null;
  vram_used_gib: number | null;
  vram_total_gib: number | null;
  ram_used_gib: number;
  ram_total_gib: number;
  ram_available_gib: number;
  disk_free_gib: number;
  hardware_tier: string;
  drive_root: string;
  outputs_dir: string;
}

export interface UploadResponse {
  upload_id: string;
  filename: string;
  url: string;
  width: number;
  height: number;
  size_bytes: number;
}

export interface ClipJobRequest {
  model_id: string;
  variant_id?: string | null;
  mode: GenerationMode;
  prompt: string;
  negative_prompt?: string | null;
  start_image_id?: string | null;
  end_image_id?: string | null;
  width?: number | null;
  height?: number | null;
  num_frames?: number | null;
  fps?: number | null;
  steps?: number | null;
  guidance_scale?: number | null;
  seed?: number | null;
  generate_audio?: boolean;
  enable_sr?: boolean;
  sr_target?: string | null;
  memory_profile?: MemoryProfile;
}

export interface OutputRecord {
  id: string;
  job_id: string;
  created_at: string;
  model_id: string;
  model_name: string;
  variant_id: string | null;
  mode: GenerationMode;
  prompt: string;
  negative_prompt: string | null;
  width: number;
  height: number;
  fps: number;
  num_frames: number;
  duration_s: number;
  steps: number;
  guidance_scale: number;
  seed: number;
  has_audio: boolean;
  sr_applied: string | null;
  video_rel_path: string;
  video_url: string;
  thumbnail_rel_path: string | null;
  thumbnail_url: string | null;
  drive_path: string;
  file_size_bytes: number;
  settings: Record<string, unknown>;
}

export interface JobRecord {
  id: string;
  kind: "clip" | "shot" | "storyboard_render" | "storyboard_stitch";
  status: JobStatus;
  phase: string;
  message: string;
  current_step: number | null;
  total_steps: number | null;
  cancellable: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  request: Record<string, unknown>;
  output_id: string | null;
  output: OutputRecord | null;
  project_id: string | null;
  shot_id: string | null;
  error: string | null;
}

export interface ShotSpec {
  id: string;
  title: string;
  prompt: string;
  negative_prompt?: string | null;
  model_id: string;
  variant_id?: string | null;
  mode: GenerationMode;
  continuity: ContinuityMode;
  transition: TransitionKind;
  transition_duration_s: number;
  width?: number | null;
  height?: number | null;
  num_frames?: number | null;
  fps?: number | null;
  steps?: number | null;
  guidance_scale?: number | null;
  seed?: number | null;
  generate_audio: boolean;
  enable_sr: boolean;
  sr_target?: string | null;
  start_image_id?: string | null;
  end_image_id?: string | null;
  status: "pending" | "generating" | "completed" | "failed";
  output_id?: string | null;
  output_video_url?: string | null;
  output_thumbnail_url?: string | null;
  last_frame_upload_id?: string | null;
  last_error?: string | null;
  effective_hash?: string | null;
}

export interface StoryboardProject {
  id: string;
  title: string;
  description: string;
  created_at: string;
  updated_at: string;
  shots: ShotSpec[];
  master_video_url: string | null;
  master_drive_path: string | null;
  master_duration_s: number | null;
  last_error: string | null;
}
