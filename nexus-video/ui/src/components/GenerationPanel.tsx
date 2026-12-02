import { useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronRight, Shuffle, Sparkles, Square } from "lucide-react";
import type {
  ClipJobRequest,
  ConnectionState,
  GenerationMode,
  JobRecord,
  MemoryProfile,
  ModelDescriptor,
  UploadResponse,
} from "../api/types";
import { MediaUpload } from "./MediaUpload";

export interface GenerationFormState {
  modelId: string;
  variantId: string;
  mode: GenerationMode;
  prompt: string;
  negativePrompt: string;
  startImage: UploadResponse | null;
  endImage: UploadResponse | null;
  width: number;
  height: number;
  numFrames: number;
  fps: number;
  steps: number;
  guidanceScale: number;
  seed: string;
  generateAudio: boolean;
  enableSr: boolean;
  srTarget: string;
  memoryProfile: MemoryProfile;
}

interface GenerationPanelProps {
  models: ModelDescriptor[];
  connection: ConnectionState;
  dryRun: boolean;
  activeJob: JobRecord | null;
  form: GenerationFormState;
  onChangeForm: (patch: Partial<GenerationFormState>) => void;
  onSubmit: (req: ClipJobRequest) => Promise<void>;
  onCancel: (jobId: string) => Promise<void>;
  submitError: string | null;
}

const MODE_LABELS: Record<GenerationMode, string> = {
  t2v: "Text to Video",
  i2v: "Image to Video",
  flf2v: "First & Last Frame",
};

export function GenerationPanel({
  models,
  connection,
  dryRun,
  activeJob,
  form,
  onChangeForm,
  onSubmit,
  onCancel,
  submitError,
}: GenerationPanelProps) {
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  const selectedModel = useMemo(
    () => models.find((m) => m.id === form.modelId) ?? models[0] ?? null,
    [models, form.modelId]
  );

  // Sync defaults when selected model changes
  useEffect(() => {
    if (!selectedModel) return;
    const caps = selectedModel.capabilities;
    const validMode = caps.modes.includes(form.mode) ? form.mode : caps.modes[0];
    const modeVariants = caps.variants.filter((v) => v.modes.includes(validMode));
    const currentVariantOk = modeVariants.some((v) => v.id === form.variantId);
    const defaultVar =
      modeVariants.find((v) => v.available && v.is_distilled) ??
      modeVariants.find((v) => v.available) ??
      modeVariants[0];

    const patch: Partial<GenerationFormState> = {};
    if (form.modelId !== selectedModel.id) {
      patch.modelId = selectedModel.id;
      patch.mode = validMode;
      if (caps.resolutions[0]) {
        patch.width = caps.resolutions[0].width;
        patch.height = caps.resolutions[0].height;
      }
      patch.numFrames = caps.default_frames;
      patch.fps = caps.default_fps;
      patch.steps = defaultVar ? defaultVar.default_steps : caps.default_steps;
      patch.guidanceScale = caps.default_guidance;
      patch.generateAudio = caps.supports_audio;
      patch.enableSr = false;
      patch.srTarget = caps.sr_targets[0] ?? "";
    }
    if (!currentVariantOk && defaultVar) {
      patch.variantId = defaultVar.id;
      patch.steps = defaultVar.default_steps;
    }
    if (Object.keys(patch).length > 0) {
      onChangeForm(patch);
    }
  }, [selectedModel, form.modelId, form.mode, form.variantId, onChangeForm]);

  const isRunning =
    activeJob != null &&
    (activeJob.status === "queued" ||
      activeJob.status === "loading_model" ||
      activeJob.status === "generating" ||
      activeJob.status === "upscaling" ||
      activeJob.status === "post_processing");

  const validationErrors = useMemo(() => {
    const errs: string[] = [];
    if (connection !== "connected") {
      errs.push("Backend is not connected.");
    }
    if (!selectedModel) {
      errs.push("No video models available from registry.");
      return errs;
    }
    if (!dryRun && selectedModel.status !== "ready") {
      errs.push(`${selectedModel.name} is ${selectedModel.status} on Drive.`);
    }
    if (!form.prompt.trim()) {
      errs.push("Enter a prompt describing the video scene.");
    }
    if (form.mode === "i2v" && !form.startImage) {
      errs.push("Upload a Start Frame image for Image-to-Video mode.");
    }
    if (form.mode === "flf2v" && (!form.startImage || !form.endImage)) {
      errs.push("Upload both Start Frame and End Frame images for FLF2V mode.");
    }
    return errs;
  }, [connection, selectedModel, dryRun, form.prompt, form.mode, form.startImage, form.endImage]);

  const caps = selectedModel?.capabilities;
  const availableModeVariants = useMemo(
    () => (caps ? caps.variants.filter((v) => v.modes.includes(form.mode)) : []),
    [caps, form.mode]
  );

  const handleGenerate = async () => {
    if (!selectedModel || validationErrors.length > 0 || isRunning) return;
    setSubmitting(true);
    try {
      const parsedSeed = form.seed.trim() ? Number.parseInt(form.seed.trim(), 10) : null;
      const payload: ClipJobRequest = {
        model_id: selectedModel.id,
        variant_id: form.variantId || null,
        mode: form.mode,
        prompt: form.prompt.trim(),
        negative_prompt: caps?.supports_negative_prompt && form.negativePrompt.trim() ? form.negativePrompt.trim() : null,
        start_image_id: form.mode !== "t2v" && form.startImage ? form.startImage.upload_id : null,
        end_image_id: form.mode === "flf2v" && form.endImage ? form.endImage.upload_id : null,
        width: form.width,
        height: form.height,
        num_frames: form.numFrames,
        fps: form.fps,
        steps: form.steps,
        guidance_scale: form.guidanceScale,
        seed: Number.isFinite(parsedSeed) ? parsedSeed : null,
        generate_audio: Boolean(caps?.supports_audio && form.generateAudio),
        enable_sr: Boolean(caps?.supports_sr && form.enableSr),
        sr_target: caps?.supports_sr && form.enableSr ? form.srTarget || caps.sr_targets[0] : null,
        memory_profile: form.memoryProfile,
      };
      await onSubmit(payload);
    } finally {
      setSubmitting(false);
    }
  };

  const durationSec = form.fps > 0 ? (form.numFrames / form.fps).toFixed(1) : "0.0";

  return (
    <aside className="gen-panel" aria-label="Generation controls">
      <div className="gen-panel-scroll">
        {/* Model selector */}
        <div className="field">
          <label className="field-label" htmlFor="model-select">
            <span>Model</span>
            {selectedModel && (
              <span className="mono" style={{ color: "var(--text-muted)" }}>
                {selectedModel.status === "ready" ? `${selectedModel.size_gib.toFixed(1)} GiB` : selectedModel.status}
              </span>
            )}
          </label>
          <select
            id="model-select"
            className="select"
            value={selectedModel?.id ?? ""}
            onChange={(e) => onChangeForm({ modelId: e.target.value })}
          >
            {models.length === 0 && <option value="">No models detected</option>}
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name} {m.status !== "ready" ? `(${m.status})` : ""}
              </option>
            ))}
          </select>
        </div>

        {/* Mode selector (strictly model-supported modes) */}
        {caps && caps.modes.length > 0 && (
          <div className="field">
            <span className="field-label">Mode</span>
            <div className="segmented" style={{ width: "100%" }}>
              {caps.modes.map((m) => (
                <button
                  key={m}
                  type="button"
                  style={{ flex: 1, justifyContent: "center" }}
                  className={form.mode === m ? "active" : ""}
                  onClick={() => onChangeForm({ mode: m })}
                >
                  {MODE_LABELS[m]}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Variant selector (only when model exposes multiple variants for current mode) */}
        {availableModeVariants.length > 1 && (
          <div className="field">
            <label className="field-label" htmlFor="variant-select">
              <span>Checkpoint Variant</span>
            </label>
            <select
              id="variant-select"
              className="select"
              value={form.variantId}
              onChange={(e) => {
                const chosen = availableModeVariants.find((v) => v.id === e.target.value);
                const patch: Partial<GenerationFormState> = { variantId: e.target.value };
                if (chosen) {
                  patch.steps = chosen.default_steps;
                  const parts = chosen.default_resolution.split("x");
                  if (parts.length === 2) {
                    patch.width = Number(parts[0]);
                    patch.height = Number(parts[1]);
                  }
                }
                onChangeForm(patch);
              }}
            >
              {availableModeVariants.map((v) => (
                <option key={v.id} value={v.id} disabled={!dryRun && !v.available}>
                  {v.label} {!v.available ? "(missing)" : ""}
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Prompt */}
        <div className="field">
          <label className="field-label" htmlFor="prompt-input">
            <span>Prompt</span>
            <span className="mono" style={{ color: "var(--text-muted)" }}>
              {form.prompt.length} chars
            </span>
          </label>
          <textarea
            id="prompt-input"
            className="textarea"
            rows={4}
            value={form.prompt}
            onChange={(e) => onChangeForm({ prompt: e.target.value })}
            placeholder={
              selectedModel?.family === "ltx25"
                ? "Describe subject, camera movement, lighting, and soundscape (e.g. ambient rain, footsteps, dialogue)..."
                : "Describe subject, camera motion, lighting, and any quoted in-video text like \"NEON CAFE\"..."
            }
          />
          {caps && caps.example_prompts.length > 0 && (
            <div className="example-list">
              {caps.example_prompts.map((ex, i) => (
                <button
                  key={i}
                  type="button"
                  className="chip"
                  title={ex}
                  onClick={() => onChangeForm({ prompt: ex })}
                >
                  Example {i + 1}: {ex.slice(0, 38)}...
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Conditional Negative Prompt */}
        {caps?.supports_negative_prompt && (
          <div className="field">
            <label className="field-label" htmlFor="neg-prompt">
              <span>Negative Prompt (Optional)</span>
            </label>
            <input
              id="neg-prompt"
              type="text"
              className="input"
              value={form.negativePrompt}
              onChange={(e) => onChangeForm({ negativePrompt: e.target.value })}
              placeholder="blurry, distorted anatomy, flickering, low quality"
            />
          </div>
        )}

        {/* Conditional Frame Uploads */}
        {form.mode !== "t2v" && (
          <MediaUpload
            label="Start Frame"
            required
            value={form.startImage}
            onChange={(upl) => onChangeForm({ startImage: upl })}
            disabled={isRunning}
          />
        )}
        {form.mode === "flf2v" && caps?.supports_flf2v && (
          <MediaUpload
            label="End Frame"
            required
            value={form.endImage}
            onChange={(upl) => onChangeForm({ endImage: upl })}
            disabled={isRunning}
          />
        )}

        {/* Resolution & Duration */}
        {caps && (
          <div className="field-row">
            <div className="field">
              <label className="field-label" htmlFor="res-select">
                <span>Resolution</span>
              </label>
              <select
                id="res-select"
                className="select"
                value={`${form.width}x${form.height}`}
                onChange={(e) => {
                  const [w, h] = e.target.value.split("x").map(Number);
                  if (w && h) onChangeForm({ width: w, height: h });
                }}
              >
                {caps.resolutions.map((r) => (
                  <option key={r.label} value={`${r.width}x${r.height}`}>
                    {r.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label className="field-label" htmlFor="frames-select">
                <span>Length</span>
                <span className="mono">{durationSec}s</span>
              </label>
              <select
                id="frames-select"
                className="select"
                value={form.numFrames}
                onChange={(e) => onChangeForm({ numFrames: Number(e.target.value) })}
              >
                {caps.frame_presets.map((f) => (
                  <option key={f} value={f}>
                    {f} frames ({(f / Math.max(form.fps, 1)).toFixed(1)}s)
                  </option>
                ))}
              </select>
            </div>
          </div>
        )}

        {/* Model-specific toggles */}
        {caps?.supports_audio && (
          <label className="toggle-row">
            <span className="toggle-label">
              <span className="toggle-title">Synchronized Audio</span>
              <span className="toggle-desc">Generate native audio track alongside video (LTX-2.5)</span>
            </span>
            <input
              type="checkbox"
              checked={form.generateAudio}
              onChange={(e) => onChangeForm({ generateAudio: e.target.checked })}
            />
          </label>
        )}

        {caps?.supports_sr && caps.sr_targets.length > 0 && (
          <div className="toggle-row">
            <span className="toggle-label">
              <span className="toggle-title">Latent Super-Resolution</span>
              <span className="toggle-desc">
                {selectedModel?.family === "ltx25"
                  ? "2x latent spatial upscaler pass"
                  : "Cascaded latent SR pass after base generation"}
              </span>
            </span>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              {form.enableSr && caps.sr_targets.length > 1 && (
                <select
                  className="select"
                  style={{ width: "auto", padding: "3px 6px", fontSize: 11.5 }}
                  value={form.srTarget || caps.sr_targets[0]}
                  onChange={(e) => onChangeForm({ srTarget: e.target.value })}
                >
                  {caps.sr_targets.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
              )}
              <input
                type="checkbox"
                checked={form.enableSr}
                onChange={(e) =>
                  onChangeForm({
                    enableSr: e.target.checked,
                    srTarget: form.srTarget || caps.sr_targets[0] || "",
                  })
                }
              />
            </div>
          </div>
        )}

        {/* Collapsed Advanced Settings */}
        {caps && (
          <div>
            <button
              type="button"
              className="accordion-trigger"
              onClick={() => setAdvancedOpen((o) => !o)}
              aria-expanded={advancedOpen}
            >
              <span>Advanced</span>
              {advancedOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
            </button>
            {advancedOpen && (
              <div className="accordion-body">
                <div className="field-row">
                  <div className="field">
                    <label className="field-label" htmlFor="steps-input">
                      <span>Steps</span>
                      <span className="mono">{form.steps}</span>
                    </label>
                    <input
                      id="steps-input"
                      type="number"
                      className="input"
                      min={caps.step_min}
                      max={caps.step_max}
                      value={form.steps}
                      onChange={(e) => onChangeForm({ steps: Number(e.target.value) })}
                    />
                  </div>
                  <div className="field">
                    <label className="field-label" htmlFor="cfg-input">
                      <span>Guidance</span>
                      <span className="mono">{form.guidanceScale}</span>
                    </label>
                    <input
                      id="cfg-input"
                      type="number"
                      className="input"
                      step={0.5}
                      min={caps.guidance_min}
                      max={caps.guidance_max}
                      value={form.guidanceScale}
                      onChange={(e) => onChangeForm({ guidanceScale: Number(e.target.value) })}
                    />
                  </div>
                </div>

                <div className="field-row">
                  <div className="field">
                    <label className="field-label" htmlFor="seed-input">
                      <span>Seed</span>
                    </label>
                    <div style={{ display: "flex", gap: 4 }}>
                      <input
                        id="seed-input"
                        type="text"
                        className="input mono"
                        placeholder="Random"
                        value={form.seed}
                        onChange={(e) => onChangeForm({ seed: e.target.value.replace(/[^0-9]/g, "") })}
                      />
                      <button
                        type="button"
                        className="btn btn-sm"
                        title="Randomize seed"
                        onClick={() =>
                          onChangeForm({ seed: String(Math.floor(Math.random() * 2_000_000_000) + 1) })
                        }
                      >
                        <Shuffle size={12} />
                      </button>
                    </div>
                  </div>

                  <div className="field">
                    <label className="field-label" htmlFor="fps-select">
                      <span>Frame Rate</span>
                    </label>
                    <select
                      id="fps-select"
                      className="select"
                      value={form.fps}
                      onChange={(e) => onChangeForm({ fps: Number(e.target.value) })}
                    >
                      {caps.fps_options.map((fpsVal) => (
                        <option key={fpsVal} value={fpsVal}>
                          {fpsVal} fps
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {caps.supports_memory_profile && (
                  <div className="field">
                    <label className="field-label" htmlFor="mem-select">
                      <span>Memory Profile</span>
                    </label>
                    <select
                      id="mem-select"
                      className="select"
                      value={form.memoryProfile}
                      onChange={(e) => onChangeForm({ memoryProfile: e.target.value as MemoryProfile })}
                    >
                      <option value="auto">Auto (recommended for current GPU)</option>
                      <option value="A">A — GPU-first (A100 80GB)</option>
                      <option value="B">B — Component offload (A100 40GB)</option>
                      <option value="C">C — Group offload overlap (High RAM)</option>
                      <option value="D">D — Strict sequential offload (L4 24GB)</option>
                    </select>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Footer: Validation + Primary CTA */}
      <div className="gen-panel-footer">
        {submitError && <div className="error-box">{submitError}</div>}

        {!isRunning && validationErrors.length > 0 && form.prompt.length > 0 && (
          <div className="validation-box">{validationErrors[0]}</div>
        )}

        {isRunning && activeJob && activeJob.cancellable ? (
          <button
            type="button"
            className="btn btn-danger"
            style={{ width: "100%", padding: "9px 14px" }}
            onClick={() => void onCancel(activeJob.id)}
          >
            <Square size={13} />
            Cancel generation
          </button>
        ) : (
          <button
            type="button"
            className="btn btn-primary"
            style={{ width: "100%" }}
            disabled={validationErrors.length > 0 || submitting || isRunning}
            onClick={() => void handleGenerate()}
          >
            <Sparkles size={14} />
            {submitting ? "Submitting..." : "Generate video"}
          </button>
        )}
      </div>
    </aside>
  );
}
