import { useCallback, useState } from "react";
import { studioApi } from "./api/client";
import type { ClipJobRequest, MemoryProfile, OutputRecord } from "./api/types";
import { GenerationPanel, type GenerationFormState } from "./components/GenerationPanel";
import { OutputHistory } from "./components/OutputHistory";
import { PreviewStage } from "./components/PreviewStage";
import { SettingsDrawer } from "./components/SettingsDrawer";
import { StoryboardView } from "./components/StoryboardView";
import { TopBar } from "./components/TopBar";
import { useStudioStore } from "./state/useStudioStore";

const INITIAL_FORM: GenerationFormState = {
  modelId: "ltx-2.5",
  variantId: "22b_distilled",
  mode: "t2v",
  prompt: "",
  negativePrompt: "",
  startImage: null,
  endImage: null,
  width: 768,
  height: 512,
  numFrames: 121,
  fps: 24,
  steps: 8,
  guidanceScale: 3.0,
  seed: "",
  generateAudio: true,
  enableSr: false,
  srTarget: "",
  memoryProfile: "auto",
};

export function App() {
  const store = useStudioStore();
  const [workspace, setWorkspace] = useState<"clip" | "storyboard">("clip");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [form, setForm] = useState<GenerationFormState>(INITIAL_FORM);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const patchForm = useCallback((patch: Partial<GenerationFormState>) => {
    setForm((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleSubmit = useCallback(
    async (req: ClipJobRequest) => {
      setSubmitError(null);
      try {
        const job = await studioApi.createJob(req);
        store.setActiveJob(job);
      } catch (err) {
        setSubmitError(err instanceof Error ? err.message : "Failed to submit generation.");
      }
    },
    [store]
  );

  const handleCancel = useCallback(
    async (jobId: string) => {
      try {
        const updated = await studioApi.cancelJob(jobId);
        store.setActiveJob(updated);
      } catch (err) {
        setSubmitError(err instanceof Error ? err.message : "Failed to cancel job.");
      }
    },
    [store]
  );

  const handleReuseSettings = useCallback((rec: OutputRecord) => {
    const s = rec.settings || {};
    setForm((prev) => ({
      ...prev,
      modelId: rec.model_id,
      variantId: rec.variant_id ?? prev.variantId,
      mode: rec.mode,
      prompt: rec.prompt,
      negativePrompt: rec.negative_prompt ?? "",
      width: Number(s.width ?? rec.width),
      height: Number(s.height ?? rec.height),
      numFrames: Number(s.num_frames ?? rec.num_frames),
      fps: Number(s.fps ?? rec.fps),
      steps: Number(s.steps ?? rec.steps),
      guidanceScale: Number(s.guidance_scale ?? rec.guidance_scale),
      seed: String(rec.seed),
      generateAudio: Boolean(s.generate_audio ?? rec.has_audio),
      enableSr: Boolean(s.enable_sr ?? Boolean(rec.sr_applied)),
      srTarget: String(s.sr_target ?? rec.sr_applied ?? ""),
      memoryProfile: (s.memory_profile as MemoryProfile) || "auto",
    }));
    setWorkspace("clip");
  }, []);

  const handleUseLastFrame = useCallback(async (rec: OutputRecord) => {
    const upl = await studioApi.extractLastFrame(rec.id);
    setForm((prev) => ({
      ...prev,
      mode: "i2v",
      startImage: upl,
    }));
    setWorkspace("clip");
  }, []);

  const handleSendToStoryboard = useCallback(
    async (rec: OutputRecord) => {
      let target = store.projects[0];
      if (!target) {
        target = await studioApi.createProject("Untitled Storyboard", "", []);
        store.upsertProject(target);
      }
      const nextShot = {
        id: `shot_${String(target.shots.length + 1).padStart(2, "0")}_${Date.now().toString(36)}`,
        title: `Shot ${target.shots.length + 1}`,
        prompt: rec.prompt,
        negative_prompt: rec.negative_prompt,
        model_id: rec.model_id,
        variant_id: rec.variant_id,
        mode: rec.mode,
        continuity: (target.shots.length > 0 ? "last_frame_handoff" : "independent") as
          | "independent"
          | "last_frame_handoff",
        transition: "cut" as const,
        transition_duration_s: 0.5,
        width: rec.width,
        height: rec.height,
        num_frames: rec.num_frames,
        fps: rec.fps,
        steps: rec.steps,
        guidance_scale: rec.guidance_scale,
        seed: rec.seed,
        generate_audio: rec.has_audio,
        enable_sr: Boolean(rec.sr_applied),
        sr_target: rec.sr_applied,
        status: "completed" as const,
        output_id: rec.id,
        output_video_url: rec.video_url,
        output_thumbnail_url: rec.thumbnail_url,
      };
      const updated = await studioApi.updateProject(target.id, {
        shots: [...target.shots, nextShot],
      });
      store.upsertProject(updated);
      setWorkspace("storyboard");
    },
    [store]
  );

  return (
    <div className="studio-shell">
      <TopBar
        workspace={workspace}
        onChangeWorkspace={setWorkspace}
        connection={store.connection}
        runtime={store.runtime}
        activeJob={store.activeJob}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      {workspace === "clip" ? (
        <main className="workspace-main">
          <GenerationPanel
            models={store.models}
            connection={store.connection}
            dryRun={Boolean(store.runtime?.dry_run)}
            activeJob={store.activeJob}
            form={form}
            onChangeForm={patchForm}
            onSubmit={handleSubmit}
            onCancel={handleCancel}
            submitError={submitError || store.connectionError}
          />

          <div className="stage-column">
            <PreviewStage
              activeJob={store.activeJob}
              selectedOutput={store.selectedOutput}
              onCancelJob={handleCancel}
              onReuseSettings={handleReuseSettings}
              onUseLastFrame={handleUseLastFrame}
              onSendToStoryboard={handleSendToStoryboard}
            />
            <OutputHistory
              outputs={store.outputs}
              selectedId={store.selectedOutput?.id ?? null}
              onSelect={store.setSelectedOutput}
              onReuse={handleReuseSettings}
              onDelete={store.deleteOutput}
            />
          </div>
        </main>
      ) : (
        <StoryboardView
          projects={store.projects}
          models={store.models}
          activeJob={store.activeJob}
          onUpsertProject={store.upsertProject}
          onRemoveProject={store.removeProject}
        />
      )}

      <SettingsDrawer
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        runtime={store.runtime}
        models={store.models}
        keyframeModel={store.keyframeModel}
        modelsRoot={store.modelsRoot}
        onRefreshInventory={() => store.refreshAll(true)}
      />
    </div>
  );
}
