import { useMemo, useState } from "react";
import { Clapperboard, Download, Film, Link2, Play, Plus, RefreshCw, Trash2 } from "lucide-react";
import { studioApi, withTokenQuery } from "../api/client";
import type {
  ContinuityMode,
  JobRecord,
  ModelDescriptor,
  ShotSpec,
  StoryboardProject,
  TransitionKind,
} from "../api/types";
import { VideoPlayer } from "./VideoPlayer";

interface StoryboardViewProps {
  projects: StoryboardProject[];
  models: ModelDescriptor[];
  activeJob: JobRecord | null;
  onUpsertProject: (proj: StoryboardProject) => void;
  onRemoveProject: (id: string) => void;
}

export function StoryboardView({
  projects,
  models,
  activeJob,
  onUpsertProject,
  onRemoveProject,
}: StoryboardViewProps) {
  const [selectedId, setSelectedId] = useState<string>(projects[0]?.id ?? "");
  const [newTitle, setNewTitle] = useState("");
  const [busyMsg, setBusyMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const activeProject = useMemo(
    () => projects.find((p) => p.id === selectedId) ?? projects[0] ?? null,
    [projects, selectedId]
  );

  const isJobRunning =
    activeJob != null &&
    (activeJob.status === "queued" ||
      activeJob.status === "loading_model" ||
      activeJob.status === "generating" ||
      activeJob.status === "upscaling" ||
      activeJob.status === "post_processing");

  const defaultModelId = models.find((m) => m.status === "ready")?.id ?? models[0]?.id ?? "ltx-2.5";

  const handleCreateProject = async () => {
    const title = newTitle.trim() || `Storyboard ${projects.length + 1}`;
    setError(null);
    try {
      const created = await studioApi.createProject(title, "", [
        {
          id: `shot_01_${Date.now().toString(36)}`,
          title: "Shot 1 — Opening",
          prompt: "",
          model_id: defaultModelId,
          mode: "t2v",
          continuity: "independent",
          transition: "cut",
          transition_duration_s: 0.5,
          generate_audio: defaultModelId === "ltx-2.5",
          enable_sr: false,
          status: "pending",
        },
      ]);
      onUpsertProject(created);
      setSelectedId(created.id);
      setNewTitle("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create project.");
    }
  };

  const saveShots = async (proj: StoryboardProject, nextShots: ShotSpec[]) => {
    setError(null);
    try {
      const updated = await studioApi.updateProject(proj.id, { shots: nextShots });
      onUpsertProject(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save storyboard.");
    }
  };

  const addShot = () => {
    if (!activeProject) return;
    const idx = activeProject.shots.length + 1;
    const next: ShotSpec = {
      id: `shot_${String(idx).padStart(2, "0")}_${Date.now().toString(36)}`,
      title: `Shot ${idx}`,
      prompt: "",
      model_id: defaultModelId,
      mode: idx > 1 ? "i2v" : "t2v",
      continuity: idx > 1 ? "last_frame_handoff" : "independent",
      transition: "cut",
      transition_duration_s: 0.5,
      generate_audio: defaultModelId === "ltx-2.5",
      enable_sr: false,
      status: "pending",
    };
    void saveShots(activeProject, [...activeProject.shots, next]);
  };

  const updateShot = (shotId: string, patch: Partial<ShotSpec>) => {
    if (!activeProject) return;
    const next = activeProject.shots.map((s) => (s.id === shotId ? { ...s, ...patch } : s));
    void saveShots(activeProject, next);
  };

  const removeShot = (shotId: string) => {
    if (!activeProject) return;
    void saveShots(
      activeProject,
      activeProject.shots.filter((s) => s.id !== shotId)
    );
  };

  const runShot = async (shotId: string) => {
    if (!activeProject) return;
    setError(null);
    setBusyMsg("Queued shot generation...");
    try {
      await studioApi.generateShot(activeProject.id, shotId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start shot.");
    } finally {
      setBusyMsg(null);
    }
  };

  const runRenderAll = async (stitchOnly: boolean) => {
    if (!activeProject) return;
    setError(null);
    setBusyMsg(stitchOnly ? "Stitching master..." : "Rendering pending shots & stitching...");
    try {
      await studioApi.renderProject(activeProject.id, stitchOnly);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to render storyboard.");
    } finally {
      setBusyMsg(null);
    }
  };

  const allCompleted =
    activeProject != null &&
    activeProject.shots.length > 0 &&
    activeProject.shots.every((s) => s.status === "completed" && s.output_id);

  return (
    <div className="workspace-storyboard">
      <div className="sb-toolbar">
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <select
            className="select"
            style={{ width: 220 }}
            value={activeProject?.id ?? ""}
            onChange={(e) => setSelectedId(e.target.value)}
          >
            {projects.length === 0 && <option value="">No storyboard projects</option>}
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.title} ({p.shots.length} shots)
              </option>
            ))}
          </select>

          <input
            type="text"
            className="input"
            style={{ width: 190 }}
            placeholder="New storyboard title..."
            value={newTitle}
            onChange={(e) => setNewTitle(e.target.value)}
          />
          <button type="button" className="btn btn-sm" onClick={() => void handleCreateProject()}>
            <Plus size={13} />
            New project
          </button>

          {activeProject && (
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              title="Delete project"
              onClick={async () => {
                if (!window.confirm(`Delete storyboard "${activeProject.title}"?`)) return;
                await studioApi.deleteProject(activeProject.id);
                onRemoveProject(activeProject.id);
              }}
            >
              <Trash2 size={13} />
            </button>
          )}
        </div>

        {activeProject && (
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <button type="button" className="btn btn-sm" onClick={addShot} disabled={isJobRunning}>
              <Plus size={13} />
              Add shot
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!allCompleted || isJobRunning}
              onClick={() => void runRenderAll(true)}
            >
              <Film size={13} />
              Stitch master
            </button>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={
                activeProject.shots.length === 0 ||
                activeProject.shots.some((s) => !s.prompt.trim()) ||
                isJobRunning
              }
              onClick={() => void runRenderAll(false)}
            >
              <Clapperboard size={13} />
              Render & stitch all
            </button>
          </div>
        )}
      </div>

      <div className="sb-body">
        {error && <div className="error-box">{error}</div>}
        {busyMsg && <div className="validation-box">{busyMsg}</div>}

        {!activeProject ? (
          <div className="empty-stage">
            <Clapperboard size={28} style={{ color: "var(--text-muted)" }} />
            <div style={{ fontSize: 15, fontWeight: 600 }}>Scene-Based Storyboard Director</div>
            <div style={{ maxWidth: 460, color: "var(--text-secondary)", fontSize: 12.5 }}>
              Create a multi-shot storyboard project to chain shots using{" "}
              <strong>Last-Frame Handoff</strong>, selectively regenerate individual scenes, and stitch a
              master MP4 with transitions and normalized audio.
            </div>
            <button type="button" className="btn btn-primary" onClick={() => void handleCreateProject()}>
              <Plus size={14} />
              Create first storyboard
            </button>
          </div>
        ) : (
          <>
            <div className="sb-shots-grid">
              {activeProject.shots.map((shot, idx) => (
                <div key={shot.id} className="sb-shot-card">
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                    <input
                      type="text"
                      className="input"
                      style={{ fontWeight: 600, padding: "4px 8px" }}
                      value={shot.title}
                      onChange={(e) => updateShot(shot.id, { title: e.target.value })}
                    />
                    <span
                      className="mono"
                      style={{
                        fontSize: 11,
                        padding: "2px 6px",
                        borderRadius: 4,
                        background: "var(--bg-elevated)",
                        color:
                          shot.status === "completed"
                            ? "var(--status-ready)"
                            : shot.status === "failed"
                            ? "var(--status-error)"
                            : "var(--text-secondary)",
                      }}
                    >
                      {shot.status}
                    </span>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      disabled={isJobRunning}
                      onClick={() => removeShot(shot.id)}
                      aria-label="Remove shot"
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>

                  {shot.output_video_url && (
                    <video
                      src={withTokenQuery(shot.output_video_url)}
                      poster={shot.output_thumbnail_url ? withTokenQuery(shot.output_thumbnail_url) : undefined}
                      controls
                      style={{ width: "100%", maxHeight: 170, borderRadius: 6, background: "#000" }}
                    />
                  )}

                  <textarea
                    className="textarea"
                    style={{ minHeight: 74 }}
                    placeholder={`Describe Shot ${idx + 1} action, framing, lighting...`}
                    value={shot.prompt}
                    onChange={(e) => updateShot(shot.id, { prompt: e.target.value })}
                  />

                  <div className="field-row">
                    <div className="field">
                      <span className="field-label">Model</span>
                      <select
                        className="select"
                        value={shot.model_id}
                        onChange={(e) => updateShot(shot.id, { model_id: e.target.value })}
                      >
                        {models.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.name}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="field">
                      <span className="field-label">Continuity</span>
                      <select
                        className="select"
                        value={shot.continuity}
                        disabled={idx === 0}
                        onChange={(e) =>
                          updateShot(shot.id, { continuity: e.target.value as ContinuityMode })
                        }
                      >
                        <option value="independent">Independent</option>
                        <option value="last_frame_handoff">Last-Frame Handoff</option>
                      </select>
                    </div>
                  </div>

                  <div className="field-row">
                    <div className="field">
                      <span className="field-label">Transition In</span>
                      <select
                        className="select"
                        value={shot.transition}
                        disabled={idx === 0}
                        onChange={(e) =>
                          updateShot(shot.id, { transition: e.target.value as TransitionKind })
                        }
                      >
                        <option value="cut">Cut</option>
                        <option value="xfade">Crossfade</option>
                        <option value="fade_black">Fade through black</option>
                      </select>
                    </div>

                    <div className="field" style={{ justifyContent: "flex-end" }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        style={{ height: 34 }}
                        disabled={!shot.prompt.trim() || isJobRunning}
                        onClick={() => void runShot(shot.id)}
                      >
                        {shot.status === "completed" ? <RefreshCw size={12} /> : <Play size={12} />}
                        {shot.status === "completed" ? "Regenerate" : "Generate shot"}
                      </button>
                    </div>
                  </div>

                  {idx > 0 && shot.continuity === "last_frame_handoff" && (
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 6,
                        fontSize: 11,
                        color: "var(--text-muted)",
                      }}
                    >
                      <Link2 size={12} />
                      <span>Chains automatically from Shot {idx}&apos;s final frame</span>
                    </div>
                  )}

                  {shot.last_error && <div className="error-box">{shot.last_error}</div>}
                </div>
              ))}
            </div>

            {activeProject.master_video_url && (
              <div className="meta-panel">
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                  <div style={{ fontWeight: 600 }}>
                    Master Sequence — {activeProject.title}
                    {activeProject.master_duration_s != null && (
                      <span className="mono" style={{ marginLeft: 8, color: "var(--text-secondary)" }}>
                        ({activeProject.master_duration_s.toFixed(1)}s)
                      </span>
                    )}
                  </div>
                  <a
                    href={withTokenQuery(activeProject.master_video_url)}
                    download={`${activeProject.id}_master.mp4`}
                    className="btn btn-primary btn-sm"
                    style={{ textDecoration: "none" }}
                  >
                    <Download size={13} />
                    Download Master MP4
                  </a>
                </div>
                <VideoPlayer src={withTokenQuery(activeProject.master_video_url)} />
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
