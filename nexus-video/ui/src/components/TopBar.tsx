import { Clapperboard, Film, Layers, Settings } from "lucide-react";
import type { ConnectionState, JobRecord, RuntimeResponse } from "../api/types";

interface TopBarProps {
  workspace: "clip" | "storyboard";
  onChangeWorkspace: (ws: "clip" | "storyboard") => void;
  connection: ConnectionState;
  runtime: RuntimeResponse | null;
  activeJob: JobRecord | null;
  onOpenSettings: () => void;
}

function resolveStatusInfo(
  connection: ConnectionState,
  runtime: RuntimeResponse | null,
  activeJob: JobRecord | null
): { label: string; tone: "ready" | "busy" | "warn" | "error" } {
  if (connection === "disconnected") return { label: "Disconnected", tone: "error" };
  if (connection === "connecting" || !runtime) return { label: "Connecting", tone: "warn" };

  if (activeJob) {
    if (activeJob.status === "queued") return { label: "Queued", tone: "busy" };
    if (activeJob.status === "loading_model") return { label: "Loading model", tone: "busy" };
    if (activeJob.status === "generating") {
      const stepSuffix =
        activeJob.current_step != null && activeJob.total_steps != null
          ? ` (${activeJob.current_step}/${activeJob.total_steps})`
          : "";
      return { label: `Generating${stepSuffix}`, tone: "busy" };
    }
    if (activeJob.status === "upscaling") return { label: "Upscaling", tone: "busy" };
    if (activeJob.status === "post_processing") return { label: "Post-processing", tone: "busy" };
  }

  if (runtime.state !== "ready") {
    return { label: runtime.state.replace("_", " "), tone: "busy" };
  }
  return { label: runtime.dry_run ? "Ready (Dry-run)" : "Ready", tone: "ready" };
}

export function TopBar({
  workspace,
  onChangeWorkspace,
  connection,
  runtime,
  activeJob,
  onOpenSettings,
}: TopBarProps) {
  const status = resolveStatusInfo(connection, runtime, activeJob);
  const vramText =
    runtime && runtime.vram_used_gib != null && runtime.vram_total_gib != null
      ? `${runtime.vram_used_gib.toFixed(1)} / ${runtime.vram_total_gib.toFixed(1)} GiB`
      : null;

  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <Clapperboard size={14} />
          </span>
          <span>Nexus Video Studio</span>
        </div>

        <nav className="segmented" aria-label="Workspace mode">
          <button
            type="button"
            className={workspace === "clip" ? "active" : ""}
            onClick={() => onChangeWorkspace("clip")}
          >
            <Film size={13} />
            Single Clip
          </button>
          <button
            type="button"
            className={workspace === "storyboard" ? "active" : ""}
            onClick={() => onChangeWorkspace("storyboard")}
          >
            <Layers size={13} />
            Storyboard
          </button>
        </nav>
      </div>

      <div className="topbar-right">
        <div className="status-pill" role="status" aria-live="polite">
          <span className={`status-dot ${status.tone}`} />
          <span>{status.label}</span>
          {runtime?.active_model_id && (
            <>
              <span style={{ color: "var(--border-strong)" }}>|</span>
              <span className="mono">{runtime.active_model_id}</span>
            </>
          )}
          {vramText && (
            <>
              <span style={{ color: "var(--border-strong)" }}>|</span>
              <span className="mono" title={runtime?.gpu_name ?? "GPU VRAM"}>
                VRAM {vramText}
              </span>
            </>
          )}
        </div>

        <button
          type="button"
          className="btn btn-ghost"
          onClick={onOpenSettings}
          aria-label="Open runtime and model settings"
          title="Models & Runtime Settings"
        >
          <Settings size={15} />
          <span>Settings</span>
        </button>
      </div>
    </header>
  );
}
