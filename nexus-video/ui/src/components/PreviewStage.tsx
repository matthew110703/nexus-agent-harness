import { useState } from "react";
import {
  AlertCircle,
  Check,
  Copy,
  Download,
  Film,
  FolderOpen,
  Layers,
  Loader2,
  RotateCcw,
  Square,
  StepForward,
} from "lucide-react";
import { withTokenQuery } from "../api/client";
import type { JobRecord, OutputRecord } from "../api/types";
import { VideoPlayer } from "./VideoPlayer";

interface PreviewStageProps {
  activeJob: JobRecord | null;
  selectedOutput: OutputRecord | null;
  onCancelJob: (jobId: string) => Promise<void>;
  onReuseSettings: (rec: OutputRecord) => void;
  onUseLastFrame: (rec: OutputRecord) => Promise<void>;
  onSendToStoryboard: (rec: OutputRecord) => Promise<void>;
}

export function PreviewStage({
  activeJob,
  selectedOutput,
  onCancelJob,
  onReuseSettings,
  onUseLastFrame,
  onSendToStoryboard,
}: PreviewStageProps) {
  const [copiedPath, setCopiedPath] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [sendingSb, setSendingSb] = useState(false);

  const isRunning =
    activeJob != null &&
    (activeJob.status === "queued" ||
      activeJob.status === "loading_model" ||
      activeJob.status === "generating" ||
      activeJob.status === "upscaling" ||
      activeJob.status === "post_processing");

  const showFailure = activeJob != null && activeJob.status === "failed";
  const showCancelled = activeJob != null && activeJob.status === "cancelled";

  const copyDrivePath = async (drivePath: string) => {
    try {
      await navigator.clipboard.writeText(drivePath);
      setCopiedPath(true);
      window.setTimeout(() => setCopiedPath(false), 1800);
    } catch {
      // clipboard unavailable
    }
  };

  return (
    <section className="preview-stage" aria-label="Video preview">
      {/* Real active generation status banner */}
      {isRunning && activeJob && (
        <div
          className="meta-panel"
          style={{ borderColor: "rgba(91, 141, 239, 0.45)", background: "rgba(91, 141, 239, 0.06)" }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <Loader2 size={16} style={{ color: "var(--accent)" }} />
              <div>
                <div style={{ fontWeight: 600, fontSize: 13 }}>
                  {activeJob.status.replace("_", " ").replace(/\b\w/g, (c) => c.toUpperCase())}
                  {activeJob.current_step != null && activeJob.total_steps != null && (
                    <span className="mono" style={{ marginLeft: 8, color: "var(--accent)" }}>
                      Step {activeJob.current_step} / {activeJob.total_steps}
                    </span>
                  )}
                </div>
                <div style={{ color: "var(--text-secondary)", fontSize: 12 }}>
                  {activeJob.message || "Waiting for worker telemetry..."}
                </div>
              </div>
            </div>

            {activeJob.cancellable && (
              <button
                type="button"
                className="btn btn-danger btn-sm"
                onClick={() => void onCancelJob(activeJob.id)}
              >
                <Square size={12} />
                Cancel
              </button>
            )}
          </div>
        </div>
      )}

      {/* Actionable error banner (preserves prompt & settings) */}
      {showFailure && activeJob && (
        <div className="error-box" style={{ display: "flex", alignItems: "flex-start", gap: 10 }}>
          <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div style={{ fontWeight: 600 }}>Generation failed</div>
            <div style={{ marginTop: 2 }}>{activeJob.error || activeJob.message || "Worker error."}</div>
          </div>
        </div>
      )}

      {showCancelled && activeJob && (
        <div className="validation-box">
          Generation cancelled. Your prompt and settings have been preserved.
        </div>
      )}

      {/* Main video player or first-run empty state */}
      {selectedOutput ? (
        <>
          <VideoPlayer
            src={withTokenQuery(selectedOutput.video_url)}
            poster={selectedOutput.thumbnail_url ? withTokenQuery(selectedOutput.thumbnail_url) : null}
          />

          <div className="action-bar">
            <div className="action-group">
              <a
                href={withTokenQuery(selectedOutput.video_url)}
                download={`${selectedOutput.id}.mp4`}
                className="btn btn-primary btn-sm"
                style={{ textDecoration: "none" }}
              >
                <Download size={13} />
                Download MP4
              </a>

              <button
                type="button"
                className="btn btn-sm"
                onClick={() => onReuseSettings(selectedOutput)}
              >
                <RotateCcw size={13} />
                Reuse settings
              </button>

              <button
                type="button"
                className="btn btn-sm"
                disabled={extracting}
                onClick={async () => {
                  setExtracting(true);
                  try {
                    await onUseLastFrame(selectedOutput);
                  } finally {
                    setExtracting(false);
                  }
                }}
              >
                <StepForward size={13} />
                {extracting ? "Extracting..." : "Use Last Frame -> I2V"}
              </button>

              <button
                type="button"
                className="btn btn-sm"
                disabled={sendingSb}
                onClick={async () => {
                  setSendingSb(true);
                  try {
                    await onSendToStoryboard(selectedOutput);
                  } finally {
                    setSendingSb(false);
                  }
                }}
              >
                <Layers size={13} />
                Add to Storyboard
              </button>
            </div>

            <button
              type="button"
              className="btn btn-ghost btn-sm"
              title={selectedOutput.drive_path}
              onClick={() => void copyDrivePath(selectedOutput.drive_path)}
            >
              {copiedPath ? <Check size={13} /> : <Copy size={13} />}
              {copiedPath ? "Copied Drive path" : "Copy Drive path"}
            </button>
          </div>

          {/* Reproducibility details */}
          <div className="meta-panel">
            <div style={{ fontSize: 12.5, color: "var(--text-primary)" }}>{selectedOutput.prompt}</div>
            {selectedOutput.negative_prompt && (
              <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                Negative: {selectedOutput.negative_prompt}
              </div>
            )}
            <div className="meta-grid">
              <span>
                Model: <strong style={{ color: "var(--text-primary)" }}>{selectedOutput.model_name}</strong>
              </span>
              {selectedOutput.variant_id && (
                <span>
                  Variant: <span className="mono">{selectedOutput.variant_id}</span>
                </span>
              )}
              <span>
                Mode: <span className="mono">{selectedOutput.mode.toUpperCase()}</span>
              </span>
              <span>
                Output:{" "}
                <span className="mono">
                  {selectedOutput.width}×{selectedOutput.height} @ {selectedOutput.fps}fps ({selectedOutput.duration_s}s)
                </span>
              </span>
              <span>
                Steps: <span className="mono">{selectedOutput.steps}</span>
              </span>
              <span>
                Seed: <span className="mono">{selectedOutput.seed}</span>
              </span>
              {selectedOutput.has_audio && <span>Audio: Synced</span>}
              {selectedOutput.sr_applied && (
                <span>
                  SR: <span className="mono">{selectedOutput.sr_applied}</span>
                </span>
              )}
            </div>
            <div
              className="mono"
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                color: "var(--text-muted)",
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
            >
              <FolderOpen size={12} />
              <span>{selectedOutput.drive_path}</span>
            </div>
          </div>
        </>
      ) : (
        <div className="empty-stage">
          <Film size={28} style={{ color: "var(--text-muted)" }} />
          <div style={{ fontSize: 15, fontWeight: 600 }}>Ready to generate video</div>
          <div style={{ maxWidth: 420, color: "var(--text-secondary)", fontSize: 12.5 }}>
            Choose <strong>LTX-2.5</strong> (synchronized audio-video, T2V, I2V, FLF2V) or{" "}
            <strong>HunyuanVideo-1.5</strong> (T2V, I2V, glyph text, latent SR) on the left, enter a scene prompt,
            and click <strong>Generate video</strong>. Outputs are saved directly to Google Drive.
          </div>
        </div>
      )}
    </section>
  );
}
