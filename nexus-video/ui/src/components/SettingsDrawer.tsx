import { useState } from "react";
import { RefreshCw, X } from "lucide-react";
import { getStoredToken, setStoredToken } from "../api/client";
import type { KeyframeModelStatus, ModelDescriptor, RuntimeResponse } from "../api/types";

interface SettingsDrawerProps {
  open: boolean;
  onClose: () => void;
  runtime: RuntimeResponse | null;
  models: ModelDescriptor[];
  keyframeModel: KeyframeModelStatus | null;
  modelsRoot: string;
  onRefreshInventory: () => Promise<void>;
}

export function SettingsDrawer({
  open,
  onClose,
  runtime,
  models,
  keyframeModel,
  modelsRoot,
  onRefreshInventory,
}: SettingsDrawerProps) {
  const [token, setToken] = useState(getStoredToken());
  const [refreshing, setRefreshing] = useState(false);

  if (!open) return null;

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefreshInventory();
    } finally {
      setRefreshing(false);
    }
  };

  return (
    <div className="drawer-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="Settings">
      <div className="drawer" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-header">
          <strong style={{ fontSize: 14 }}>Runtime &amp; Model Registry</strong>
          <button type="button" className="btn btn-ghost btn-sm" onClick={onClose} aria-label="Close settings">
            <X size={15} />
          </button>
        </div>

        <div className="drawer-body">
          {/* Runtime Telemetry */}
          <div className="meta-panel">
            <div style={{ fontWeight: 600, fontSize: 12.5 }}>Host Hardware</div>
            {runtime ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12, color: "var(--text-secondary)" }}>
                <div>
                  GPU:{" "}
                  <span className="mono" style={{ color: "var(--text-primary)" }}>
                    {runtime.gpu_name ?? "No CUDA GPU detected"}
                  </span>
                </div>
                {runtime.vram_total_gib != null && (
                  <div>
                    VRAM:{" "}
                    <span className="mono">
                      {runtime.vram_used_gib?.toFixed(2)} / {runtime.vram_total_gib.toFixed(2)} GiB
                    </span>
                  </div>
                )}
                <div>
                  System RAM:{" "}
                  <span className="mono">
                    {runtime.ram_used_gib.toFixed(1)} / {runtime.ram_total_gib.toFixed(1)} GiB ({runtime.ram_available_gib.toFixed(1)} GiB free)
                  </span>
                </div>
                <div>
                  Disk Free: <span className="mono">{runtime.disk_free_gib.toFixed(1)} GiB</span>
                </div>
                <div>
                  Outputs: <span className="mono">{runtime.outputs_dir}</span>
                </div>
              </div>
            ) : (
              <div style={{ color: "var(--text-muted)", fontSize: 12 }}>Backend disconnected.</div>
            )}
          </div>

          {/* Model Inventory */}
          <div className="meta-panel">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <div style={{ fontWeight: 600, fontSize: 12.5 }}>Drive Model Inventory</div>
              <button
                type="button"
                className="btn btn-sm"
                disabled={refreshing}
                onClick={() => void handleRefresh()}
              >
                <RefreshCw size={12} />
                {refreshing ? "Scanning..." : "Rescan Drive"}
              </button>
            </div>
            <div className="mono" style={{ color: "var(--text-muted)", fontSize: 11 }}>
              {modelsRoot}
            </div>

            {models.map((m) => (
              <div
                key={m.id}
                style={{
                  padding: "10px",
                  borderRadius: 6,
                  background: "var(--bg-input)",
                  border: "1px solid var(--border-subtle)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong style={{ fontSize: 12.5 }}>{m.name}</strong>
                  <span
                    className="mono"
                    style={{
                      color: m.status === "ready" ? "var(--status-ready)" : "var(--status-warn)",
                    }}
                  >
                    {m.status} · {m.size_gib.toFixed(1)} GiB
                  </span>
                </div>
                <div style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                  Modes: {m.capabilities.modes.map((x) => x.toUpperCase()).join(", ")}
                  {m.capabilities.supports_audio ? " · Synced Audio" : ""}
                  {m.capabilities.supports_sr ? ` · SR (${m.capabilities.sr_targets.join("/")})` : ""}
                </div>
                {m.missing_files.length > 0 && (
                  <div style={{ fontSize: 11, color: "var(--status-error)" }}>
                    Missing: {m.missing_files.join(", ")}
                  </div>
                )}
              </div>
            ))}

            {keyframeModel && (
              <div
                style={{
                  padding: "8px 10px",
                  borderRadius: 6,
                  background: "var(--bg-input)",
                  border: "1px solid var(--border-subtle)",
                  fontSize: 11.5,
                  color: "var(--text-secondary)",
                }}
              >
                Storyboard Keyframes (<strong>{keyframeModel.id}</strong>):{" "}
                <span className="mono">{keyframeModel.available ? "ready" : keyframeModel.reason}</span>
              </div>
            )}
          </div>

          {/* Optional API Token */}
          <div className="meta-panel">
            <div style={{ fontWeight: 600, fontSize: 12.5 }}>Studio Auth Token (Optional)</div>
            <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
              Required only when the Colab server is started with <code>NEXUS_VIDEO_API_KEY</code>.
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              <input
                type="password"
                className="input mono"
                value={token}
                placeholder="Paste studio token..."
                onChange={(e) => setToken(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setStoredToken(token);
                  window.location.reload();
                }}
              >
                Apply
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
