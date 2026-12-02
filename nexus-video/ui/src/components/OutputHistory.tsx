import { RotateCcw, Trash2 } from "lucide-react";
import { withTokenQuery } from "../api/client";
import type { OutputRecord } from "../api/types";

interface OutputHistoryProps {
  outputs: OutputRecord[];
  selectedId: string | null;
  onSelect: (rec: OutputRecord) => void;
  onReuse: (rec: OutputRecord) => void;
  onDelete: (id: string) => Promise<void>;
}

export function OutputHistory({
  outputs,
  selectedId,
  onSelect,
  onReuse,
  onDelete,
}: OutputHistoryProps) {
  return (
    <section className="history-strip" aria-label="Recent outputs">
      <div className="history-header">
        <span style={{ fontSize: 12, fontWeight: 600, color: "var(--text-secondary)" }}>
          Saved Outputs ({outputs.length})
        </span>
        <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
          Persisted to Drive (video-studio/outputs)
        </span>
      </div>

      {outputs.length === 0 ? (
        <div style={{ color: "var(--text-muted)", fontSize: 12, padding: "6px 0" }}>
          No clips generated yet. Completed videos appear here with thumbnails and reproducible settings.
        </div>
      ) : (
        <div className="history-list">
          {outputs.map((rec) => (
            <div
              key={rec.id}
              className={`history-card ${selectedId === rec.id ? "selected" : ""}`}
            >
              <div
                className="history-thumb-wrap"
                onClick={() => onSelect(rec)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onSelect(rec);
                  }
                }}
              >
                {rec.thumbnail_url ? (
                  <img
                    src={withTokenQuery(rec.thumbnail_url)}
                    alt={rec.prompt.slice(0, 60)}
                    className="history-thumb"
                  />
                ) : (
                  <div
                    style={{
                      width: "100%",
                      height: "100%",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      color: "var(--text-muted)",
                      fontSize: 11,
                    }}
                  >
                    MP4
                  </div>
                )}
                <span className="history-badge">{rec.duration_s.toFixed(1)}s</span>
              </div>

              <div className="history-body">
                <div className="history-prompt" title={rec.prompt}>
                  {rec.prompt}
                </div>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    marginTop: 2,
                  }}
                >
                  <span className="mono" style={{ color: "var(--text-muted)", fontSize: 10.5 }}>
                    {rec.model_id} · {rec.width}×{rec.height}
                  </span>
                  <div style={{ display: "flex", gap: 2 }}>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      title="Reuse prompt & settings"
                      onClick={() => onReuse(rec)}
                    >
                      <RotateCcw size={12} />
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      title="Delete clip"
                      onClick={() => {
                        if (window.confirm("Delete this video clip from Drive?")) {
                          void onDelete(rec.id);
                        }
                      }}
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
