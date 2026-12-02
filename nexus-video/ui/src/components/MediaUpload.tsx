import { useRef, useState } from "react";
import { ImagePlus, X } from "lucide-react";
import { studioApi, withTokenQuery } from "../api/client";
import type { UploadResponse } from "../api/types";

interface MediaUploadProps {
  label: string;
  required?: boolean;
  value: UploadResponse | null;
  onChange: (uploaded: UploadResponse | null) => void;
  disabled?: boolean;
}

export function MediaUpload({ label, required, value, onChange, disabled }: MediaUploadProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = async (file: File | undefined) => {
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const res = await studioApi.uploadImage(file);
      onChange(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  };

  return (
    <div className="field">
      <div className="field-label">
        <span>
          {label}
          {required ? " *" : ""}
        </span>
        {value && (
          <span className="mono" style={{ color: "var(--text-muted)" }}>
            {value.width}×{value.height}
          </span>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        style={{ display: "none" }}
        disabled={disabled || uploading}
        onChange={(e) => void handleFile(e.target.files?.[0])}
      />

      <div className="upload-box">
        {value ? (
          <>
            <div style={{ display: "flex", alignItems: "center", gap: 10, minWidth: 0 }}>
              <img
                src={withTokenQuery(value.url)}
                alt={label}
                className="upload-thumb"
              />
              <span
                className="mono"
                style={{
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                  color: "var(--text-secondary)",
                }}
              >
                {value.filename}
              </span>
            </div>
            <div style={{ display: "flex", gap: 4 }}>
              <button
                type="button"
                className="btn btn-sm"
                disabled={disabled || uploading}
                onClick={() => inputRef.current?.click()}
              >
                Replace
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                disabled={disabled}
                onClick={() => onChange(null)}
                aria-label={`Remove ${label}`}
              >
                <X size={14} />
              </button>
            </div>
          </>
        ) : (
          <>
            <span style={{ color: "var(--text-muted)", fontSize: 12 }}>
              {uploading ? "Uploading image..." : "PNG, JPEG, or WebP frame"}
            </span>
            <button
              type="button"
              className="btn btn-sm"
              disabled={disabled || uploading}
              onClick={() => inputRef.current?.click()}
            >
              <ImagePlus size={13} />
              Choose image
            </button>
          </>
        )}
      </div>

      {error && <div className="error-box">{error}</div>}
    </div>
  );
}
