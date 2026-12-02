/** Typed API client & SSE connector for Nexus Video Studio (port 7865). */

import type {
  ClipJobRequest,
  JobRecord,
  ModelsResponse,
  OutputRecord,
  RuntimeResponse,
  ShotSpec,
  StoryboardProject,
  UploadResponse,
} from "./types";

const TOKEN_STORAGE_KEY = "nexus_video_studio_token";

export function getStoredToken(): string {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY) || "";
  } catch {
    return "";
  }
}

export function setStoredToken(token: string): void {
  try {
    const trimmed = token.trim();
    if (trimmed) {
      localStorage.setItem(TOKEN_STORAGE_KEY, trimmed);
    } else {
      localStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // ignore storage errors in restricted contexts
  }
}

export function withTokenQuery(url: string): string {
  const token = getStoredToken();
  if (!token) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(token)}`;
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers || {});
  const token = getStoredToken();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (init?.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(path, { ...init, headers });
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail?.errors && Array.isArray(body.detail.errors)) {
        message = body.detail.errors.join(" ");
      } else if (typeof body?.detail === "string") {
        message = body.detail;
      }
    } catch {
      // keep fallback message
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export const studioApi = {
  getRuntime: () => apiFetch<RuntimeResponse>("/api/runtime"),
  getModels: (refresh = false) =>
    apiFetch<ModelsResponse>(`/api/models${refresh ? "?refresh=true" : ""}`),
  listJobs: () => apiFetch<JobRecord[]>("/api/jobs"),
  createJob: (payload: ClipJobRequest) =>
    apiFetch<JobRecord>("/api/jobs", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  cancelJob: (jobId: string) =>
    apiFetch<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),
  uploadImage: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return apiFetch<UploadResponse>("/api/uploads", {
      method: "POST",
      body: form,
    });
  },
  listOutputs: () => apiFetch<OutputRecord[]>("/api/outputs"),
  deleteOutput: (outputId: string) =>
    apiFetch<{ deleted: boolean; id: string }>(`/api/outputs/${encodeURIComponent(outputId)}`, {
      method: "DELETE",
    }),
  extractLastFrame: (outputId: string) =>
    apiFetch<UploadResponse>(`/api/outputs/${encodeURIComponent(outputId)}/extract-frame`, {
      method: "POST",
    }),
  listProjects: () => apiFetch<StoryboardProject[]>("/api/projects"),
  createProject: (title: string, description = "", shots: ShotSpec[] = []) =>
    apiFetch<StoryboardProject>("/api/projects", {
      method: "POST",
      body: JSON.stringify({ title, description, shots }),
    }),
  updateProject: (projectId: string, patch: { title?: string; description?: string; shots?: ShotSpec[] }) =>
    apiFetch<StoryboardProject>(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "PUT",
      body: JSON.stringify(patch),
    }),
  deleteProject: (projectId: string) =>
    apiFetch<{ deleted: boolean; id: string }>(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "DELETE",
    }),
  generateShot: (projectId: string, shotId: string) =>
    apiFetch<JobRecord>(
      `/api/projects/${encodeURIComponent(projectId)}/shots/${encodeURIComponent(shotId)}/generate`,
      { method: "POST" }
    ),
  renderProject: (projectId: string, stitchOnly = false) =>
    apiFetch<JobRecord>(
      `/api/projects/${encodeURIComponent(projectId)}/render${stitchOnly ? "?stitch_only=true" : ""}`,
      { method: "POST" }
    ),
};
