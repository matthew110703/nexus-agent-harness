/** Central studio state hook backed by real REST + SSE streams from port 7865. */

import { useCallback, useEffect, useRef, useState } from "react";
import { studioApi, withTokenQuery } from "../api/client";
import type {
  ConnectionState,
  JobRecord,
  KeyframeModelStatus,
  ModelDescriptor,
  OutputRecord,
  RuntimeResponse,
  StoryboardProject,
} from "../api/types";

export interface StudioStore {
  connection: ConnectionState;
  connectionError: string | null;
  runtime: RuntimeResponse | null;
  models: ModelDescriptor[];
  keyframeModel: KeyframeModelStatus | null;
  modelsRoot: string;
  activeJob: JobRecord | null;
  outputs: OutputRecord[];
  selectedOutput: OutputRecord | null;
  projects: StoryboardProject[];
  setSelectedOutput: (rec: OutputRecord | null) => void;
  setActiveJob: (job: JobRecord | null) => void;
  refreshAll: (refreshModels?: boolean) => Promise<void>;
  deleteOutput: (id: string) => Promise<void>;
  upsertProject: (proj: StoryboardProject) => void;
  removeProject: (id: string) => void;
}

export function useStudioStore(): StudioStore {
  const [connection, setConnection] = useState<ConnectionState>("connecting");
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [runtime, setRuntime] = useState<RuntimeResponse | null>(null);
  const [models, setModels] = useState<ModelDescriptor[]>([]);
  const [keyframeModel, setKeyframeModel] = useState<KeyframeModelStatus | null>(null);
  const [modelsRoot, setModelsRoot] = useState("");
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [outputs, setOutputs] = useState<OutputRecord[]>([]);
  const [selectedOutput, setSelectedOutput] = useState<OutputRecord | null>(null);
  const [projects, setProjects] = useState<StoryboardProject[]>([]);

  const sseRef = useRef<EventSource | null>(null);

  const refreshAll = useCallback(async (refreshModels = false) => {
    setConnection((prev) => (prev === "connected" ? "connected" : "connecting"));
    try {
      const [rt, md, outs, jobs, projs] = await Promise.all([
        studioApi.getRuntime(),
        studioApi.getModels(refreshModels),
        studioApi.listOutputs(),
        studioApi.listJobs(),
        studioApi.listProjects(),
      ]);
      setRuntime(rt);
      setModels(md.models);
      setKeyframeModel(md.keyframe_model);
      setModelsRoot(md.models_root);
      setOutputs(outs);
      setProjects(projs);
      setSelectedOutput((curr) => {
        if (curr && outs.some((o) => o.id === curr.id)) return curr;
        return outs[0] ?? null;
      });
      const liveJob = jobs.find(
        (j) =>
          j.status === "queued" ||
          j.status === "loading_model" ||
          j.status === "generating" ||
          j.status === "upscaling" ||
          j.status === "post_processing"
      );
      if (liveJob) {
        setActiveJob(liveJob);
      }
      setConnection("connected");
      setConnectionError(null);
    } catch (err) {
      setConnection("disconnected");
      setConnectionError(err instanceof Error ? err.message : "Unable to reach Nexus Video Studio backend.");
    }
  }, []);

  useEffect(() => {
    void refreshAll(false);

    const es = new EventSource(withTokenQuery("/api/events"));
    sseRef.current = es;

    es.onopen = () => {
      setConnection("connected");
      setConnectionError(null);
    };

    es.onerror = () => {
      setConnection("disconnected");
    };

    es.addEventListener("runtime_state", (e: MessageEvent) => {
      try {
        const data = JSON.parse(e.data);
        setRuntime((prev) =>
          prev
            ? {
                ...prev,
                state: data.state ?? prev.state,
                active_job_id: data.active_job_id ?? null,
                active_model_id: data.active_model_id ?? null,
              }
            : prev
        );
      } catch {
        // ignore malformed event
      }
    });

    es.addEventListener("job_updated", (e: MessageEvent) => {
      try {
        const job = JSON.parse(e.data) as JobRecord;
        setActiveJob(job);
        if (job.status === "completed" && job.output) {
          setSelectedOutput(job.output);
        }
        if (job.status === "completed" || job.status === "failed" || job.status === "cancelled") {
          void studioApi.getRuntime().then(setRuntime).catch(() => {});
        }
      } catch {
        // ignore
      }
    });

    es.addEventListener("output_created", (e: MessageEvent) => {
      try {
        const rec = JSON.parse(e.data) as OutputRecord;
        setOutputs((prev) => [rec, ...prev.filter((o) => o.id !== rec.id)]);
        setSelectedOutput(rec);
      } catch {
        // ignore
      }
    });

    es.addEventListener("project_updated", (e: MessageEvent) => {
      try {
        const proj = JSON.parse(e.data) as StoryboardProject;
        setProjects((prev) => {
          const exists = prev.some((p) => p.id === proj.id);
          return exists ? prev.map((p) => (p.id === proj.id ? proj : p)) : [proj, ...prev];
        });
      } catch {
        // ignore
      }
    });

    // Periodic lightweight runtime telemetry refresh (VRAM/RAM/Disk)
    const timer = window.setInterval(() => {
      void studioApi
        .getRuntime()
        .then((rt) => {
          setRuntime(rt);
          setConnection("connected");
        })
        .catch(() => {});
    }, 10000);

    return () => {
      window.clearInterval(timer);
      es.close();
      sseRef.current = null;
    };
  }, [refreshAll]);

  const deleteOutput = useCallback(async (id: string) => {
    await studioApi.deleteOutput(id);
    setOutputs((prev) => {
      const next = prev.filter((o) => o.id !== id);
      setSelectedOutput((curr) => (curr?.id === id ? next[0] ?? null : curr));
      return next;
    });
  }, []);

  const upsertProject = useCallback((proj: StoryboardProject) => {
    setProjects((prev) => {
      const exists = prev.some((p) => p.id === proj.id);
      return exists ? prev.map((p) => (p.id === proj.id ? proj : p)) : [proj, ...prev];
    });
  }, []);

  const removeProject = useCallback((id: string) => {
    setProjects((prev) => prev.filter((p) => p.id !== id));
  }, []);

  return {
    connection,
    connectionError,
    runtime,
    models,
    keyframeModel,
    modelsRoot,
    activeJob,
    outputs,
    selectedOutput,
    projects,
    setSelectedOutput,
    setActiveJob,
    refreshAll,
    deleteOutput,
    upsertProject,
    removeProject,
  };
}
