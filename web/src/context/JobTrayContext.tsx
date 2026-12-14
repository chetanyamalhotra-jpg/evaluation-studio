import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { api } from "../api/client";

export interface TrackedJob {
  jobId: string;
  kind: "run" | "quick_compare" | "ablation";
  label: string;
  modelId: string;
  status: "running" | "completed" | "budget_exceeded" | "failed";
  completed: number;
  total: number;
  spentUsd: number;
  maxCostUsd: number;
  lastLatencyMs: number | null;
  receiptDir: string | null;
  receiptIds?: string[];
  error: string | null;
}

interface JobTrayContextValue {
  jobs: TrackedJob[];
  registerRunJob: (opts: {
    runId: string;
    kind?: "run" | "ablation";
    label: string;
    modelId: string;
    total: number;
    maxCostUsd: number;
  }) => void;
  registerExternalJob: (job: TrackedJob) => void;
  updateExternalJob: (jobId: string, patch: Partial<TrackedJob>) => void;
  dismissJob: (jobId: string) => void;
}

const JobTrayContext = createContext<JobTrayContextValue | null>(null);

export function JobTrayProvider({ children }: { children: ReactNode }) {
  const [jobs, setJobs] = useState<TrackedJob[]>([]);
  const streamsRef = useRef<Map<string, () => void>>(new Map());

  const dismissJob = useCallback((jobId: string) => {
    const stop = streamsRef.current.get(jobId);
    if (stop) {
      stop();
      streamsRef.current.delete(jobId);
    }
    setJobs((prev) => prev.filter((j) => j.jobId !== jobId));
  }, []);

  const registerExternalJob = useCallback((job: TrackedJob) => {
    setJobs((prev) => {
      const exists = prev.some((j) => j.jobId === job.jobId);
      if (exists) {
        return prev.map((j) => (j.jobId === job.jobId ? { ...j, ...job } : j));
      }
      return [job, ...prev].slice(0, 6);
    });
  }, []);

  const updateExternalJob = useCallback((jobId: string, patch: Partial<TrackedJob>) => {
    setJobs((prev) => prev.map((j) => (j.jobId === jobId ? { ...j, ...patch } : j)));
  }, []);

  const registerRunJob = useCallback(
    (opts: {
      runId: string;
      kind?: "run" | "ablation";
      label: string;
      modelId: string;
      total: number;
      maxCostUsd: number;
    }) => {
      registerExternalJob({
        jobId: opts.runId,
        kind: opts.kind ?? "run",
        label: opts.label,
        modelId: opts.modelId,
        status: "running",
        completed: 0,
        total: opts.total,
        spentUsd: 0,
        maxCostUsd: opts.maxCostUsd,
        lastLatencyMs: null,
        receiptDir: null,
        error: null,
      });

      const existing = streamsRef.current.get(opts.runId);
      if (existing) existing();

      if (typeof EventSource === "undefined" || typeof api.subscribeRunEvents !== "function") {
        return;
      }
      const stop = api.subscribeRunEvents(opts.runId, {
        onSampleScored: (data) => {
          setJobs((prev) =>
            prev.map((j) =>
              j.jobId === opts.runId
                ? {
                    ...j,
                    completed: data.index ?? j.completed + 1,
                    total: data.total ?? j.total,
                    spentUsd: data.spent_usd ?? j.spentUsd,
                  }
                : j
            )
          );
        },
        onCompleted: (data) => {
          const dirName = data.receipt_dir
            ? data.receipt_dir.replace(/\\/g, "/").split("/").pop() ?? null
            : null;
          setJobs((prev) =>
            prev.map((j) =>
              j.jobId === opts.runId
                ? {
                    ...j,
                    status: "completed",
                    completed: j.total,
                    spentUsd: data.spent_usd ?? j.spentUsd,
                    receiptDir: dirName,
                    receiptIds: data.receipt_ids,
                  }
                : j
            )
          );
          streamsRef.current.delete(opts.runId);
        },
        onBudgetExceeded: (data) => {
          setJobs((prev) =>
            prev.map((j) =>
              j.jobId === opts.runId
                ? {
                    ...j,
                    status: "budget_exceeded",
                    spentUsd: data.spent_usd ?? j.spentUsd,
                    error: data.error ?? "Budget cap reached",
                  }
                : j
            )
          );
          streamsRef.current.delete(opts.runId);
        },
        onError: (data) => {
          setJobs((prev) =>
            prev.map((j) =>
              j.jobId === opts.runId
                ? { ...j, status: "failed", error: data.message || "Run failed" }
                : j
            )
          );
          streamsRef.current.delete(opts.runId);
        },
      });
      streamsRef.current.set(opts.runId, stop);
    },
    [registerExternalJob]
  );

  useEffect(() => {
    const active = streamsRef.current;
    return () => {
      for (const stop of active.values()) {
        stop();
      }
      active.clear();
    };
  }, []);

  return (
    <JobTrayContext.Provider
      value={{ jobs, registerRunJob, registerExternalJob, updateExternalJob, dismissJob }}
    >
      {children}
    </JobTrayContext.Provider>
  );
}

const NOOP_JOB_TRAY: JobTrayContextValue = {
  jobs: [],
  registerRunJob: () => {},
  registerExternalJob: () => {},
  updateExternalJob: () => {},
  dismissJob: () => {},
};

export function useJobTray(): JobTrayContextValue {
  const ctx = useContext(JobTrayContext);
  return ctx ?? NOOP_JOB_TRAY;
}
