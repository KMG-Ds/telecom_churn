import { apiBaseUrl } from "@/lib/constants";
import type { PredictBatchResponse, PredictPayload, PredictResult } from "@/lib/types";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${apiBaseUrl}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${path} failed (${res.status}): ${text}`);
  }
  return (await res.json()) as T;
}

export async function getHealth() {
  return request<{ status: string }>("/health");
}

export async function getReady() {
  return request<{ status: string; model_loaded: boolean; model_name?: string }>(
    "/ready"
  );
}

export async function predictOne(payload: PredictPayload) {
  return request<PredictResult>("/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function predictBatch(rows: PredictPayload[]) {
  return request<PredictBatchResponse>("/predict_batch", {
    method: "POST",
    body: JSON.stringify({ rows }),
  });
}
