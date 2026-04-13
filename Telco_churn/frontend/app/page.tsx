"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import * as XLSX from "xlsx";
import { z } from "zod";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";
import { Table, TBody, TD, TH, THead, TR } from "@/components/ui/table";
import { Tabs } from "@/components/ui/tabs";
import { getHealth, getReady, predictBatch, predictOne } from "@/lib/api";
import { predictionSchema, requiredColumns } from "@/lib/constants";
import type { PredictPayload, PredictResult } from "@/lib/types";

const defaults: PredictPayload = {
  gender: "Male",
  senior_citizen: 0,
  partner: "No",
  dependents: "No",
  tenure_months: 12,
  phone_service: "Yes",
  multiple_lines: "No",
  internet_service: "DSL",
  online_security: "Yes",
  online_backup: "No",
  device_protection: "No",
  tech_support: "No",
  streaming_tv: "No",
  streaming_movies: "No",
  contract: "Month-to-month",
  paperless_billing: "Yes",
  payment_method: "Electronic check",
  monthly_charges: 70,
  total_charges: 1200,
};

function riskLevel(p: number): "Low" | "Medium" | "High" {
  if (p >= 0.7) return "High";
  if (p >= 0.4) return "Medium";
  return "Low";
}

function parseFile(file: File): Promise<Record<string, unknown>[]> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const data = event.target?.result;
        if (!data) return reject(new Error("Could not read file data"));
        const wb = XLSX.read(data, { type: "array" });
        const sheet = wb.Sheets[wb.SheetNames[0]];
        const rows = XLSX.utils.sheet_to_json<Record<string, unknown>>(sheet, {
          defval: "",
        });
        resolve(rows);
      } catch (e) {
        reject(e);
      }
    };
    reader.onerror = () => reject(new Error("Failed to read uploaded file"));
    reader.readAsArrayBuffer(file);
  });
}

export default function Page() {
  const [tab, setTab] = useState<"single" | "batch">("single");
  const [form, setForm] = useState<PredictPayload>(defaults);
  const [singleLoading, setSingleLoading] = useState(false);
  const [singleError, setSingleError] = useState<string | null>(null);
  const [singleResult, setSingleResult] = useState<PredictResult | null>(null);

  const [health, setHealth] = useState<"unknown" | "ok" | "down">("unknown");
  const [ready, setReady] = useState<"unknown" | "ready" | "not-ready">("unknown");
  const [readyModel, setReadyModel] = useState<string | null>(null);

  const [batchRaw, setBatchRaw] = useState<Record<string, unknown>[]>([]);
  const [batchResults, setBatchResults] = useState<(Record<string, unknown> & PredictResult)[]>([]);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);
  const [contractFilter, setContractFilter] = useState<string>("all");
  const [paymentFilter, setPaymentFilter] = useState<string>("all");

  useEffect(() => {
    const check = async () => {
      try {
        const h = await getHealth();
        setHealth(h.status === "ok" ? "ok" : "down");
      } catch {
        setHealth("down");
      }
      try {
        const r = await getReady();
        setReady(r.model_loaded ? "ready" : "not-ready");
        setReadyModel(r.model_name ?? null);
      } catch {
        setReady("not-ready");
      }
    };
    void check();
  }, []);

  const filteredBatch = useMemo(() => {
    return batchResults.filter((row) => {
      if (contractFilter !== "all" && row.contract !== contractFilter) return false;
      if (paymentFilter !== "all" && row.payment_method !== paymentFilter) return false;
      return true;
    });
  }, [batchResults, contractFilter, paymentFilter]);

  const batchKpi = useMemo(() => {
    if (!filteredBatch.length) return null;
    const probs = filteredBatch.map((r) => Number(r.churn_probability));
    const avg = probs.reduce((a, b) => a + b, 0) / probs.length;
    const churnCount = filteredBatch.filter((r) => Number(r.predicted_label) === 1).length;
    const highRisk = filteredBatch.filter((r) => Number(r.churn_probability) >= 0.7).length;
    return {
      averageProbability: avg,
      churnCount,
      churnRate: churnCount / filteredBatch.length,
      highRiskCount: highRisk,
    };
  }, [filteredBatch]);

  const onSinglePredict = async () => {
    setSingleError(null);
    setSingleResult(null);
    const parsed = predictionSchema.safeParse(form);
    if (!parsed.success) {
      setSingleError(parsed.error.errors[0]?.message ?? "Invalid input");
      return;
    }
    try {
      setSingleLoading(true);
      const res = await predictOne(parsed.data);
      setSingleResult(res);
    } catch (e) {
      setSingleError(e instanceof Error ? e.message : "Prediction request failed");
    } finally {
      setSingleLoading(false);
    }
  };

  const onBatchUpload = async (file: File | null) => {
    setBatchError(null);
    setBatchRaw([]);
    setBatchResults([]);
    if (!file) return;
    try {
      if (!file.name.endsWith(".csv") && !file.name.endsWith(".xlsx")) {
        throw new Error("Invalid file type. Please upload CSV or XLSX.");
      }
      const rows = await parseFile(file);
      if (!rows.length) throw new Error("Uploaded file is empty.");
      const missing = requiredColumns.filter((c) => !(c in rows[0]));
      if (missing.length) throw new Error(`Missing required columns: ${missing.join(", ")}`);
      setBatchRaw(rows);
    } catch (e) {
      setBatchError(e instanceof Error ? e.message : "Failed to process file.");
    }
  };

  const onBatchPredict = async () => {
    setBatchError(null);
    setBatchResults([]);
    try {
      setBatchLoading(true);
      const validated: PredictPayload[] = batchRaw.map((r, i) => {
        const parsed = predictionSchema.safeParse(r);
        if (!parsed.success) {
          throw new Error(`Row ${i + 1} invalid: ${parsed.error.errors[0]?.message ?? "bad data"}`);
        }
        return parsed.data;
      });
      const prediction = await predictBatch(validated);
      const merged = validated.map((row, i) => ({
        ...row,
        ...prediction.predictions[i],
      }));
      setBatchResults(merged);
    } catch (e) {
      setBatchError(e instanceof Error ? e.message : "Batch prediction failed.");
    } finally {
      setBatchLoading(false);
    }
  };

  const distribution = useMemo(() => {
    const bins = [
      { bucket: "0-0.2", count: 0 },
      { bucket: "0.2-0.4", count: 0 },
      { bucket: "0.4-0.6", count: 0 },
      { bucket: "0.6-0.8", count: 0 },
      { bucket: "0.8-1.0", count: 0 },
    ];
    for (const row of filteredBatch) {
      const p = Number(row.churn_probability);
      if (p < 0.2) bins[0].count += 1;
      else if (p < 0.4) bins[1].count += 1;
      else if (p < 0.6) bins[2].count += 1;
      else if (p < 0.8) bins[3].count += 1;
      else bins[4].count += 1;
    }
    return bins;
  }, [filteredBatch]);

  const riskBreakdown = useMemo(() => {
    const out = { Low: 0, Medium: 0, High: 0 };
    for (const row of filteredBatch) out[riskLevel(Number(row.churn_probability))] += 1;
    return Object.entries(out).map(([risk, count]) => ({ risk, count }));
  }, [filteredBatch]);

  const byContract = useMemo(() => {
    const map = new Map<string, number[]>();
    for (const row of filteredBatch) {
      const k = String(row.contract);
      const arr = map.get(k) ?? [];
      arr.push(Number(row.churn_probability));
      map.set(k, arr);
    }
    return Array.from(map.entries()).map(([contract, values]) => ({
      contract,
      avgProbability: values.reduce((a, b) => a + b, 0) / values.length,
    }));
  }, [filteredBatch]);

  const byTenure = useMemo(() => {
    const labels = ["0-6", "7-12", "13-24", "25-48", "49-72", "73+"];
    const buckets: Record<string, number[]> = Object.fromEntries(labels.map((x) => [x, []]));
    for (const row of filteredBatch) {
      const t = Number(row.tenure_months);
      const p = Number(row.churn_probability);
      const key =
        t <= 6 ? "0-6" : t <= 12 ? "7-12" : t <= 24 ? "13-24" : t <= 48 ? "25-48" : t <= 72 ? "49-72" : "73+";
      buckets[key].push(p);
    }
    return labels.map((label) => {
      const arr = buckets[label];
      return {
        tenure: label,
        avgProbability: arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0,
      };
    });
  }, [filteredBatch]);

  const byPayment = useMemo(() => {
    const map = new Map<string, number[]>();
    for (const row of filteredBatch) {
      const k = String(row.payment_method);
      const arr = map.get(k) ?? [];
      arr.push(Number(row.churn_probability));
      map.set(k, arr);
    }
    return Array.from(map.entries()).map(([payment_method, values]) => ({
      payment_method,
      avgProbability: values.reduce((a, b) => a + b, 0) / values.length,
    }));
  }, [filteredBatch]);

  const exportCsv = () => {
    if (!filteredBatch.length) return;
    const ws = XLSX.utils.json_to_sheet(filteredBatch);
    const csv = XLSX.utils.sheet_to_csv(ws);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "churn_predictions.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const exportXlsx = () => {
    if (!filteredBatch.length) return;
    const ws = XLSX.utils.json_to_sheet(filteredBatch);
    const wb = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(wb, ws, "predictions");
    XLSX.writeFile(wb, "churn_predictions.xlsx");
  };

  return (
    <main className="gradient-hero min-h-screen">
      <div className="mx-auto max-w-7xl px-6 py-10 md:px-10">
        <section className="mb-8 flex flex-col gap-6 md:flex-row md:items-end md:justify-between">
          <div className="space-y-3">
            <Badge className="bg-zinc-900 text-zinc-200">AI Retention Intelligence</Badge>
            <h1 className="text-4xl font-semibold tracking-tight md:text-5xl">
              Churn prediction that feels
              <span className="text-primary"> product-grade</span>
            </h1>
            <p className="max-w-2xl text-zinc-300">
              Score individual customers or entire cohorts through the FastAPI
              model service, then act on clean risk signals.
            </p>
          </div>
          <div className="rounded-xl border border-border bg-card px-4 py-3 text-sm text-zinc-300">
            <div className="flex items-center gap-2">
              <span
                className={`h-2.5 w-2.5 rounded-full ${
                  health === "ok" && ready === "ready"
                    ? "bg-success"
                    : health === "down"
                    ? "bg-danger"
                    : "bg-warning"
                }`}
              />
              {health === "ok" && ready === "ready"
                ? `Service ready${readyModel ? ` · ${readyModel}` : ""}`
                : "Service status pending"}
            </div>
          </div>
        </section>

        <section className="mb-6">
          <Tabs
            tabs={[
              { value: "single", label: "Single Prediction" },
              { value: "batch", label: "Batch Analysis" },
            ]}
            value={tab}
            onChange={(v) => setTab(v as "single" | "batch")}
          />
        </section>

        {tab === "single" && (
          <Card>
            <CardHeader>
              <CardTitle>Single customer prediction</CardTitle>
              <CardDescription>
                Provide practical customer attributes and receive a calibrated churn score.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <section className="space-y-3">
                <h3 className="text-base font-semibold">Customer profile</h3>
                <div className="grid gap-4 md:grid-cols-3">
                  <div><Label>Gender</Label><Select value={form.gender} onChange={(e)=>setForm({...form, gender:e.target.value})}><option>Female</option><option>Male</option></Select></div>
                  <div><Label>Senior citizen</Label><Select value={String(form.senior_citizen)} onChange={(e)=>setForm({...form, senior_citizen:Number(e.target.value)})}><option value="0">0</option><option value="1">1</option></Select></div>
                  <div><Label>Partner</Label><Select value={form.partner} onChange={(e)=>setForm({...form, partner:e.target.value})}><option>No</option><option>Yes</option></Select></div>
                  <div><Label>Dependents</Label><Select value={form.dependents} onChange={(e)=>setForm({...form, dependents:e.target.value})}><option>No</option><option>Yes</option></Select></div>
                  <div><Label>Tenure months</Label><Input type="number" value={form.tenure_months} onChange={(e)=>setForm({...form, tenure_months:Number(e.target.value)})} /></div>
                </div>
              </section>

              <section className="space-y-3">
                <h3 className="text-base font-semibold">Services</h3>
                <div className="grid gap-4 md:grid-cols-3">
                  {(
                    [
                      "phone_service",
                      "multiple_lines",
                      "internet_service",
                      "online_security",
                      "online_backup",
                      "device_protection",
                      "tech_support",
                      "streaming_tv",
                      "streaming_movies",
                    ] as const
                  ).map((k) => (
                    <div key={k}>
                      <Label>{k.replaceAll("_", " ")}</Label>
                      <Select
                        value={form[k]}
                        onChange={(e) => setForm({ ...form, [k]: e.target.value })}
                      >
                        {(predictionSchema.shape[k] as z.ZodEnum<[string, ...string[]]>).options.map((opt) => (
                          <option key={opt}>{opt}</option>
                        ))}
                      </Select>
                    </div>
                  ))}
                </div>
              </section>

              <section className="space-y-3">
                <h3 className="text-base font-semibold">Billing and contract</h3>
                <div className="grid gap-4 md:grid-cols-2">
                  <div><Label>Contract</Label><Select value={form.contract} onChange={(e)=>setForm({...form, contract:e.target.value})}><option>Month-to-month</option><option>One year</option><option>Two year</option></Select></div>
                  <div><Label>Paperless billing</Label><Select value={form.paperless_billing} onChange={(e)=>setForm({...form, paperless_billing:e.target.value})}><option>No</option><option>Yes</option></Select></div>
                  <div><Label>Payment method</Label><Select value={form.payment_method} onChange={(e)=>setForm({...form, payment_method:e.target.value})}><option>Bank transfer (automatic)</option><option>Credit card (automatic)</option><option>Electronic check</option><option>Mailed check</option></Select></div>
                  <div><Label>Monthly charges</Label><Input type="number" value={form.monthly_charges} onChange={(e)=>setForm({...form, monthly_charges:Number(e.target.value)})} /></div>
                  <div><Label>Total charges</Label><Input type="number" value={form.total_charges} onChange={(e)=>setForm({...form, total_charges:Number(e.target.value)})} /></div>
                </div>
              </section>

              <div className="flex items-center gap-3">
                <Button size="lg" onClick={onSinglePredict} disabled={singleLoading}>
                  {singleLoading ? "Scoring..." : "Predict churn risk"}
                </Button>
                {singleError && <Alert className="border-danger/40 text-danger">{singleError}</Alert>}
              </div>

              {singleResult && (
                <Card className="border-primary/50 bg-zinc-900">
                  <CardContent className="pt-6">
                    <div className="mb-4 flex items-center justify-between">
                      <div>
                        <p className="text-sm text-zinc-400">Predicted risk level</p>
                        <p className="text-2xl font-semibold">
                          {riskLevel(singleResult.churn_probability)}
                        </p>
                      </div>
                      <Badge
                        className={
                          riskLevel(singleResult.churn_probability) === "High"
                            ? "border-danger text-danger"
                            : riskLevel(singleResult.churn_probability) === "Medium"
                            ? "border-warning text-warning"
                            : "border-success text-success"
                        }
                      >
                        {singleResult.predicted_label === 1 ? "Likely churn" : "Likely retain"}
                      </Badge>
                    </div>
                    <div className="grid gap-3 md:grid-cols-4">
                      <Metric label="churn_probability" value={singleResult.churn_probability.toFixed(3)} />
                      <Metric label="predicted_label" value={String(singleResult.predicted_label)} />
                      <Metric label="threshold_used" value={singleResult.threshold_used.toFixed(2)} />
                      <Metric label="model_name" value={singleResult.model_name} />
                    </div>
                    {singleResult.model_version && (
                      <p className="mt-4 text-xs text-zinc-400">
                        model_version: {singleResult.model_version}
                      </p>
                    )}
                    <details className="mt-4 text-sm text-zinc-300">
                      <summary className="cursor-pointer">Advanced response details</summary>
                      <pre className="mt-2 overflow-auto rounded-xl bg-zinc-950 p-3 text-xs">
                        {JSON.stringify(singleResult, null, 2)}
                      </pre>
                    </details>
                  </CardContent>
                </Card>
              )}
            </CardContent>
          </Card>
        )}

        {tab === "batch" && (
          <div className="space-y-6">
            <Card>
              <CardHeader>
                <CardTitle>Batch prediction workflow</CardTitle>
                <CardDescription>
                  Upload → Preview → Predict → Analyze → Download
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <Input
                  type="file"
                  accept=".csv,.xlsx"
                  onChange={(e) => void onBatchUpload(e.target.files?.[0] ?? null)}
                />
                {batchError && <Alert className="border-danger/40 text-danger">{batchError}</Alert>}
                {!!batchRaw.length && (
                  <>
                    <p className="text-sm text-zinc-400">
                      Loaded {batchRaw.length} rows. Required columns are validated against the API contract.
                    </p>
                    <Button onClick={onBatchPredict} disabled={batchLoading}>
                      {batchLoading ? "Predicting..." : "Run batch prediction"}
                    </Button>
                  </>
                )}
              </CardContent>
            </Card>

            {!!batchResults.length && (
              <>
                <div className="grid gap-4 md:grid-cols-4">
                  <KpiCard title="Average churn probability" value={batchKpi?.averageProbability.toFixed(3) ?? "-"} />
                  <KpiCard title="Predicted churn count" value={String(batchKpi?.churnCount ?? "-")} />
                  <KpiCard title="Predicted churn rate" value={batchKpi ? `${(batchKpi.churnRate * 100).toFixed(1)}%` : "-"} />
                  <KpiCard title="High-risk customers" value={String(batchKpi?.highRiskCount ?? "-")} />
                </div>

                <Card>
                  <CardContent className="pt-6">
                    <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
                      <div>
                        <Label>Contract filter</Label>
                        <Select value={contractFilter} onChange={(e) => setContractFilter(e.target.value)}>
                          <option value="all">All</option>
                          {Array.from(new Set(batchResults.map((x) => String(x.contract)))).map((x) => (
                            <option key={x} value={x}>{x}</option>
                          ))}
                        </Select>
                      </div>
                      <div>
                        <Label>Payment method filter</Label>
                        <Select value={paymentFilter} onChange={(e) => setPaymentFilter(e.target.value)}>
                          <option value="all">All</option>
                          {Array.from(new Set(batchResults.map((x) => String(x.payment_method)))).map((x) => (
                            <option key={x} value={x}>{x}</option>
                          ))}
                        </Select>
                      </div>
                      <div className="flex items-end gap-2">
                        <Button variant="secondary" onClick={exportCsv}>Download CSV</Button>
                        <Button variant="secondary" onClick={exportXlsx}>Download XLSX</Button>
                      </div>
                    </div>
                  </CardContent>
                </Card>

                <div className="grid gap-4 lg:grid-cols-2">
                  <ChartCard title="Churn probability distribution" data={distribution} xKey="bucket" yKey="count" />
                  <ChartCard title="Risk breakdown" data={riskBreakdown} xKey="risk" yKey="count" />
                  <ChartCard title="Segment by contract" data={byContract} xKey="contract" yKey="avgProbability" />
                  <ChartCard title="Segment by tenure bucket" data={byTenure} xKey="tenure" yKey="avgProbability" />
                  <ChartCard title="Segment by payment_method" data={byPayment} xKey="payment_method" yKey="avgProbability" />
                </div>

                <Card>
                  <CardHeader>
                    <CardTitle>Batch predictions</CardTitle>
                    <CardDescription>Filtered rows: {filteredBatch.length}</CardDescription>
                  </CardHeader>
                  <CardContent className="overflow-auto">
                    <Table>
                      <THead>
                        <TR>
                          <TH>contract</TH>
                          <TH>tenure_months</TH>
                          <TH>payment_method</TH>
                          <TH>churn_probability</TH>
                          <TH>predicted_label</TH>
                        </TR>
                      </THead>
                      <TBody>
                        {filteredBatch.slice(0, 250).map((row, idx) => (
                          <TR key={idx}>
                            <TD>{String(row.contract)}</TD>
                            <TD>{String(row.tenure_months)}</TD>
                            <TD>{String(row.payment_method)}</TD>
                            <TD>{Number(row.churn_probability).toFixed(3)}</TD>
                            <TD>{String(row.predicted_label)}</TD>
                          </TR>
                        ))}
                      </TBody>
                    </Table>
                  </CardContent>
                </Card>
              </>
            )}
          </div>
        )}
      </div>
    </main>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-border bg-card p-3">
      <p className="text-xs text-zinc-400">{label}</p>
      <p className="mt-1 text-lg font-semibold">{value}</p>
    </div>
  );
}

function KpiCard({ title, value }: { title: string; value: string }) {
  return (
    <Card>
      <CardContent className="pt-6">
        <p className="text-sm text-zinc-400">{title}</p>
        <p className="mt-2 text-3xl font-semibold">{value}</p>
      </CardContent>
    </Card>
  );
}

function ChartCard({
  title,
  data,
  xKey,
  yKey,
}: {
  title: string;
  data: Record<string, string | number>[];
  xKey: string;
  yKey: string;
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent className="h-72">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1f1f23" />
            <XAxis dataKey={xKey} stroke="#a1a1aa" fontSize={11} />
            <YAxis stroke="#a1a1aa" fontSize={11} />
            <Tooltip />
            <Bar dataKey={yKey} fill="#6d5efc" radius={[6, 6, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </CardContent>
    </Card>
  );
}
