"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  ArrowUpRight,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Download,
  FileSpreadsheet,
  Loader2,
  Play,
  Upload,
  X,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  BentoCard,
  SegmentedArcGauge,
  VioletInsightsCard,
  type InsightSlide,
} from "@/components/BentoWidgets";
import {
  CLASS_ORDER,
  CLASS_STYLE,
  CSV_COLUMNS,
  MODEL_META,
  formatFeatureName,
  formatPercent,
} from "@/lib/constants";
import type {
  BatchPredictResponse,
  CreditClass,
  CustomerFeatures,
  PredictResponse,
  PresetEntry,
} from "@/types/credit";

interface BatchTabProps {
  presets: Record<CreditClass, PresetEntry> | null;
}

const STRING_COLS = new Set([
  "Credit_Mix",
  "Occupation",
  "Payment_of_Min_Amount",
  "Payment_Behaviour",
]);

function parseCsvText(csvText: string): CustomerFeatures[] {
  const lines = csvText
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length < 2) {
    throw new Error("CSV harus memiliki 1 baris header dan minimal 1 baris data.");
  }
  const headers = lines[0].split(",").map((h) => h.trim());
  const missing = CSV_COLUMNS.filter((c) => !headers.includes(c));
  if (missing.length > 0) {
    throw new Error(`Kolom wajib tidak ditemukan: ${missing.slice(0, 5).join(", ")}`);
  }

  return lines.slice(1, 51).map((line, idx) => {
    const vals = line.split(",").map((v) => v.trim());
    const obj: Record<string, string | number> = {};
    for (const col of CSV_COLUMNS) {
      const colIdx = headers.indexOf(col);
      const raw = vals[colIdx] ?? "";
      if (STRING_COLS.has(col)) {
        obj[col] = raw;
      } else {
        const num = Number(raw);
        if (!Number.isFinite(num)) {
          throw new Error(`Nilai tidak valid pada baris ${idx + 2}, kolom "${col}": "${raw}"`);
        }
        obj[col] = num;
      }
    }
    return obj as unknown as CustomerFeatures;
  });
}

export default function BatchTab({ presets }: BatchTabProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [batchRecords, setBatchRecords] = useState<CustomerFeatures[]>([]);
  const [batchResult, setBatchResult] = useState<BatchPredictResponse | null>(null);

  // Per-row detail modal state
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [detailCache, setDetailCache] = useState<Record<number, PredictResponse>>({});
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  useEffect(() => {
    if (selectedIdx === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSelectedIdx(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedIdx]);

  async function runBatch(records: CustomerFeatures[], sourceLabel: string) {
    setLoading(true);
    setError(null);
    setFileName(sourceLabel);
    setSelectedIdx(null);
    setDetailCache({});
    setDetailError(null);
    try {
      const res = await fetch("/api/predict-batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ records }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data?.error ?? "Gagal memproses batch CSV.");
        return;
      }
      setBatchRecords(records);
      setBatchResult(data as BatchPredictResponse);
    } catch {
      setError("Koneksi ke endpoint batch gagal. Pastikan backend FastAPI aktif.");
    } finally {
      setLoading(false);
    }
  }

  async function openRowDetail(idx: number) {
    setSelectedIdx(idx);
    setDetailError(null);
    if (detailCache[idx]) {
      return;
    }
    const record = batchRecords[idx];
    if (!record) return;
    setDetailLoading(true);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(record),
      });
      const data = await res.json();
      if (!res.ok) {
        setDetailError(data?.error ?? "Gagal memuat analisis detail XAI.");
        return;
      }
      setDetailCache((prev) => ({ ...prev, [idx]: data as PredictResponse }));
    } catch {
      setDetailError("Koneksi ke API detail prediksi gagal.");
    } finally {
      setDetailLoading(false);
    }
  }

  function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const records = parseCsvText(String(reader.result ?? ""));
        void runBatch(records, `${file.name} (${records.length} baris)`);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Format file CSV tidak valid.");
      }
    };
    reader.readAsText(file);
  }

  function downloadTemplate() {
    const rows: string[] = [CSV_COLUMNS.join(",")];
    if (presets) {
      for (const cls of CLASS_ORDER) {
        const feats = presets[cls]?.features;
        if (!feats) continue;
        rows.push(CSV_COLUMNS.map((c) => String(feats[c])).join(","));
      }
    }
    const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "template_nasabah_credit_score.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  function exportResultsCsv() {
    if (!batchResult) return;
    const header =
      "No,MLP,TabNet,XGBoost,Consensus,Confidence,Agreement,Prob_Poor,Prob_Standard,Prob_Good";
    const rows = batchResult.results.map((r) =>
      [
        r.index,
        r.mlp,
        r.tabnet,
        r.xgboost,
        r.consensus,
        r.confidence.toFixed(4),
        `"${r.agreement_label}"`,
        r.probabilities.Poor.toFixed(4),
        r.probabilities.Standard.toFixed(4),
        r.probabilities.Good.toFixed(4),
      ].join(",")
    );
    const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "hasil_prediksi_batch.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  function runSampleBatch() {
    if (!presets) return;
    const records = CLASS_ORDER.map((c) => presets[c].features);
    void runBatch(records, "Sample 3 Preset Nasabah (Poor, Standard, Good)");
  }

  const activeRow =
    selectedIdx !== null && batchResult ? batchResult.results[selectedIdx] ?? null : null;
  const activeRecord = selectedIdx !== null ? batchRecords[selectedIdx] ?? null : null;
  const activeDetail = selectedIdx !== null ? detailCache[selectedIdx] ?? null : null;

  const shapChartData =
    activeDetail?.xai.shap_top_features.map((item) => ({
      name: formatFeatureName(item.feature),
      value: item.shap_value,
    })) ?? [];

  const attentionChartData =
    activeDetail?.xai.tabnet_attention.map((item) => ({
      name: formatFeatureName(item.feature),
      value: Number((item.attention_weight * 100).toFixed(2)),
    })) ?? [];

  const insightSlides: InsightSlide[] = activeDetail
    ? activeDetail.insights.map((raw, i) => ({
        badge: i === 0 ? "Konsensus AI" : `Analisis #${i}`,
        before: raw.replaceAll("**", ""),
      }))
    : [];

  return (
    <div className="space-y-4">
      <BentoCard>
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h2 className="text-base font-semibold text-white">Unggah Dataset Batch (CSV)</h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              Prediksi hingga <strong className="text-zinc-200">50 nasabah</strong> sekaligus.{" "}
              <strong className="text-violet-300">Klik baris hasil</strong> untuk melihat analisis
              lengkap + SHAP & TabNet Attention.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={downloadTemplate}
              className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.1] bg-[#18181F] px-3.5 py-2 text-xs font-semibold text-zinc-200 transition hover:bg-white/[0.08] cursor-pointer"
            >
              <Download className="h-3.5 w-3.5" />
              Template CSV
            </button>
            <button
              type="button"
              onClick={runSampleBatch}
              disabled={!presets || loading}
              className="violet-btn inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-semibold text-white transition disabled:opacity-50 cursor-pointer"
            >
              {loading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              Uji Sample (3 Nasabah)
            </button>
          </div>
        </div>

        <label className="mt-5 flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-white/[0.1] bg-[#16161C] px-6 py-10 text-center transition hover:border-violet-400/60 hover:bg-violet-500/5">
          <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-white/[0.08] bg-[#1D1D26] text-violet-300">
            <Upload className="h-5 w-5" />
          </div>
          <p className="mt-3 text-sm font-medium text-zinc-200">
            Klik untuk memilih file CSV (maks. 50 baris)
          </p>
          <p className="mt-1 text-xs text-zinc-500">
            Gunakan <strong className="text-zinc-300">Template CSV</strong> agar urutan 21 kolom
            sesuai.
          </p>
          <input type="file" accept=".csv,text/csv" onChange={handleFileUpload} className="hidden" />
        </label>

        {fileName && !error && (
          <p className="mt-3 inline-flex items-center gap-1.5 text-xs text-zinc-400">
            <FileSpreadsheet className="h-3.5 w-3.5 text-lime-400" />
            Sumber aktif: <strong className="text-zinc-200">{fileName}</strong>
          </p>
        )}

        {error && (
          <div className="mt-4 flex items-start gap-2 rounded-xl border border-[#F95738]/30 bg-[#F95738]/12 px-4 py-3 text-xs text-[#FF8C73]">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </BentoCard>

      {batchResult && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-5">
            <BentoCard className="p-4">
              <p className="text-[11px] text-zinc-500">Total Nasabah</p>
              <p className="mt-1 text-2xl font-semibold text-white">{batchResult.summary.total}</p>
            </BentoCard>
            <BentoCard className="p-4">
              <p className="text-[11px] text-zinc-500">Sepakat 3/3</p>
              <p className="mt-1 text-2xl font-semibold text-white">
                {batchResult.summary.unanimous_count}
              </p>
            </BentoCard>
            {CLASS_ORDER.map((cls) => (
              <div
                key={cls}
                className={`rounded-[22px] border p-4 ${CLASS_STYLE[cls].border} ${CLASS_STYLE[cls].bg}`}
              >
                <p className={`text-[11px] font-semibold ${CLASS_STYLE[cls].text}`}>{cls}</p>
                <p className="mt-1 text-2xl font-semibold text-white">
                  {batchResult.summary.distribution[cls] ?? 0}
                </p>
              </div>
            ))}
          </div>

          <BentoCard className="overflow-hidden p-0">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] px-5 py-4">
              <div>
                <h3 className="text-sm font-semibold text-white">Hasil Prediksi Batch</h3>
                <p className="text-[11px] text-zinc-500">
                  Klik salah satu baris untuk membuka rincian probabilitas, fitur input, & XAI
                  lokal.
                </p>
              </div>
              <button
                type="button"
                onClick={exportResultsCsv}
                className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.1] bg-[#18181F] px-3.5 py-1.5 text-xs font-semibold text-zinc-200 hover:bg-white/[0.08] cursor-pointer"
              >
                <Download className="h-3.5 w-3.5" />
                Export CSV
              </button>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="bg-[#16161C] text-[11px] font-semibold text-zinc-500 uppercase">
                  <tr>
                    <th className="px-5 py-3">#</th>
                    <th className="px-4 py-3">MLP</th>
                    <th className="px-4 py-3">TabNet</th>
                    <th className="px-4 py-3">XGBoost</th>
                    <th className="px-4 py-3">Konsensus</th>
                    <th className="px-4 py-3 text-right">Confidence</th>
                    <th className="px-4 py-3">Kesepakatan</th>
                    <th className="px-5 py-3 text-right">Aksi</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {batchResult.results.map((r, idx) => {
                    const isActive = selectedIdx === idx;
                    return (
                      <tr
                        key={r.index}
                        onClick={() => void openRowDetail(idx)}
                        className={`cursor-pointer transition-colors ${
                          isActive ? "bg-violet-500/15" : "hover:bg-white/[0.04]"
                        }`}
                      >
                        <td className="px-5 py-3 font-medium text-zinc-400">{r.index}</td>
                        <td className={`px-4 py-3 font-medium ${CLASS_STYLE[r.mlp].text}`}>
                          {r.mlp}
                        </td>
                        <td className={`px-4 py-3 font-medium ${CLASS_STYLE[r.tabnet].text}`}>
                          {r.tabnet}
                        </td>
                        <td className={`px-4 py-3 font-medium ${CLASS_STYLE[r.xgboost].text}`}>
                          {r.xgboost}
                        </td>
                        <td className="px-4 py-3">
                          <span
                            className={`inline-flex rounded-full border px-2.5 py-0.5 text-xs font-semibold ${CLASS_STYLE[r.consensus].bg} ${CLASS_STYLE[r.consensus].border} ${CLASS_STYLE[r.consensus].text}`}
                          >
                            {r.consensus}
                          </span>
                        </td>
                        <td className="px-4 py-3 text-right font-semibold text-white">
                          {formatPercent(r.confidence)}
                        </td>
                        <td className="px-4 py-3 text-xs text-zinc-400">{r.agreement_label}</td>
                        <td className="px-5 py-3 text-right">
                          <span className="inline-flex items-center gap-1 rounded-full border border-violet-400/30 bg-violet-500/15 px-2.5 py-1 text-[11px] font-semibold text-violet-200">
                            Detail
                            <ArrowUpRight className="h-3 w-3" />
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </BentoCard>
        </div>
      )}

      {/* Row Detail Modal */}
      {selectedIdx !== null && activeRow && batchResult && (
        <div
          className="fixed inset-0 z-[70] flex items-center justify-center bg-black/75 p-3 backdrop-blur-sm sm:p-6"
          onClick={() => setSelectedIdx(null)}
        >
          <div
            className="flex h-[90vh] w-full max-w-6xl flex-col overflow-hidden rounded-3xl border border-white/[0.12] bg-[#0B0B0F] shadow-[0_24px_80px_rgba(0,0,0,0.85)]"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Header */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] bg-[#111114] px-5 py-4">
              <div className="flex flex-wrap items-center gap-2.5">
                <h3 className="text-base font-semibold text-white">
                  Detail Nasabah Batch #{activeRow.index}
                </h3>
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-bold ${CLASS_STYLE[activeRow.consensus].bg} ${CLASS_STYLE[activeRow.consensus].border} ${CLASS_STYLE[activeRow.consensus].text}`}
                >
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {CLASS_STYLE[activeRow.consensus].labelId}
                </span>
                <span className="rounded-full border border-white/[0.1] bg-[#18181F] px-2.5 py-0.5 text-[11px] text-zinc-300">
                  {activeRow.agreement_label}
                </span>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={selectedIdx <= 0}
                  onClick={() => void openRowDetail(selectedIdx - 1)}
                  className="inline-flex items-center gap-1 rounded-full border border-white/[0.1] bg-[#18181F] px-3 py-1.5 text-xs text-zinc-300 hover:bg-white/[0.08] disabled:opacity-40 cursor-pointer"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                  Sebelumnya
                </button>
                <button
                  type="button"
                  disabled={selectedIdx >= batchResult.results.length - 1}
                  onClick={() => void openRowDetail(selectedIdx + 1)}
                  className="inline-flex items-center gap-1 rounded-full border border-white/[0.1] bg-[#18181F] px-3 py-1.5 text-xs text-zinc-300 hover:bg-white/[0.08] disabled:opacity-40 cursor-pointer"
                >
                  Berikutnya
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedIdx(null)}
                  aria-label="Tutup detail"
                  className="ml-1 flex h-8 w-8 items-center justify-center rounded-full border border-white/[0.1] bg-[#18181F] text-zinc-400 hover:bg-white/[0.08] hover:text-white cursor-pointer"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            {/* Modal Body */}
            <div className="flex-1 space-y-4 overflow-y-auto p-5">
              {detailLoading && !activeDetail && (
                <div className="flex items-center justify-center rounded-2xl border border-white/[0.08] bg-[#111114] p-8 text-sm text-zinc-300">
                  <Loader2 className="mr-2 h-4 w-4 animate-spin text-violet-400" />
                  Menghitung SHAP lokal & TabNet Attention untuk Nasabah #{activeRow.index}...
                </div>
              )}

              {detailError && (
                <div className="flex items-start gap-2 rounded-xl border border-[#F95738]/30 bg-[#F95738]/12 px-4 py-3 text-xs text-[#FF8C73]">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{detailError}</span>
                </div>
              )}

              {/* Top Summary & Gauge */}
              <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
                <BentoCard className="flex flex-col justify-between md:col-span-7">
                  <div>
                    <p className="text-[11px] font-semibold tracking-wider text-zinc-500 uppercase">
                      Probabilitas Konsensus Soft-Voting
                    </p>
                    <div className="mt-3 space-y-2.5">
                      {CLASS_ORDER.map((cls) => (
                        <div key={cls} className="space-y-1">
                          <div className="flex justify-between text-xs">
                            <span className={CLASS_STYLE[cls].text}>{cls}</span>
                            <span className="font-semibold text-white">
                              {formatPercent(activeRow.probabilities[cls], 1)}
                            </span>
                          </div>
                          <div className="h-2 w-full overflow-hidden rounded-full bg-[#202028]">
                            <div
                              className={`h-full rounded-full ${CLASS_STYLE[cls].bar}`}
                              style={{
                                width: `${Math.max(activeRow.probabilities[cls] * 100, 1)}%`,
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {activeDetail && (
                    <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3">
                      {Object.entries(activeDetail.engineered_features).map(([k, val]) => {
                        const isRatio = k.endsWith("_Ratio");
                        return (
                          <div
                            key={k}
                            className="rounded-xl border border-white/[0.06] bg-[#16161C] px-3 py-2"
                          >
                            <p className="text-[10px] text-zinc-500">{formatFeatureName(k)}</p>
                            <p className="mt-0.5 text-sm font-semibold text-white">
                              {isRatio ? formatPercent(val, 1) : val.toFixed(1)}
                            </p>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </BentoCard>

                <BentoCard className="flex items-center justify-center md:col-span-5">
                  <SegmentedArcGauge
                    value={activeRow.confidence * 100}
                    label="Confidence"
                    sublabel={activeRow.consensus}
                    size={215}
                  />
                </BentoCard>
              </div>

              {/* 3 Model Comparison Cards */}
              {activeDetail && (
                <>
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                    {activeDetail.models.map((m) => {
                      const meta = MODEL_META[m.key];
                      const st = CLASS_STYLE[m.predicted_class];
                      return (
                        <BentoCard key={m.key} className="p-4">
                          <div className="flex items-center justify-between">
                            <span
                              className={`rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${meta.badgeClass}`}
                            >
                              {meta.label}
                            </span>
                            <span className="inline-flex items-center gap-1 text-[10px] text-zinc-500">
                              <Activity className="h-3 w-3" />
                              {m.latency_ms.toFixed(1)} ms
                            </span>
                          </div>
                          <div className="mt-3 flex items-baseline justify-between">
                            <span className={`text-lg font-bold ${st.text}`}>
                              {m.predicted_class}
                            </span>
                            <span className="text-xs font-semibold text-zinc-300">
                              {formatPercent(m.confidence)}
                            </span>
                          </div>
                          <div className="mt-3 space-y-2">
                            {CLASS_ORDER.map((cls) => (
                              <div key={cls} className="space-y-0.5">
                                <div className="flex justify-between text-[11px]">
                                  <span className="text-zinc-500">{cls}</span>
                                  <span className="font-medium text-zinc-300">
                                    {formatPercent(m.probabilities[cls])}
                                  </span>
                                </div>
                                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#202028]">
                                  <div
                                    className={`h-full rounded-full ${CLASS_STYLE[cls].bar}`}
                                    style={{
                                      width: `${Math.max(m.probabilities[cls] * 100, 1)}%`,
                                    }}
                                  />
                                </div>
                              </div>
                            ))}
                          </div>
                        </BentoCard>
                      );
                    })}
                  </div>

                  {/* XAI Charts */}
                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    <BentoCard>
                      <h4 className="text-sm font-semibold text-white">
                        SHAP Lokal (XGBoost → {activeDetail.xai.target_class})
                      </h4>
                      <p className="mt-0.5 text-[11px] text-zinc-500">
                        Lime mendorong ke kelas {activeDetail.xai.target_class}, coral menahan.
                      </p>
                      <div className="mt-3 h-[270px] w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart
                            data={shapChartData}
                            layout="vertical"
                            margin={{ top: 4, right: 16, left: 4, bottom: 4 }}
                          >
                            <CartesianGrid
                              strokeDasharray="3 3"
                              stroke="rgba(255,255,255,0.06)"
                              horizontal={false}
                            />
                            <XAxis type="number" tick={{ fontSize: 10.5, fill: "#71717A" }} axisLine={false} />
                            <YAxis
                              type="category"
                              dataKey="name"
                              width={116}
                              tick={{ fontSize: 10.5, fill: "#D4D4D8" }}
                              axisLine={false}
                              tickLine={false}
                            />
                            <ReferenceLine x={0} stroke="#52525B" />
                            <Tooltip
                              formatter={(val) => [Number(val).toFixed(4), "SHAP Value"]}
                              contentStyle={{
                                backgroundColor: "#18181F",
                                borderColor: "rgba(255,255,255,0.12)",
                                borderRadius: "12px",
                                color: "#F4F4F5",
                                fontSize: "12px",
                              }}
                            />
                            <Bar dataKey="value" radius={[4, 4, 4, 4]}>
                              {shapChartData.map((entry, i) => (
                                <Cell
                                  key={`bshap-${i}`}
                                  fill={entry.value >= 0 ? "#A3E635" : "#F95738"}
                                />
                              ))}
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </BentoCard>

                    <BentoCard>
                      <h4 className="text-sm font-semibold text-white">
                        TabNet Attention Mask (Lokal)
                      </h4>
                      <p className="mt-0.5 text-[11px] text-zinc-500">
                        Bobot fokus perhatian TabNet (%) pada fitur nasabah ini.
                      </p>
                      <div className="mt-3 h-[270px] w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart
                            data={attentionChartData}
                            layout="vertical"
                            margin={{ top: 4, right: 16, left: 4, bottom: 4 }}
                          >
                            <CartesianGrid
                              strokeDasharray="3 3"
                              stroke="rgba(255,255,255,0.06)"
                              horizontal={false}
                            />
                            <XAxis
                              type="number"
                              unit="%"
                              tick={{ fontSize: 10.5, fill: "#71717A" }}
                              axisLine={false}
                            />
                            <YAxis
                              type="category"
                              dataKey="name"
                              width={116}
                              tick={{ fontSize: 10.5, fill: "#D4D4D8" }}
                              axisLine={false}
                              tickLine={false}
                            />
                            <Tooltip
                              formatter={(val) => [`${Number(val).toFixed(2)}%`, "Attention"]}
                              contentStyle={{
                                backgroundColor: "#18181F",
                                borderColor: "rgba(255,255,255,0.12)",
                                borderRadius: "12px",
                                color: "#F4F4F5",
                                fontSize: "12px",
                              }}
                            />
                            <Bar dataKey="value" fill="#9366FF" radius={[0, 5, 5, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </BentoCard>
                  </div>

                  <VioletInsightsCard slides={insightSlides} className="min-h-[160px]" />
                </>
              )}

              {/* Raw 21 Input Features Grid */}
              {activeRecord && (
                <BentoCard>
                  <h4 className="mb-3 text-sm font-semibold text-white">
                    Data Input Nasabah (21 Fitur dari CSV)
                  </h4>
                  <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-4">
                    {CSV_COLUMNS.map((col) => (
                      <div
                        key={col}
                        className="rounded-xl border border-white/[0.06] bg-[#16161C] px-3 py-2"
                      >
                        <p className="truncate text-[10px] text-zinc-500">
                          {formatFeatureName(col)}
                        </p>
                        <p
                          className="mt-0.5 truncate text-xs font-medium text-zinc-100"
                          title={String(activeRecord[col])}
                        >
                          {String(activeRecord[col]).replaceAll("_", " ")}
                        </p>
                      </div>
                    ))}
                  </div>
                </BentoCard>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
