"use client";

import { useState } from "react";
import { AlertCircle, Download, FileSpreadsheet, Loader2, Play, Upload } from "lucide-react";
import { BentoCard } from "@/components/BentoWidgets";
import { CLASS_ORDER, CLASS_STYLE, CSV_COLUMNS, formatPercent } from "@/lib/constants";
import type { BatchPredictResponse, CreditClass, CustomerFeatures, PresetEntry } from "@/types/credit";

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
  const [batchResult, setBatchResult] = useState<BatchPredictResponse | null>(null);

  async function runBatch(records: CustomerFeatures[], sourceLabel: string) {
    setLoading(true);
    setError(null);
    setFileName(sourceLabel);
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
      setBatchResult(data as BatchPredictResponse);
    } catch {
      setError("Koneksi ke endpoint batch gagal. Pastikan backend FastAPI aktif.");
    } finally {
      setLoading(false);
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

  return (
    <div className="space-y-4">
      <BentoCard>
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h2 className="text-base font-semibold text-white">Unggah Dataset Batch (CSV)</h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              Prediksi hingga <strong className="text-zinc-200">50 nasabah</strong> sekaligus dan
              bandingkan konsensus MLP, TabNet, serta XGBoost.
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
            <div className="flex items-center justify-between border-b border-white/[0.06] px-5 py-4">
              <h3 className="text-sm font-semibold text-white">Hasil Prediksi Batch</h3>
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
                    <th className="px-5 py-3">Kesepakatan</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {batchResult.results.map((r) => (
                    <tr key={r.index} className="hover:bg-white/[0.02]">
                      <td className="px-5 py-3 font-medium text-zinc-500">{r.index}</td>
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
                      <td className="px-5 py-3 text-xs text-zinc-400">{r.agreement_label}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </BentoCard>
        </div>
      )}
    </div>
  );
}
