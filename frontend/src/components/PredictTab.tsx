"use client";

import { useState } from "react";
import {
  Activity,
  AlertCircle,
  Brain,
  CheckCircle2,
  Loader2,
  RotateCcw,
  ShieldAlert,
  Sparkles,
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
  DEFAULT_FEATURES,
  MODEL_META,
  PAYMENT_BEHAVIOUR_LABELS,
  formatFeatureName,
  formatPercent,
} from "@/lib/constants";
import type {
  CreditClass,
  CustomerFeatures,
  PredictResponse,
  PresetEntry,
} from "@/types/credit";

interface PredictTabProps {
  presets: Record<CreditClass, PresetEntry> | null;
  categoriesMap: Record<string, string[]>;
  backendOnline: boolean;
}

interface NumericFieldSpec {
  key: keyof CustomerFeatures;
  label: string;
  hint: string;
  min: number;
  max: number;
  step: number | "any";
}

const NUMERIC_GROUPS: { title: string; subtitle: string; fields: NumericFieldSpec[] }[] = [
  {
    title: "Profil Nasabah",
    subtitle: "Usia dan lama histori kredit",
    fields: [
      { key: "Age", label: "Usia (Tahun)", hint: "14–100", min: 14, max: 100, step: 1 },
      {
        key: "Credit_History_Months",
        label: "Riwayat Kredit (bln)",
        hint: "0–600",
        min: 0,
        max: 600,
        step: 1,
      },
    ],
  },
  {
    title: "Pendapatan & Arus Kas",
    subtitle: "Penghasilan, investasi, dan saldo (USD)",
    fields: [
      { key: "Annual_Income", label: "Pendapatan Tahunan", hint: "USD/thn", min: 1000, max: 500000, step: "any" },
      { key: "Monthly_Inhand_Salary", label: "Gaji Bersih/bln", hint: "USD", min: 100, max: 50000, step: "any" },
      { key: "Total_EMI_per_month", label: "Cicilan EMI/bln", hint: "USD", min: 0, max: 5000, step: "any" },
      { key: "Amount_invested_monthly", label: "Investasi/bln", hint: "USD", min: 0, max: 5000, step: "any" },
      { key: "Monthly_Balance", label: "Saldo Bulanan", hint: "USD", min: -10000, max: 100000, step: "any" },
    ],
  },
  {
    title: "Akun & Portofolio Kredit",
    subtitle: "Produk bank, bunga, dan beban utang",
    fields: [
      { key: "Num_Bank_Accounts", label: "Rekening Bank", hint: "0–15", min: 0, max: 15, step: 1 },
      { key: "Num_Credit_Card", label: "Kartu Kredit", hint: "0–15", min: 0, max: 15, step: 1 },
      { key: "Interest_Rate", label: "Suku Bunga (%)", hint: "1–40%", min: 1, max: 40, step: "any" },
      { key: "Num_of_Loan", label: "Pinjaman Aktif", hint: "0–15", min: 0, max: 15, step: 1 },
      { key: "Outstanding_Debt", label: "Sisa Utang", hint: "USD", min: 0, max: 10000, step: "any" },
      { key: "Credit_Utilization_Ratio", label: "Pemakaian Kredit (%)", hint: "0–100%", min: 0, max: 100, step: "any" },
    ],
  },
  {
    title: "Riwayat & Kedisiplinan Bayar",
    subtitle: "Keterlambatan, limit, dan inquiry",
    fields: [
      { key: "Delay_from_due_date", label: "Telat Bayar (hari)", hint: "0–70", min: 0, max: 70, step: 1 },
      { key: "Num_of_Delayed_Payment", label: "Frekuensi Telat", hint: "0–35", min: 0, max: 35, step: 1 },
      { key: "Changed_Credit_Limit", label: "Ubah Limit (%)", hint: "-10–40", min: -10, max: 40, step: "any" },
      { key: "Num_Credit_Inquiries", label: "Cek Kredit", hint: "0–25", min: 0, max: 25, step: 1 },
    ],
  },
];

const INPUT_CLASS =
  "w-full rounded-xl border border-white/[0.08] bg-[#18181F] px-3 py-2 text-sm text-zinc-100 outline-none transition placeholder:text-zinc-600 focus:border-violet-500/70 focus:ring-2 focus:ring-violet-500/20";

export default function PredictTab({
  presets,
  categoriesMap,
  backendOnline,
}: PredictTabProps) {
  const [form, setForm] = useState<CustomerFeatures>(DEFAULT_FEATURES);
  const [activePreset, setActivePreset] = useState<CreditClass | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);

  const occupations = categoriesMap.Occupation ?? ["Engineer", "Doctor", "Manager", "Scientist"];
  const creditMixOptions: Array<"Bad" | "Standard" | "Good"> = ["Bad", "Standard", "Good"];
  const paymentMinOptions: Array<"NM" | "No" | "Yes"> = ["No", "Yes", "NM"];
  const behaviourOptions =
    categoriesMap.Payment_Behaviour ?? Object.keys(PAYMENT_BEHAVIOUR_LABELS);

  function handleNumericChange(key: keyof CustomerFeatures, value: string) {
    const parsed = Number(value);
    setActivePreset(null);
    setForm((prev) => ({
      ...prev,
      [key]: Number.isFinite(parsed) ? parsed : 0,
    }));
  }

  function applyPreset(cls: CreditClass) {
    if (!presets?.[cls]) return;
    setForm({ ...presets[cls].features });
    setActivePreset(cls);
    setError(null);
  }

  function handleReset() {
    setForm(DEFAULT_FEATURES);
    setActivePreset(null);
    setError(null);
    setResult(null);
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data?.error ?? "Gagal memproses prediksi.");
        return;
      }
      setResult(data as PredictResponse);
    } catch {
      setError("Koneksi ke API prediksi gagal. Pastikan backend FastAPI aktif.");
    } finally {
      setLoading(false);
    }
  }

  const shapChartData =
    result?.xai.shap_top_features.map((item) => ({
      name: formatFeatureName(item.feature),
      value: item.shap_value,
    })) ?? [];

  const attentionChartData =
    result?.xai.tabnet_attention.map((item) => ({
      name: formatFeatureName(item.feature),
      value: Number((item.attention_weight * 100).toFixed(2)),
    })) ?? [];

  const insightSlides: InsightSlide[] = result
    ? result.insights.map((raw, i) => ({
        badge: i === 0 ? "Konsensus AI" : `Analisis #${i}`,
        before: raw.replaceAll("**", ""),
      }))
    : [];

  return (
    <div className="space-y-4">
      {/* Preset Bar */}
      <BentoCard className="p-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <p className="text-sm font-semibold text-white">Preset Cepat dari Test Set Nyata</p>
            <p className="text-xs text-zinc-500">
              Muat profil nasabah nyata untuk demonstrasi langsung 3 model + XAI lokal.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {CLASS_ORDER.map((cls) => {
              const st = CLASS_STYLE[cls];
              const isSelected = activePreset === cls;
              return (
                <button
                  key={cls}
                  type="button"
                  onClick={() => applyPreset(cls)}
                  disabled={!presets?.[cls]}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-2 text-xs font-semibold transition cursor-pointer disabled:opacity-50 ${
                    isSelected
                      ? `${st.bg} ${st.border} ${st.text} ring-1 ring-white/20`
                      : "border-white/[0.1] bg-[#18181F] text-zinc-300 hover:bg-white/[0.08]"
                  }`}
                >
                  <span className={`h-2 w-2 rounded-full ${st.bar}`} />
                  Preset {cls}
                </button>
              );
            })}
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.1] bg-[#18181F] px-3 py-2 text-xs font-medium text-zinc-400 transition hover:text-white cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          </div>
        </div>
        {!backendOnline && (
          <div className="mt-3 flex items-start gap-2.5 rounded-xl border border-amber-400/25 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-200">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              Backend FastAPI sedang offline. Prediksi real-time memerlukan server FastAPI aktif di{" "}
              <code className="rounded bg-black/30 px-1">ML_API_URL</code>.
            </span>
          </div>
        )}
      </BentoCard>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Form Column */}
        <form onSubmit={handleSubmit} className="space-y-4 xl:col-span-5">
          {NUMERIC_GROUPS.map((group) => (
            <BentoCard key={group.title}>
              <div className="mb-3">
                <h3 className="text-sm font-semibold text-white">{group.title}</h3>
                <p className="text-[11px] text-zinc-500">{group.subtitle}</p>
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {group.fields.map((field) => (
                  <label key={field.key} className="block space-y-1">
                    <span className="flex items-center justify-between text-[11px] font-medium text-zinc-400">
                      <span>{field.label}</span>
                      <span className="text-[10px] text-zinc-600">{field.hint}</span>
                    </span>
                    <input
                      type="number"
                      min={field.min}
                      max={field.max}
                      step={field.step}
                      required
                      value={form[field.key] as number}
                      onChange={(e) => handleNumericChange(field.key, e.target.value)}
                      className={INPUT_CLASS}
                    />
                  </label>
                ))}
              </div>
            </BentoCard>
          ))}

          {/* Categorical Inputs */}
          <BentoCard>
            <div className="mb-3">
              <h3 className="text-sm font-semibold text-white">Kategori & Perilaku Kredit</h3>
              <p className="text-[11px] text-zinc-500">
                Fitur kategorikal paling berpengaruh pada SHAP & TabNet
              </p>
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="block space-y-1">
                <span className="text-[11px] font-medium text-zinc-400">Credit Mix</span>
                <select
                  value={form.Credit_Mix}
                  onChange={(e) => {
                    setActivePreset(null);
                    setForm((p) => ({
                      ...p,
                      Credit_Mix: e.target.value as CustomerFeatures["Credit_Mix"],
                    }));
                  }}
                  className={INPUT_CLASS}
                >
                  {creditMixOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1">
                <span className="text-[11px] font-medium text-zinc-400">Bayar Minimum</span>
                <select
                  value={form.Payment_of_Min_Amount}
                  onChange={(e) => {
                    setActivePreset(null);
                    setForm((p) => ({
                      ...p,
                      Payment_of_Min_Amount: e.target
                        .value as CustomerFeatures["Payment_of_Min_Amount"],
                    }));
                  }}
                  className={INPUT_CLASS}
                >
                  {paymentMinOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt === "NM" ? "NM (Tidak Disebutkan)" : opt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1">
                <span className="text-[11px] font-medium text-zinc-400">Pekerjaan</span>
                <select
                  value={form.Occupation}
                  onChange={(e) => {
                    setActivePreset(null);
                    setForm((p) => ({ ...p, Occupation: e.target.value }));
                  }}
                  className={INPUT_CLASS}
                >
                  {occupations.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt.replaceAll("_", " ")}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1">
                <span className="text-[11px] font-medium text-zinc-400">Perilaku Bayar</span>
                <select
                  value={form.Payment_Behaviour}
                  onChange={(e) => {
                    setActivePreset(null);
                    setForm((p) => ({ ...p, Payment_Behaviour: e.target.value }));
                  }}
                  className={INPUT_CLASS}
                >
                  {behaviourOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {PAYMENT_BEHAVIOUR_LABELS[opt] ?? opt.replaceAll("_", " ")}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </BentoCard>

          <button
            type="submit"
            disabled={loading}
            className="violet-btn flex w-full items-center justify-center gap-2 rounded-full px-5 py-3.5 text-sm font-semibold text-white transition disabled:opacity-60 cursor-pointer"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Menjalankan 3 Model & XAI...
              </>
            ) : (
              <>
                <Sparkles className="h-4 w-4" />
                Analisis Skor Kredit (3 Model + XAI)
              </>
            )}
          </button>

          {error && (
            <div className="flex items-start gap-2 rounded-xl border border-[#F95738]/30 bg-[#F95738]/12 px-4 py-3 text-xs text-[#FF8C73]">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}
        </form>

        {/* Results Column */}
        <div className="space-y-4 xl:col-span-7">
          {!result ? (
            <BentoCard className="flex min-h-[540px] flex-col items-center justify-center border-dashed border-white/[0.12] p-10 text-center">
              <div className="flex h-16 w-16 items-center justify-center rounded-2xl border border-violet-500/30 bg-violet-500/15 text-violet-300">
                <Brain className="h-8 w-8" />
              </div>
              <h3 className="mt-4 text-base font-semibold text-white">Siap Menganalisis Nasabah</h3>
              <p className="mt-1.5 max-w-md text-sm text-zinc-400">
                Pilih salah satu tombol <strong className="text-zinc-200">Preset</strong> di atas
                atau sesuaikan fitur finansial, lalu tekan{" "}
                <strong className="text-violet-300">Analisis Skor Kredit</strong> untuk melihat
                konsensus, gauge keyakinan, serta penjelasan SHAP & TabNet.
              </p>
            </BentoCard>
          ) : (
            <>
              {/* Top Consensus + Arc Gauge Row */}
              <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
                <BentoCard className="flex flex-col justify-between md:col-span-7">
                  <div>
                    <p className="text-[11px] font-semibold tracking-wider text-zinc-500 uppercase">
                      Konsensus Soft-Voting (3 Model)
                    </p>
                    <div className="mt-3 flex flex-wrap items-center gap-2.5">
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1 text-sm font-bold ${
                          CLASS_STYLE[result.consensus.predicted_class].bg
                        } ${CLASS_STYLE[result.consensus.predicted_class].border} ${
                          CLASS_STYLE[result.consensus.predicted_class].text
                        }`}
                      >
                        <CheckCircle2 className="h-4 w-4" />
                        {CLASS_STYLE[result.consensus.predicted_class].labelId}
                      </span>
                      <span className="rounded-full border border-white/[0.1] bg-[#18181F] px-3 py-1 text-xs font-medium text-zinc-300">
                        {result.consensus.agreement_label}
                      </span>
                    </div>
                  </div>

                  {/* 6 Engineered Financial Ratios */}
                  <div className="mt-5 grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                    {Object.entries(result.engineered_features).map(([k, val]) => {
                      const isRatio = k.endsWith("_Ratio");
                      return (
                        <div
                          key={k}
                          className="rounded-xl border border-white/[0.06] bg-[#16161C] px-3 py-2"
                        >
                          <p className="text-[10px] font-medium text-zinc-500">
                            {formatFeatureName(k)}
                          </p>
                          <p className="mt-0.5 text-sm font-semibold text-white">
                            {isRatio ? formatPercent(val, 1) : val.toFixed(1)}
                          </p>
                        </div>
                      );
                    })}
                  </div>
                </BentoCard>

                <BentoCard className="flex items-center justify-center md:col-span-5">
                  <SegmentedArcGauge
                    value={result.consensus.confidence * 100}
                    label="Confidence"
                    sublabel={result.consensus.predicted_class}
                    size={215}
                  />
                </BentoCard>
              </div>

              {/* 3 Model Side-by-Side Cards */}
              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                {result.models.map((m) => {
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
                        <span className={`text-lg font-bold ${st.text}`}>{m.predicted_class}</span>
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

              {/* Local XAI Charts */}
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <BentoCard>
                  <h3 className="text-sm font-semibold text-white">
                    SHAP Lokal (XGBoost → {result.xai.target_class})
                  </h3>
                  <p className="mt-0.5 text-[11px] text-zinc-500">
                    Lime mendorong ke kelas {result.xai.target_class}, coral menahan.
                  </p>
                  <div className="mt-3 h-[300px] w-full">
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
                          {shapChartData.map((entry, index) => (
                            <Cell
                              key={`shap-${index}`}
                              fill={entry.value >= 0 ? "#A3E635" : "#F95738"}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </BentoCard>

                <BentoCard>
                  <h3 className="text-sm font-semibold text-white">
                    TabNet Attention Mask (Lokal)
                  </h3>
                  <p className="mt-0.5 text-[11px] text-zinc-500">
                    Bobot fokus perhatian TabNet (%) pada fitur nasabah ini.
                  </p>
                  <div className="mt-3 h-[300px] w-full">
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

              {/* Radiant Violet Insights Carousel for this Customer */}
              <VioletInsightsCard slides={insightSlides} className="min-h-[180px]" />
            </>
          )}
        </div>
      </div>
    </div>
  );
}
