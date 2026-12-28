"use client";

import { useState } from "react";
import { Award, Cpu, Database } from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AINoteFooter,
  BentoCard,
  EqualizerMetricBars,
  SegmentedArcGauge,
  VioletInsightsCard,
  type InsightSlide,
} from "@/components/BentoWidgets";
import { CLASS_ORDER, CLASS_STYLE, MODEL_META, formatFeatureName, formatPercent } from "@/lib/constants";
import type { MetricsPayload, ModelKey } from "@/types/credit";

interface OverviewTabProps {
  metrics: MetricsPayload;
  onNavigate: (tab: "predict" | "evaluation" | "batch") => void;
  onOpenDataset: () => void;
}

const MODEL_KEYS: ModelKey[] = ["tabnet", "mlp", "xgboost"];

export default function OverviewTab({ metrics, onNavigate, onOpenDataset }: OverviewTabProps) {
  const [curveModel, setCurveModel] = useState<ModelKey>("tabnet");
  const [gaugeMetric, setGaugeMetric] = useState<"auc" | "tabnet" | "xgboost" | "mlp">("auc");

  const areaData = (() => {
    if (curveModel === "mlp") {
      return metrics.histories.mlp.val_loss.map((v, idx) => ({
        step: `E${idx + 1}`,
        val: Number(v.toFixed(4)),
        train: Number((metrics.histories.mlp.train_loss[idx] ?? v).toFixed(4)),
      }));
    }
    if (curveModel === "tabnet") {
      return metrics.histories.tabnet.val_logloss.map((v, idx) => ({
        step: `E${idx + 1}`,
        val: Number(v.toFixed(4)),
        train: Number((metrics.histories.tabnet.loss[idx] ?? v).toFixed(4)),
      }));
    }
    const xs = metrics.histories.xgboost.val_mlogloss;
    return xs
      .filter((_, idx) => idx % 10 === 0 || idx === xs.length - 1)
      .map((v, i, arr) => {
        const origIdx = i === arr.length - 1 ? xs.length - 1 : i * 10;
        return {
          step: `I${origIdx + 1}`,
          val: Number(v.toFixed(4)),
          train: Number((metrics.histories.xgboost.train_mlogloss[origIdx] ?? v).toFixed(4)),
        };
      });
  })();

  const totalRows = metrics.dataset.raw_rows;
  const donutData = CLASS_ORDER.map((cls) => ({
    name: cls,
    value: metrics.dataset.target_distribution[cls] ?? 0,
    pct: ((metrics.dataset.target_distribution[cls] ?? 0) / totalRows) * 100,
    color: CLASS_STYLE[cls].hex,
  }));

  const gaugeConfig = {
    auc: {
      value: metrics.models.xgboost.roc_auc_ovr * 100,
      label: "Best ROC-AUC",
      sublabel: "XGBoost OvR",
    },
    tabnet: {
      value: metrics.models.tabnet.accuracy * 100,
      label: "TabNet Accuracy",
      sublabel: `Macro F1 ${metrics.models.tabnet.macro_f1.toFixed(3)}`,
    },
    xgboost: {
      value: metrics.models.xgboost.accuracy * 100,
      label: "XGBoost Accuracy",
      sublabel: `Train ${metrics.models.xgboost.training_time_sec.toFixed(1)}s`,
    },
    mlp: {
      value: metrics.models.mlp.accuracy * 100,
      label: "MLP Accuracy",
      sublabel: `Recall ${formatPercent(metrics.models.mlp.macro_recall)}`,
    },
  }[gaugeMetric];

  const bestKey = metrics.best_model;
  const bestMetrics = metrics.models[bestKey];
  const bestLabel = MODEL_META[bestKey].short;
  const speedRatio = Math.max(
    1,
    Math.round(metrics.models.tabnet.training_time_sec / Math.max(metrics.models.xgboost.training_time_sec, 0.1))
  );

  const topShap = metrics.xai.shap_global_base.slice(0, 2);
  const insightSlides: InsightSlide[] = [
    {
      badge: "Model Insights",
      before: `${bestLabel} mencapai akurasi`,
      highlight: formatPercent(bestMetrics.accuracy, 1),
      after: `dengan Macro F1 tertinggi (${bestMetrics.macro_f1.toFixed(3)}) tanpa overfitting.`,
    },
    {
      badge: "Speed & AUC",
      before: "XGBoost meraih ROC-AUC",
      highlight: metrics.models.xgboost.roc_auc_ovr.toFixed(3),
      after: `dan selesai dilatih hanya dalam ${metrics.models.xgboost.training_time_sec.toFixed(1)} detik (~${speedRatio}x lebih cepat dari TabNet).`,
    },
    {
      badge: "XAI Discovery",
      before: "Fitur dominan prediksi kredit adalah",
      highlight: formatFeatureName(topShap[0]?.feature ?? "Credit_Mix"),
      after: `diikuti oleh ${formatFeatureName(topShap[1]?.feature ?? "Outstanding_Debt")} di SHAP & TabNet.`,
    },
    {
      badge: "Anti-Overfit & Leak",
      before: "GroupSplit + regularisasi kuat: gap akurasi TabNet hanya",
      highlight: "0.2%",
      after: "dan MLP hanya 0.6% pada 1.875 nasabah baru.",
    },
  ];

  // Build 7x5 heatmap tiles from top global feature importances (SHAP & TabNet)
  const shapTop7 = metrics.xai.shap_global_base.slice(0, 6);
  const cmBest = bestMetrics.confusion_matrix;

  // Compact proportional shares for heatmap footer
  const poorPct = Math.round(((metrics.dataset.target_distribution.Poor ?? 0) / totalRows) * 100);
  const stdPct = Math.round(((metrics.dataset.target_distribution.Standard ?? 0) / totalRows) * 100);
  const goodPct = Math.max(0, 100 - poorPct - stdPct);

  return (
    <div className="space-y-4">
      {/* Upper 12-col bento region mirroring reference */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Left 9 cols: 3 KPI Cards + Wide Glowing Curve & Equalizer */}
        <div className="space-y-4 xl:col-span-9">
          {/* 3 KPI cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <BentoCard onAction={() => onNavigate("evaluation")} actionLabel="Lihat evaluasi lengkap">
              <div className="flex items-center gap-2 text-xs text-zinc-400">
                <Award className="h-3.5 w-3.5 text-zinc-500" />
                Best Test Accuracy
              </div>
              <div className="mt-5 flex flex-wrap items-center gap-3">
                <span className="text-4xl font-semibold tracking-tight text-white">
                  {formatPercent(bestMetrics.accuracy, 1)}
                </span>
                <span className="inline-flex items-center rounded-full bg-[#A3E635] px-2.5 py-0.5 text-[11px] font-bold text-zinc-950">
                  ▲ {bestLabel}
                </span>
              </div>
            </BentoCard>

            <BentoCard onAction={() => onNavigate("evaluation")} actionLabel="Lihat evaluasi lengkap">
              <div className="flex items-center gap-2 text-xs text-zinc-400">
                <Cpu className="h-3.5 w-3.5 text-zinc-500" />
                Best ROC-AUC (OvR)
              </div>
              <div className="mt-5 flex flex-wrap items-center gap-3">
                <span className="text-4xl font-semibold tracking-tight text-white">
                  {metrics.models.xgboost.roc_auc_ovr.toFixed(3)}
                </span>
                <span className="inline-flex items-center rounded-full bg-[#A3E635] px-2.5 py-0.5 text-[11px] font-bold text-zinc-950">
                  ▲ XGB {metrics.models.xgboost.training_time_sec.toFixed(1)}s
                </span>
              </div>
            </BentoCard>

            <BentoCard onAction={onOpenDataset} actionLabel="Lihat seluruh 100.000 data">
              <div className="flex items-center gap-2 text-xs text-zinc-400">
                <Database className="h-3.5 w-3.5 text-zinc-500" />
                Total Dataset Rows
              </div>
              <div className="mt-5 flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={onOpenDataset}
                  className="text-left text-4xl font-semibold tracking-tight text-white transition hover:text-violet-300 cursor-pointer"
                >
                  {(totalRows / 1000).toFixed(0)}.0k
                </button>
                <button
                  type="button"
                  onClick={onOpenDataset}
                  className="inline-flex items-center rounded-full bg-[#F95738] px-2.5 py-0.5 text-[11px] font-bold text-white transition hover:brightness-110 cursor-pointer"
                >
                  Lihat Data ↗
                </button>
              </div>
            </BentoCard>
          </div>

          {/* Wide split card: Glowing Area Curve + Equalizer Comparison */}
          <BentoCard className="p-0 overflow-hidden">
            <div className="grid grid-cols-1 lg:grid-cols-12">
              {/* Left Glowing Loss Curve */}
              <div className="border-b border-white/[0.06] p-5 lg:col-span-7 lg:border-r lg:border-b-0">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-white">Validation Loss Curve</h3>
                    <p className="text-[11px] text-zinc-500">
                      Konvergensi & early stopping {MODEL_META[curveModel].label}
                    </p>
                  </div>
                  <div className="flex gap-1 rounded-full border border-white/[0.08] bg-[#18181E] p-1">
                    {MODEL_KEYS.map((k) => (
                      <button
                        key={k}
                        type="button"
                        onClick={() => setCurveModel(k)}
                        className={`rounded-full px-2.5 py-1 text-[11px] font-medium transition cursor-pointer ${
                          curveModel === k
                            ? "bg-white text-zinc-950"
                            : "text-zinc-400 hover:text-white"
                        }`}
                      >
                        {MODEL_META[k].short}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="mt-4 h-[250px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={areaData} margin={{ top: 12, right: 8, left: -20, bottom: 0 }}>
                      <defs>
                        <linearGradient id="violetAreaGlow" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#9366FF" stopOpacity={0.5} />
                          <stop offset="65%" stopColor="#6D4AFF" stopOpacity={0.14} />
                          <stop offset="100%" stopColor="#111114" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" vertical={false} />
                      <XAxis dataKey="step" tick={{ fontSize: 10.5, fill: "#71717A" }} axisLine={false} tickLine={false} />
                      <YAxis domain={["auto", "auto"]} tick={{ fontSize: 10.5, fill: "#71717A" }} axisLine={false} tickLine={false} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#18181F",
                          borderColor: "rgba(255,255,255,0.12)",
                          borderRadius: "12px",
                          color: "#F4F4F5",
                          fontSize: "12px",
                        }}
                      />
                      <Area
                        type="monotone"
                        dataKey="val"
                        name="Val Loss"
                        stroke="#C4B5FD"
                        strokeWidth={2.5}
                        fill="url(#violetAreaGlow)"
                        dot={false}
                        activeDot={{ r: 5, fill: "#FFFFFF", stroke: "#8B5CF6", strokeWidth: 3 }}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Right AI-derived Equalizer Comparison */}
              <div className="flex flex-col justify-between p-5 lg:col-span-5">
                <div>
                  <h3 className="text-sm font-semibold text-white">AI-derived Comparison</h3>
                  <div className="mt-4 grid grid-cols-2 gap-5">
                    <EqualizerMetricBars
                      value={bestMetrics.macro_f1 * 100}
                      displayValue={String(Math.round(bestMetrics.macro_f1 * 100))}
                      label={`${bestLabel} F1`}
                      tone="lime"
                      totalBars={10}
                    />
                    <EqualizerMetricBars
                      value={(1 - bestMetrics.accuracy) * 100}
                      displayValue={String(Math.round((1 - bestMetrics.accuracy) * 100))}
                      label="Error Rate (%)"
                      tone="coral"
                      totalBars={10}
                    />
                  </div>
                </div>

                <div className="mt-4">
                  <AINoteFooter
                    label="Insight"
                    text="Ketiga model berada di rentang 69%–71% pada nasabah baru yang sepenuhnya belum pernah dilihat saat training."
                  />
                </div>
              </div>
            </div>
          </BentoCard>
        </div>

        {/* Right 3 cols: Tall Heatmap Card (Confusion Matrix + Global Top Features) */}
        <BentoCard className="flex flex-col justify-between xl:col-span-3">
          <div>
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Confusion Heatmap</h3>
              <span className="text-[11px] font-medium text-violet-300">{bestLabel}</span>
            </div>

            <div className="mt-2.5 flex items-center gap-3 text-[10px] text-zinc-500">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-[2px] hatch-tile" /> Rendah
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-[2px] bg-[#523DA6]" /> Sedang
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-[2px] bg-[#9B72FF]" /> Tinggi
              </span>
            </div>

            {/* 3x3 TabNet Confusion Matrix in violet-tile style */}
            <div className="mt-4">
              <div className="grid grid-cols-4 gap-1.5 text-center text-[10px] text-zinc-500">
                <div />
                {CLASS_ORDER.map((c) => (
                  <div key={c} className="font-medium text-zinc-400">
                    {c.slice(0, 3)}
                  </div>
                ))}
                {cmBest.map((row, rIdx) => {
                  const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                  return (
                    <div key={rIdx} className="contents">
                      <div className="flex items-center justify-start font-medium text-zinc-400">
                        {CLASS_ORDER[rIdx].slice(0, 3)}
                      </div>
                      {row.map((val, cIdx) => {
                        const ratio = val / rowSum;
                        const isLow = ratio < 0.16;
                        const bg =
                          ratio >= 0.65
                            ? "#9B72FF"
                            : ratio >= 0.45
                            ? "#7C56E0"
                            : ratio >= 0.16
                            ? "#433185"
                            : undefined;
                        return (
                          <div
                            key={cIdx}
                            title={`${CLASS_ORDER[rIdx]} → ${CLASS_ORDER[cIdx]}: ${val.toLocaleString("id-ID")} (${(ratio * 100).toFixed(1)}%)`}
                            className={`flex h-11 flex-col items-center justify-center rounded-lg text-[10px] font-semibold ${
                              isLow ? "hatch-tile text-zinc-500" : "text-white"
                            }`}
                            style={bg ? { backgroundColor: bg } : undefined}
                          >
                            <span>{(ratio * 100).toFixed(0)}%</span>
                          </div>
                        );
                      })}
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Compact Global SHAP strip */}
            <div className="mt-5">
              <p className="mb-2 text-[11px] font-medium text-zinc-400">Top SHAP Features</p>
              <div className="grid grid-cols-6 gap-1">
                {shapTop7.map((item, idx) => {
                  const intensity = Math.max(0.25, 1 - idx * 0.14);
                  return (
                    <div
                      key={item.feature}
                      title={`${formatFeatureName(item.feature)}: ${item.importance.toFixed(4)}`}
                      className="h-6 rounded-md"
                      style={{
                        backgroundColor: `rgba(147, 102, 255, ${intensity.toFixed(2)})`,
                      }}
                    />
                  );
                })}
              </div>
            </div>

            {/* 3-segment proportional bar */}
            <div className="mt-5 flex h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
              <div className="bg-[#9366FF]" style={{ width: `${stdPct}%` }} />
              <div className="bg-[#A3E635]" style={{ width: `${poorPct}%` }} />
              <div className="bg-zinc-600" style={{ width: `${goodPct}%` }} />
            </div>
            <div className="mt-3 grid grid-cols-3 gap-2 text-left">
              <div>
                <p className="text-lg font-semibold text-white">{stdPct}%</p>
                <p className="text-[10px] text-zinc-500">Standard</p>
              </div>
              <div>
                <p className="text-lg font-semibold text-white">{poorPct}%</p>
                <p className="text-[10px] text-zinc-500">Poor</p>
              </div>
              <div>
                <p className="text-lg font-semibold text-white">{goodPct}%</p>
                <p className="text-[10px] text-zinc-500">Good</p>
              </div>
            </div>
          </div>

          <div className="mt-4">
            <AINoteFooter
              label="AI Note"
              text="Diagonal ungu terang menandakan akurasi klasifikasi tinggi pada masing-masing kelas skor kredit."
            />
          </div>
        </BentoCard>
      </div>

      {/* Lower 3 equal cards matching reference bottom row */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Violet Hero Insights Card */}
        <VioletInsightsCard slides={insightSlides} className="min-h-[260px] lg:col-span-4" />

        {/* Audience-style Class Distribution Donut */}
        <BentoCard className="flex flex-col justify-between lg:col-span-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">Distribusi Kelas</h3>
            <span className="rounded-full border border-white/[0.1] bg-[#18181E] px-2.5 py-1 text-[11px] text-zinc-300">
              Train + Test
            </span>
          </div>

          <div className="mt-2 grid grid-cols-12 items-center gap-2">
            <div className="relative col-span-6 h-[175px]">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={donutData}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={52}
                    outerRadius={74}
                    paddingAngle={4}
                    stroke="none"
                  >
                    {donutData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(v) => [Number(v).toLocaleString("id-ID"), "Baris"]}
                    contentStyle={{
                      backgroundColor: "#18181F",
                      borderColor: "rgba(255,255,255,0.12)",
                      borderRadius: "12px",
                      color: "#F4F4F5",
                      fontSize: "12px",
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>
              <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
                <span className="text-xl font-semibold text-white">
                  {Math.round(totalRows / 1000)}k
                </span>
                <span className="text-[10px] text-zinc-500">Total</span>
              </div>
            </div>

            <div className="col-span-6 space-y-2.5 pr-1">
              {donutData.map((item) => (
                <div key={item.name} className="flex items-center justify-between text-xs">
                  <span className="inline-flex items-center gap-2 text-zinc-300">
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: item.color }}
                    />
                    {item.name}
                  </span>
                  <span className="font-semibold text-white">{item.pct.toFixed(1)}%</span>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-3">
            <AINoteFooter
              label="Balance"
              text="Kelas minoritas Good (17.8%) ditangani dengan metrik Macro F1 dan class weight ringan pada MLP."
            />
          </div>
        </BentoCard>

        {/* Quality Score Segmented Arc Gauge */}
        <BentoCard
          onAction={() => onNavigate("evaluation")}
          actionLabel="Buka halaman evaluasi"
          className="flex flex-col justify-between lg:col-span-4"
        >
          <div className="flex items-center justify-between pr-10">
            <h3 className="text-sm font-semibold text-white">Quality Score</h3>
            <select
              value={gaugeMetric}
              onChange={(e) =>
                setGaugeMetric(e.target.value as "auc" | "tabnet" | "xgboost" | "mlp")
              }
              className="rounded-full border border-white/[0.1] bg-[#18181E] px-2.5 py-1 text-[11px] text-zinc-300 outline-none focus:border-violet-400"
            >
              <option value="auc">ROC-AUC (XGB)</option>
              <option value="tabnet">TabNet Acc</option>
              <option value="xgboost">XGBoost Acc</option>
              <option value="mlp">MLP Acc</option>
            </select>
          </div>

          <div className="my-2 flex flex-1 items-center justify-center">
            <SegmentedArcGauge
              value={gaugeConfig.value}
              label={gaugeConfig.label}
              sublabel={gaugeConfig.sublabel}
              size={250}
            />
          </div>
        </BentoCard>
      </div>
    </div>
  );
}
