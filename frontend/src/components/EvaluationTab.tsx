"use client";

import { useState } from "react";
import { Award, Clock, Gauge, Zap } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BentoCard } from "@/components/BentoWidgets";
import { CLASS_ORDER, MODEL_META, formatFeatureName, formatPercent } from "@/lib/constants";
import type { MetricsPayload, ModelKey } from "@/types/credit";

interface EvaluationTabProps {
  metrics: MetricsPayload;
}

const MODEL_KEYS: ModelKey[] = ["mlp", "tabnet", "xgboost"];

export default function EvaluationTab({ metrics }: EvaluationTabProps) {
  const [curveModel, setCurveModel] = useState<ModelKey>("tabnet");

  const comparisonData = [
    {
      metric: "Accuracy",
      MLP: Number((metrics.models.mlp.accuracy * 100).toFixed(2)),
      TabNet: Number((metrics.models.tabnet.accuracy * 100).toFixed(2)),
      XGBoost: Number((metrics.models.xgboost.accuracy * 100).toFixed(2)),
    },
    {
      metric: "Macro F1",
      MLP: Number((metrics.models.mlp.macro_f1 * 100).toFixed(2)),
      TabNet: Number((metrics.models.tabnet.macro_f1 * 100).toFixed(2)),
      XGBoost: Number((metrics.models.xgboost.macro_f1 * 100).toFixed(2)),
    },
    {
      metric: "Weighted F1",
      MLP: Number((metrics.models.mlp.weighted_f1 * 100).toFixed(2)),
      TabNet: Number((metrics.models.tabnet.weighted_f1 * 100).toFixed(2)),
      XGBoost: Number((metrics.models.xgboost.weighted_f1 * 100).toFixed(2)),
    },
    {
      metric: "ROC-AUC",
      MLP: Number((metrics.models.mlp.roc_auc_ovr * 100).toFixed(2)),
      TabNet: Number((metrics.models.tabnet.roc_auc_ovr * 100).toFixed(2)),
      XGBoost: Number((metrics.models.xgboost.roc_auc_ovr * 100).toFixed(2)),
    },
  ];

  const learningCurveData = (() => {
    if (curveModel === "mlp") {
      return metrics.histories.mlp.train_loss.map((v, idx) => ({
        step: idx + 1,
        train: Number(v.toFixed(4)),
        val: Number((metrics.histories.mlp.val_loss[idx] ?? v).toFixed(4)),
      }));
    }
    if (curveModel === "tabnet") {
      return metrics.histories.tabnet.loss.map((v, idx) => ({
        step: idx + 1,
        train: Number(v.toFixed(4)),
        val: Number((metrics.histories.tabnet.val_logloss[idx] ?? v).toFixed(4)),
      }));
    }
    return metrics.histories.xgboost.train_mlogloss
      .filter((_, idx) => idx % 5 === 0 || idx === metrics.histories.xgboost.train_mlogloss.length - 1)
      .map((v, i, arr) => {
        const origIdx = i === arr.length - 1 ? metrics.histories.xgboost.train_mlogloss.length - 1 : i * 5;
        return {
          step: origIdx + 1,
          train: Number(v.toFixed(4)),
          val: Number((metrics.histories.xgboost.val_mlogloss[origIdx] ?? v).toFixed(4)),
        };
      });
  })();

  const shapGlobal = metrics.xai.shap_global_base.slice(0, 12).map((d) => ({
    name: formatFeatureName(d.feature),
    value: Number(d.importance.toFixed(4)),
  }));

  const tabnetGlobal = metrics.xai.tabnet_global_base.slice(0, 12).map((d) => ({
    name: formatFeatureName(d.feature),
    value: Number((d.importance * 100).toFixed(2)),
  }));

  return (
    <div className="space-y-4">
      {/* KPI Highlights */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <BentoCard>
          <div className="flex items-center justify-between text-xs text-lime-300">
            <span className="font-semibold uppercase tracking-wider">Best Overall</span>
            <Award className="h-4 w-4" />
          </div>
          <p className="mt-3 text-3xl font-semibold text-white">
            {MODEL_META[metrics.best_model].short}
          </p>
          <p className="mt-1 text-xs text-zinc-400">
            Acc {formatPercent(metrics.models[metrics.best_model].accuracy, 2)} · F1{" "}
            {metrics.models[metrics.best_model].macro_f1.toFixed(4)}
          </p>
        </BentoCard>

        <BentoCard>
          <div className="flex items-center justify-between text-xs text-violet-300">
            <span className="font-semibold uppercase tracking-wider">Best ROC-AUC</span>
            <Gauge className="h-4 w-4" />
          </div>
          <p className="mt-3 text-3xl font-semibold text-white">XGBoost</p>
          <p className="mt-1 text-xs text-zinc-400">
            AUC {metrics.models.xgboost.roc_auc_ovr.toFixed(4)} · Train{" "}
            {metrics.models.xgboost.training_time_sec.toFixed(1)}s
          </p>
        </BentoCard>

        <BentoCard>
          <div className="flex items-center justify-between text-xs text-sky-300">
            <span className="font-semibold uppercase tracking-wider">Best Recall</span>
            <Zap className="h-4 w-4" />
          </div>
          <p className="mt-3 text-3xl font-semibold text-white">MLP</p>
          <p className="mt-1 text-xs text-zinc-400">
            Recall {formatPercent(metrics.models.mlp.macro_recall, 2)} · Inf{" "}
            {metrics.models.mlp.inference_time_ms.toFixed(3)} ms
          </p>
        </BentoCard>

        <BentoCard>
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span className="font-semibold uppercase tracking-wider">Test Set</span>
            <Clock className="h-4 w-4" />
          </div>
          <p className="mt-3 text-3xl font-semibold text-white">
            {metrics.dataset.split_sizes.test.toLocaleString("id-ID")}
          </p>
          <p className="mt-1 text-xs text-zinc-400">
            {metrics.dataset.split_customers.test.toLocaleString("id-ID")} nasabah baru (0% leakage)
          </p>
        </BentoCard>
      </div>

      {/* Grouped Bar + Learning Curve */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <BentoCard>
          <h3 className="text-sm font-semibold text-white">
            Perbandingan Metrik Evaluasi (Test Set)
          </h3>
          <p className="mt-0.5 text-[11px] text-zinc-500">
            Evaluasi bebas kebocoran data menggunakan GroupShuffleSplit per Customer_ID.
          </p>
          <div className="mt-4 h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData} margin={{ top: 10, right: 12, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" vertical={false} />
                <XAxis dataKey="metric" tick={{ fontSize: 11, fill: "#A1A1AA" }} axisLine={false} tickLine={false} />
                <YAxis domain={[55, 95]} unit="%" tick={{ fontSize: 10.5, fill: "#71717A" }} axisLine={false} tickLine={false} />
                <Tooltip
                  formatter={(v) => [`${Number(v).toFixed(2)}%`]}
                  contentStyle={{
                    backgroundColor: "#18181F",
                    borderColor: "rgba(255,255,255,0.12)",
                    borderRadius: "12px",
                    color: "#F4F4F5",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="MLP" fill="#60A5FA" radius={[4, 4, 0, 0]} />
                <Bar dataKey="TabNet" fill="#9366FF" radius={[4, 4, 0, 0]} />
                <Bar dataKey="XGBoost" fill="#A3E635" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </BentoCard>

        <BentoCard>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-white">Train vs Validation Loss</h3>
              <p className="mt-0.5 text-[11px] text-zinc-500">
                Pantau konvergensi & early stopping tiap model.
              </p>
            </div>
            <div className="flex gap-1 rounded-full border border-white/[0.08] bg-[#18181F] p-1">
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
          <div className="mt-4 h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={learningCurveData} margin={{ top: 10, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="step" tick={{ fontSize: 10.5, fill: "#71717A" }} axisLine={false} />
                <YAxis tick={{ fontSize: 10.5, fill: "#71717A" }} axisLine={false} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#18181F",
                    borderColor: "rgba(255,255,255,0.12)",
                    borderRadius: "12px",
                    color: "#F4F4F5",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Line
                  type="monotone"
                  dataKey="train"
                  name="Train Loss"
                  stroke={MODEL_META[curveModel].color}
                  strokeWidth={2.4}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="val"
                  name="Val Loss"
                  stroke="#F95738"
                  strokeWidth={2.4}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </BentoCard>
      </div>

      {/* Metrics Comparison Table */}
      <BentoCard className="overflow-hidden p-0">
        <div className="border-b border-white/[0.06] px-5 py-4">
          <h3 className="text-sm font-semibold text-white">
            Ringkasan Metrik Lengkap & Efisiensi Komputasi
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-[#16161C] text-[11px] font-semibold text-zinc-500 uppercase">
              <tr>
                <th className="px-5 py-3">Model</th>
                <th className="px-4 py-3 text-right">Accuracy</th>
                <th className="px-4 py-3 text-right">Macro F1</th>
                <th className="px-4 py-3 text-right">Weighted F1</th>
                <th className="px-4 py-3 text-right">Macro Prec</th>
                <th className="px-4 py-3 text-right">Macro Rec</th>
                <th className="px-4 py-3 text-right">ROC-AUC</th>
                <th className="px-4 py-3 text-right">Train (s)</th>
                <th className="px-5 py-3 text-right">Inf (ms)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05] text-zinc-300">
              {MODEL_KEYS.map((k) => {
                const m = metrics.models[k];
                const isBest = metrics.best_model === k;
                return (
                  <tr key={k} className="hover:bg-white/[0.02]">
                    <td className="px-5 py-3.5 font-semibold text-white">
                      <span className="inline-flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: MODEL_META[k].color }}
                        />
                        {MODEL_META[k].label}
                        {isBest && (
                          <span className="rounded-full bg-[#A3E635] px-2 py-0.5 text-[10px] font-bold text-zinc-950">
                            BEST F1
                          </span>
                        )}
                      </span>
                    </td>
                    <td className="px-4 py-3.5 text-right font-medium text-white">
                      {formatPercent(m.accuracy, 2)}
                    </td>
                    <td className="px-4 py-3.5 text-right font-medium text-white">
                      {m.macro_f1.toFixed(4)}
                    </td>
                    <td className="px-4 py-3.5 text-right">{m.weighted_f1.toFixed(4)}</td>
                    <td className="px-4 py-3.5 text-right">{m.macro_precision.toFixed(4)}</td>
                    <td className="px-4 py-3.5 text-right">{m.macro_recall.toFixed(4)}</td>
                    <td className="px-4 py-3.5 text-right font-medium text-white">
                      {m.roc_auc_ovr.toFixed(4)}
                    </td>
                    <td className="px-4 py-3.5 text-right text-zinc-400">
                      {m.training_time_sec.toFixed(1)}s
                    </td>
                    <td className="px-5 py-3.5 text-right text-zinc-400">
                      {m.inference_time_ms.toFixed(3)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </BentoCard>

      {/* 3 Violet-Tile Confusion Matrices */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {MODEL_KEYS.map((k) => {
          const cm = metrics.models[k].confusion_matrix;
          return (
            <BentoCard key={k}>
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">
                  Confusion Matrix · {MODEL_META[k].short}
                </h3>
                <span className="text-xs font-medium text-zinc-400">
                  Acc {formatPercent(metrics.models[k].accuracy, 1)}
                </span>
              </div>
              <div className="grid grid-cols-4 gap-1.5 text-center text-xs">
                <div className="p-1 text-[10px] font-medium text-zinc-600">Act\Pred</div>
                {CLASS_ORDER.map((c) => (
                  <div key={c} className="p-1 text-[11px] font-medium text-zinc-400">
                    {c.slice(0, 4)}
                  </div>
                ))}
                {cm.map((row, rIdx) => {
                  const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                  return (
                    <div key={`row-${rIdx}`} className="contents">
                      <div className="flex items-center justify-center text-[11px] font-medium text-zinc-400">
                        {CLASS_ORDER[rIdx].slice(0, 4)}
                      </div>
                      {row.map((val, cIdx) => {
                        const pct = val / rowSum;
                        const isLow = pct < 0.16;
                        const bg =
                          pct >= 0.65
                            ? "#9366FF"
                            : pct >= 0.45
                            ? "#6D4AFF"
                            : pct >= 0.16
                            ? "#3D2D7A"
                            : undefined;
                        return (
                          <div
                            key={`${rIdx}-${cIdx}`}
                            className={`rounded-lg px-1 py-2.5 ${
                              isLow ? "hatch-tile text-zinc-500" : "text-white"
                            }`}
                            style={bg ? { backgroundColor: bg } : undefined}
                          >
                            <div className="text-xs font-bold">{val.toLocaleString("id-ID")}</div>
                            <div className="text-[10px] opacity-80">
                              {(pct * 100).toFixed(1)}%
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  );
                })}
              </div>
            </BentoCard>
          );
        })}
      </div>

      {/* Global XAI Side-by-Side */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <BentoCard>
          <h3 className="text-sm font-semibold text-white">
            Global SHAP Importance (XGBoost — {metrics.xai.shap_sample_size} sampel uji)
          </h3>
          <p className="mt-0.5 text-[11px] text-zinc-500">
            Rata-rata magnitudo |SHAP| per fitur terhadap ketiga kelas skor kredit.
          </p>
          <div className="mt-4 h-[350px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={shapGlobal}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 6, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 10.5, fill: "#71717A" }} axisLine={false} />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={126}
                  tick={{ fontSize: 10.5, fill: "#D4D4D8" }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(v) => [Number(v).toFixed(4), "Mean |SHAP|"]}
                  contentStyle={{
                    backgroundColor: "#18181F",
                    borderColor: "rgba(255,255,255,0.12)",
                    borderRadius: "12px",
                    color: "#F4F4F5",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="value" fill="#A3E635" radius={[0, 5, 5, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </BentoCard>

        <BentoCard>
          <h3 className="text-sm font-semibold text-white">
            Global TabNet Attention Importance (%)
          </h3>
          <p className="mt-0.5 text-[11px] text-zinc-500">
            Agregasi bobot sparse attention mask TabNet pada seluruh fitur input.
          </p>
          <div className="mt-4 h-[350px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={tabnetGlobal}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 6, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" horizontal={false} />
                <XAxis type="number" unit="%" tick={{ fontSize: 10.5, fill: "#71717A" }} axisLine={false} />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={126}
                  tick={{ fontSize: 10.5, fill: "#D4D4D8" }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(v) => [`${Number(v).toFixed(2)}%`, "Attention Share"]}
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
    </div>
  );
}
