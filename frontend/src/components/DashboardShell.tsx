"use client";

import { useEffect, useState } from "react";
import {
  ArrowUpRight,
  BarChart3,
  FileSpreadsheet,
  LayoutGrid,
  Sparkles,
  User,
} from "lucide-react";
import BatchTab from "@/components/BatchTab";
import DatasetExplorerModal from "@/components/DatasetExplorerModal";
import EvaluationTab from "@/components/EvaluationTab";
import OverviewTab from "@/components/OverviewTab";
import PredictTab from "@/components/PredictTab";
import staticMetrics from "@/data/metrics.json";
import staticPresets from "@/data/sample_presets.json";
import type { CreditClass, HealthPayload, MetricsPayload, PresetEntry } from "@/types/credit";

type TabId = "overview" | "predict" | "evaluation" | "batch";

const TABS: { id: TabId; label: string; icon: typeof LayoutGrid; title: string }[] = [
  {
    id: "overview",
    label: "Overview",
    icon: LayoutGrid,
    title: "Credit Score AI Overview",
  },
  {
    id: "predict",
    label: "Prediksi & XAI",
    icon: Sparkles,
    title: "Simulasi Prediksi & Explainable AI",
  },
  {
    id: "evaluation",
    label: "Evaluasi & XAI",
    icon: BarChart3,
    title: "Perbandingan Model & Global XAI",
  },
  {
    id: "batch",
    label: "Batch CSV",
    icon: FileSpreadsheet,
    title: "Prediksi Massal (Batch CSV)",
  },
];

export default function DashboardShell() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [metrics, setMetrics] = useState<MetricsPayload>(
    staticMetrics as unknown as MetricsPayload
  );
  const [presets, setPresets] = useState<Record<CreditClass, PresetEntry>>(
    staticPresets as unknown as Record<CreditClass, PresetEntry>
  );
  const [categoriesMap, setCategoriesMap] = useState<Record<string, string[]>>(
    staticMetrics.categories_map
  );
  const [health, setHealth] = useState<HealthPayload>({ status: "checking" });
  const [datasetModalOpen, setDatasetModalOpen] = useState(false);

  useEffect(() => {
    let active = true;
    async function bootstrap() {
      try {
        const [hRes, mRes, pRes] = await Promise.all([
          fetch("/api/health", { cache: "no-store" }),
          fetch("/api/metrics", { cache: "no-store" }),
          fetch("/api/presets", { cache: "no-store" }),
        ]);
        if (!active) return;
        if (hRes.ok) {
          setHealth((await hRes.json()) as HealthPayload);
        }
        if (mRes.ok) {
          setMetrics((await mRes.json()) as MetricsPayload);
        }
        if (pRes.ok) {
          const pData = await pRes.json();
          if (pData.presets) setPresets(pData.presets);
          if (pData.categories_map) setCategoriesMap(pData.categories_map);
        }
      } catch {
        if (active) setHealth({ status: "offline", offline: true });
      }
    }
    void bootstrap();
    return () => {
      active = false;
    };
  }, []);

  const isOnline = health.status === "ok" && !health.offline;
  const currentTabMeta = TABS.find((t) => t.id === activeTab) ?? TABS[0];

  return (
    <div className="min-h-screen bg-[#060608] text-zinc-100">
      {/* Subtle ambient violet top glow */}
      <div className="pointer-events-none fixed inset-x-0 top-0 h-[360px] bg-[radial-gradient(ellipse_at_top,rgba(124,77,255,0.14),transparent_65%)]" />

      {/* Fixed Floating Pill Nav (always stays on top while scrolling) */}
      <nav className="fixed top-4 left-1/2 z-50 flex max-w-[calc(100vw-1.5rem)] -translate-x-1/2 items-center gap-1 overflow-x-auto rounded-full border border-white/[0.12] bg-[#141419]/85 p-1 shadow-[0_10px_35px_rgba(0,0,0,0.7)] backdrop-blur-xl">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`inline-flex shrink-0 items-center gap-2 rounded-full px-4 py-2 text-xs font-semibold transition-all cursor-pointer ${
                isActive
                  ? "bg-white text-zinc-950 shadow-xs"
                  : "text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-100"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {tab.label}
            </button>
          );
        })}
      </nav>

      <div className="relative mx-auto max-w-[1440px] px-4 pt-16 pb-4 sm:px-6 lg:px-8 lg:pt-4">
        {/* Top Header Bar (Insighta Style) */}
        <header className="flex flex-col gap-3 pb-4 lg:flex-row lg:items-center lg:justify-between">
          {/* Left Wordmark */}
          <div className="flex items-center justify-between lg:justify-start">
            <button
              type="button"
              onClick={() => setActiveTab("overview")}
              className="flex items-center gap-2.5 text-left cursor-pointer"
            >
              <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-gradient-to-br from-[#6D4AFF] to-[#A66BFF] text-xs font-bold text-white shadow-sm">
                CS
              </span>
              <span className="text-lg font-semibold tracking-tight text-white">
                CreditScore
                <span className="ml-1 text-violet-400">AI</span>
              </span>
            </button>

            {/* Mobile status pill */}
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[10px] font-semibold lg:hidden ${
                isOnline
                  ? "border-lime-400/30 bg-lime-400/10 text-lime-300"
                  : "border-amber-400/30 bg-amber-400/10 text-amber-300"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  isOnline ? "bg-[#A3E635] animate-pulse" : "bg-amber-400"
                }`}
              />
              {isOnline ? "Live" : "Fallback"}
            </span>
          </div>

          {/* Right Status + Profile Cluster */}
          <div className="hidden items-center gap-2.5 lg:flex">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-[11px] font-medium ${
                isOnline
                  ? "border-lime-400/25 bg-lime-400/10 text-lime-300"
                  : "border-amber-400/25 bg-amber-400/10 text-amber-300"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  isOnline ? "bg-[#A3E635] animate-pulse" : "bg-amber-400"
                }`}
              />
              {health.status === "checking"
                ? "Checking..."
                : isOnline
                ? "API Online"
                : "API Offline"}
            </span>

            <span className="rounded-full border border-white/[0.08] bg-[#141419] px-3 py-1.5 text-[11px] text-zinc-400">
              Daffa · 202310370311258
            </span>

            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-gradient-to-br from-[#7C4DFF] to-[#B084FF] text-white shadow-sm">
              <User className="h-4 w-4" />
            </div>
          </div>
        </header>

        {/* Sub-header Title Row */}
        <div className="mb-5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-white sm:text-2xl">
              {currentTabMeta.title}
            </h1>
            <p className="mt-0.5 text-xs text-zinc-500">
              Klasifikasi Kategori Skor Kredit Nasabah · MLP (PyTorch), TabNet & XGBoost
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => setDatasetModalOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.1] bg-[#111114] px-3.5 py-2 text-[11px] font-medium text-zinc-300 transition hover:border-violet-400/50 hover:bg-violet-500/10 hover:text-white cursor-pointer"
            >
              Kaggle · 100k Data
              <ArrowUpRight className="h-3.5 w-3.5 text-violet-400" />
            </button>
            {activeTab !== "predict" && (
              <button
                type="button"
                onClick={() => setActiveTab("predict")}
                className="violet-btn inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-semibold text-white transition cursor-pointer"
              >
                Simulasi Prediksi
                <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>

        {/* Main Content */}
        <main>
          {activeTab === "overview" && (
            <OverviewTab
              metrics={metrics}
              onNavigate={(t) => setActiveTab(t)}
              onOpenDataset={() => setDatasetModalOpen(true)}
            />
          )}
          {activeTab === "predict" && (
            <PredictTab
              presets={presets}
              categoriesMap={categoriesMap}
              backendOnline={isOnline}
            />
          )}
          {activeTab === "evaluation" && <EvaluationTab metrics={metrics} />}
          {activeTab === "batch" && <BatchTab presets={presets} />}
        </main>

        {/* Minimal Dark Footer */}
        <footer className="mt-10 flex flex-col items-center justify-between gap-2 border-t border-white/[0.06] pt-5 text-[11px] text-zinc-500 sm:flex-row">
          <p>UAP Machine Learning — Laboratorium Informatika Universitas Muhammadiyah Malang</p>
          <p>
            Muhammad Daffa Maulana (202310370311258) · Dataset:{" "}
            <a
              href="https://www.kaggle.com/datasets/parisrohan/credit-score-classification/data"
              target="_blank"
              rel="noreferrer"
              className="text-zinc-300 underline decoration-zinc-700 underline-offset-2 hover:text-violet-300"
            >
              credit-score-classification
            </a>
          </p>
        </footer>
      </div>

      <DatasetExplorerModal
        open={datasetModalOpen}
        onClose={() => setDatasetModalOpen(false)}
      />
    </div>
  );
}
