"use client";

import { useState, type ReactNode } from "react";
import { ArrowUpRight, Lightbulb, Sparkles } from "lucide-react";

/* ---------------- BentoCard ---------------- */
interface BentoCardProps {
  children: ReactNode;
  className?: string;
  onAction?: () => void;
  actionLabel?: string;
}

export function BentoCard({
  children,
  className = "",
  onAction,
  actionLabel = "Lihat detail",
}: BentoCardProps) {
  return (
    <div
      className={`relative rounded-[22px] border border-white/[0.08] bg-[#111114] p-5 transition-colors hover:border-white/[0.13] ${className}`}
    >
      {onAction && (
        <button
          type="button"
          onClick={onAction}
          title={actionLabel}
          className="absolute top-4 right-4 flex h-8 w-8 items-center justify-center rounded-full border border-white/[0.1] bg-[#18181E] text-zinc-400 transition hover:border-violet-400/50 hover:bg-violet-500/20 hover:text-white cursor-pointer"
        >
          <ArrowUpRight className="h-3.5 w-3.5" />
        </button>
      )}
      {children}
    </div>
  );
}

/* ---------------- SegmentedArcGauge (18 radial segments) ---------------- */
interface SegmentedArcGaugeProps {
  value: number; // 0..100
  label: string;
  sublabel?: string;
  activeColor?: string;
  size?: number;
}

export function SegmentedArcGauge({
  value,
  label,
  sublabel,
  activeColor = "#9366FF",
  size = 240,
}: SegmentedArcGaugeProps) {
  const segments = 18;
  const clamped = Math.max(0, Math.min(100, value));
  const activeCount = Math.round((clamped / 100) * segments);

  const cx = 120;
  const cy = 112;
  const innerR = 66;
  const outerR = 96;

  return (
    <div className="relative mx-auto flex flex-col items-center justify-center" style={{ width: size }}>
      <svg viewBox="0 0 240 132" className="w-full overflow-visible">
        <defs>
          <linearGradient id="arcGradViolet" x1="0%" y1="100%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#6D4AFF" />
            <stop offset="60%" stopColor={activeColor} />
            <stop offset="100%" stopColor="#B89BFF" />
          </linearGradient>
        </defs>
        {Array.from({ length: segments }).map((_, i) => {
          // Angle goes from 180deg (left) to 0deg (right)
          const t = i / (segments - 1);
          const angleDeg = 180 - t * 180;
          const angleRad = (angleDeg * Math.PI) / 180;
          const x1 = cx + innerR * Math.cos(angleRad);
          const y1 = cy - innerR * Math.sin(angleRad);
          const x2 = cx + outerR * Math.cos(angleRad);
          const y2 = cy - outerR * Math.sin(angleRad);
          const isActive = i < activeCount;

          return (
            <line
              key={i}
              x1={x1}
              y1={y1}
              x2={x2}
              y2={y2}
              stroke={isActive ? "url(#arcGradViolet)" : "#23232C"}
              strokeWidth={10.5}
              strokeLinecap="round"
            />
          );
        })}
      </svg>
      <div className="pointer-events-none -mt-14 text-center">
        <div className="text-4xl font-semibold tracking-tight text-white">
          {Math.round(clamped)}%
        </div>
        <div className="mt-0.5 text-xs text-zinc-400">{label}</div>
        {sublabel && <div className="mt-0.5 text-[11px] text-zinc-500">{sublabel}</div>}
      </div>
    </div>
  );
}

/* ---------------- EqualizerMetricBars ---------------- */
interface EqualizerMetricBarsProps {
  value: number; // 0..100
  displayValue: string;
  label: string;
  tone?: "lime" | "coral" | "violet";
  totalBars?: number;
}

const TONE_COLOR = {
  lime: "#9AE635",
  coral: "#F95738",
  violet: "#9366FF",
};

export function EqualizerMetricBars({
  value,
  displayValue,
  label,
  tone = "lime",
  totalBars = 12,
}: EqualizerMetricBarsProps) {
  const filled = Math.max(1, Math.min(totalBars, Math.round((value / 100) * totalBars)));
  const color = TONE_COLOR[tone];

  return (
    <div className="flex flex-col">
      <div className="text-3xl font-semibold tracking-tight text-white">{displayValue}</div>
      <div className="mb-3 mt-0.5 text-xs text-zinc-400">{label}</div>
      <div className="flex flex-col-reverse gap-1.5">
        {Array.from({ length: totalBars }).map((_, i) => (
          <div
            key={i}
            className="h-2 w-full rounded-[3px] transition-all"
            style={{
              backgroundColor: i < filled ? color : "#202028",
              opacity: i < filled ? 0.65 + (i / totalBars) * 0.35 : 1,
            }}
          />
        ))}
      </div>
    </div>
  );
}

/* ---------------- VioletInsightsCard ---------------- */
export interface InsightSlide {
  badge?: string;
  before: string;
  highlight?: string;
  after?: string;
}

interface VioletInsightsCardProps {
  slides: InsightSlide[];
  className?: string;
}

export function VioletInsightsCard({ slides, className = "" }: VioletInsightsCardProps) {
  const [activeIdx, setActiveIdx] = useState(0);
  const current = slides[activeIdx % slides.length] ?? { before: "" };

  return (
    <div
      className={`relative flex flex-col justify-between overflow-hidden rounded-[22px] bg-gradient-to-br from-[#5B32F5] via-[#7A4CFF] to-[#A66BFF] p-5 text-white violet-glow ${className}`}
    >
      {/* Decorative subtle pixel/dot sparkles */}
      <div className="pointer-events-none absolute top-4 right-5 grid grid-cols-5 gap-2 opacity-35">
        {Array.from({ length: 15 }).map((_, i) => (
          <span
            key={i}
            className="rounded-full bg-white"
            style={{
              width: i % 4 === 0 ? "5px" : "3px",
              height: i % 4 === 0 ? "5px" : "3px",
              opacity: i % 3 === 0 ? 0.9 : 0.25,
            }}
          />
        ))}
      </div>

      <div className="relative z-10">
        <span className="inline-flex items-center gap-1.5 rounded-full bg-white/18 px-3 py-1 text-[11px] font-semibold text-white backdrop-blur-sm">
          <Lightbulb className="h-3 w-3" />
          {current.badge ?? "AI Insights"}
        </span>

        <p className="mt-5 text-[19px] leading-snug font-medium tracking-tight text-white/95 sm:text-[20px]">
          {current.before}
          {current.highlight && (
            <span className="mx-1 inline-block rounded-lg bg-white/22 px-2 py-0.5 font-semibold text-white backdrop-blur-xs">
              {current.highlight}
            </span>
          )}
          {current.after}
        </p>
      </div>

      {/* Bottom segmented block indicator */}
      <div className="relative z-10 mt-6 flex items-center gap-1.5">
        {slides.map((_, idx) => (
          <button
            key={idx}
            type="button"
            onClick={() => setActiveIdx(idx)}
            aria-label={`Insight ${idx + 1}`}
            className={`h-3.5 rounded-[4px] transition-all cursor-pointer ${
              idx === activeIdx
                ? "w-8 bg-white shadow-xs"
                : "w-3.5 bg-white/30 hover:bg-white/50"
            }`}
          />
        ))}
      </div>
    </div>
  );
}

/* ---------------- AINoteFooter ---------------- */
export function AINoteFooter({ label, text }: { label: string; text: string }) {
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-white/[0.06] bg-[#16161C] px-3.5 py-2.5 text-[11.5px] leading-relaxed text-zinc-400">
      <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-violet-400" />
      <p>
        <strong className="font-semibold text-zinc-200">{label}:</strong> {text}
      </p>
    </div>
  );
}
