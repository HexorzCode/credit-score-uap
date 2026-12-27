import { NextResponse } from "next/server";
import staticMetrics from "@/data/metrics.json";

export const maxDuration = 60;

const ML_API_URL = (process.env.ML_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

export async function GET() {
  try {
    const res = await fetch(`${ML_API_URL}/metrics`, {
      cache: "no-store",
      signal: AbortSignal.timeout(25000),
    });
    if (res.ok) {
      const data = await res.json();
      return NextResponse.json({ ...data, source: "live" });
    }
  } catch {
    // Fall back to bundled static metrics when backend is offline/sleeping
  }
  return NextResponse.json({ ...staticMetrics, source: "fallback" });
}
