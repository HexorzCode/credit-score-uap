import { NextResponse } from "next/server";
import staticPreview from "@/data/dataset_preview.json";

export const maxDuration = 60;

const ML_API_URL = (process.env.ML_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

export async function GET(req: Request) {
  const { searchParams } = new URL(req.url);
  const page = searchParams.get("page") ?? "1";
  const pageSize = searchParams.get("page_size") ?? "25";
  const creditScore = searchParams.get("credit_score") ?? "";
  const search = searchParams.get("search") ?? "";

  const upstreamParams = new URLSearchParams({
    page,
    page_size: pageSize,
  });
  if (creditScore && ["Poor", "Standard", "Good"].includes(creditScore)) {
    upstreamParams.set("credit_score", creditScore);
  }
  if (search.trim()) {
    upstreamParams.set("search", search.trim());
  }

  try {
    const res = await fetch(`${ML_API_URL}/dataset?${upstreamParams.toString()}`, {
      cache: "no-store",
      signal: AbortSignal.timeout(30000),
    });
    if (res.ok) {
      const data = await res.json();
      return NextResponse.json({ ...data, source: "live" });
    }
  } catch {
    // Fallback to static 30-row preview if backend is offline
  }

  let rows = staticPreview.rows as Record<string, string | number>[];
  if (creditScore && ["Poor", "Standard", "Good"].includes(creditScore)) {
    rows = rows.filter((r) => String(r.Credit_Score) === creditScore);
  }
  if (search.trim()) {
    const q = search.trim().toLowerCase();
    rows = rows.filter((r) =>
      Object.values(r).some((v) => String(v).toLowerCase().includes(q))
    );
  }

  const size = Math.max(10, Math.min(100, Number(pageSize) || 25));
  const totalPages = Math.max(1, Math.ceil(rows.length / size));
  const safePage = Math.max(1, Math.min(totalPages, Number(page) || 1));
  const start = (safePage - 1) * size;

  return NextResponse.json({
    total_rows: staticPreview.total_rows,
    filtered_rows: rows.length,
    page: safePage,
    page_size: size,
    total_pages: totalPages,
    columns: staticPreview.columns,
    rows: rows.slice(start, start + size),
    source: "fallback",
  });
}
