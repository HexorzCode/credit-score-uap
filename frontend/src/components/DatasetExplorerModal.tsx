"use client";

import { useCallback, useEffect, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  Database,
  Loader2,
  Search,
  X,
} from "lucide-react";
import { CLASS_STYLE } from "@/lib/constants";
import type { CreditClass, DatasetPageResponse } from "@/types/credit";

interface DatasetExplorerModalProps {
  open: boolean;
  onClose: () => void;
}

const SCORE_FILTERS: Array<"ALL" | CreditClass> = ["ALL", "Poor", "Standard", "Good"];

export default function DatasetExplorerModal({ open, onClose }: DatasetExplorerModalProps) {
  const [data, setData] = useState<DatasetPageResponse | null>(null);
  const [page, setPage] = useState(1);
  const [jumpInput, setJumpInput] = useState("1");
  const [pageSize, setPageSize] = useState(25);
  const [creditScore, setCreditScore] = useState<"ALL" | CreditClass>("ALL");
  const [searchDraft, setSearchDraft] = useState("");
  const [searchApplied, setSearchApplied] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedRow, setSelectedRow] = useState<Record<string, string | number> | null>(null);

  const fetchPage = useCallback(
    async (targetPage: number, size: number, score: "ALL" | CreditClass, query: string) => {
      setLoading(true);
      setError(null);
      try {
        const params = new URLSearchParams({
          page: String(targetPage),
          page_size: String(size),
        });
        if (score !== "ALL") params.set("credit_score", score);
        if (query.trim()) params.set("search", query.trim());

        const res = await fetch(`/api/dataset?${params.toString()}`, { cache: "no-store" });
        if (!res.ok) {
          throw new Error("Gagal memuat halaman dataset.");
        }
        const json = (await res.json()) as DatasetPageResponse;
        setData(json);
        setPage(json.page);
        setJumpInput(String(json.page));
        setSelectedRow(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Gagal memuat dataset.");
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    if (!open) return;
    void fetchPage(page, pageSize, creditScore, searchApplied);
  }, [open, page, pageSize, creditScore, searchApplied, fetchPage]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const totalPages = data?.total_pages ?? 1;
  const startRow = data && data.filtered_rows > 0 ? (data.page - 1) * data.page_size + 1 : 0;
  const endRow = data ? Math.min(data.filtered_rows, data.page * data.page_size) : 0;

  function handleSearchSubmit(e: React.FormEvent) {
    e.preventDefault();
    setPage(1);
    setSearchApplied(searchDraft);
  }

  function handleJumpSubmit(e: React.FormEvent) {
    e.preventDefault();
    const parsed = Number(jumpInput);
    if (!Number.isFinite(parsed)) return;
    const clamped = Math.max(1, Math.min(totalPages, Math.floor(parsed)));
    setPage(clamped);
  }

  return (
    <div
      className="fixed inset-0 z-[70] flex items-center justify-center bg-black/75 p-3 backdrop-blur-sm sm:p-6"
      onClick={onClose}
    >
      <div
        className="flex h-[90vh] w-full max-w-7xl flex-col overflow-hidden rounded-3xl border border-white/[0.12] bg-[#0B0B0F] shadow-[0_24px_80px_rgba(0,0,0,0.85)]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] bg-[#111114] px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-violet-400/30 bg-violet-500/15 text-violet-300">
              <Database className="h-4 w-4" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-semibold text-white sm:text-base">
                  Dataset Explorer (100.000 Baris × 28 Kolom)
                </h2>
                <span
                  className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                    data?.source === "live"
                      ? "border-lime-400/30 bg-lime-400/10 text-lime-300"
                      : "border-amber-400/30 bg-amber-400/10 text-amber-300"
                  }`}
                >
                  {data?.source === "live" ? "Live Full 100k" : "Preview 30 Baris"}
                </span>
              </div>
              <p className="text-[11px] text-zinc-500">
                Data mentah Kaggle (parisrohan/credit-score-classification). Klik baris mana pun
                untuk melihat seluruh 28 kolom secara penuh.
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Tutup"
            className="flex h-9 w-9 items-center justify-center rounded-full border border-white/[0.1] bg-[#18181F] text-zinc-400 transition hover:bg-white/[0.08] hover:text-white cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Toolbar */}
        <div className="flex flex-col gap-3 border-b border-white/[0.06] bg-[#0E0E13] px-5 py-3 lg:flex-row lg:items-center lg:justify-between">
          <form onSubmit={handleSearchSubmit} className="relative flex w-full max-w-md items-center gap-2">
            <Search className="pointer-events-none absolute left-3 h-3.5 w-3.5 text-zinc-500" />
            <input
              type="text"
              value={searchDraft}
              onChange={(e) => setSearchDraft(e.target.value)}
              placeholder="Cari Customer_ID, Occupation, Month, Credit_Mix..."
              className="w-full rounded-full border border-white/[0.1] bg-[#16161C] py-1.5 pr-4 pl-9 text-xs text-zinc-100 outline-none placeholder:text-zinc-600 focus:border-violet-500/70"
            />
            <button
              type="submit"
              className="shrink-0 rounded-full border border-white/[0.1] bg-[#1E1E28] px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-white/[0.1] cursor-pointer"
            >
              Cari
            </button>
            {searchApplied && (
              <button
                type="button"
                onClick={() => {
                  setSearchDraft("");
                  setSearchApplied("");
                  setPage(1);
                }}
                className="shrink-0 text-[11px] text-zinc-400 hover:text-white cursor-pointer"
              >
                Reset
              </button>
            )}
          </form>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex gap-1 rounded-full border border-white/[0.08] bg-[#16161C] p-1">
              {SCORE_FILTERS.map((sf) => (
                <button
                  key={sf}
                  type="button"
                  onClick={() => {
                    setCreditScore(sf);
                    setPage(1);
                  }}
                  className={`rounded-full px-3 py-1 text-[11px] font-semibold transition cursor-pointer ${
                    creditScore === sf
                      ? "bg-white text-zinc-950"
                      : "text-zinc-400 hover:text-white"
                  }`}
                >
                  {sf === "ALL" ? "Semua" : sf}
                </button>
              ))}
            </div>

            <select
              value={pageSize}
              onChange={(e) => {
                setPageSize(Number(e.target.value));
                setPage(1);
              }}
              className="rounded-full border border-white/[0.1] bg-[#16161C] px-3 py-1.5 text-[11px] text-zinc-300 outline-none focus:border-violet-400"
            >
              <option value={25}>25 baris/hal</option>
              <option value={50}>50 baris/hal</option>
              <option value={100}>100 baris/hal</option>
            </select>
          </div>
        </div>

        {/* Table Body */}
        <div className="relative flex-1 overflow-auto">
          {loading && (
            <div className="absolute inset-0 z-10 flex items-center justify-center bg-black/45 backdrop-blur-[1px]">
              <div className="inline-flex items-center gap-2 rounded-full border border-white/[0.12] bg-[#18181F] px-4 py-2 text-xs text-zinc-200">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-violet-400" />
                Memuat data halaman {page}...
              </div>
            </div>
          )}

          {error ? (
            <div className="p-8 text-center text-sm text-[#FF8C73]">{error}</div>
          ) : data && data.rows.length > 0 ? (
            <table className="w-full border-collapse text-left text-xs">
              <thead className="sticky top-0 z-[5] bg-[#14141B] text-[10.5px] font-semibold text-zinc-400 uppercase">
                <tr>
                  {data.columns.map((col) => (
                    <th
                      key={col}
                      className="whitespace-nowrap border-b border-white/[0.08] px-3 py-2.5"
                    >
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.04]">
                {data.rows.map((row, idx) => {
                  const rowNo = String(row.Row_No ?? idx);
                  const isSelected = selectedRow?.Row_No === row.Row_No;
                  const score = String(row.Credit_Score ?? "") as CreditClass;
                  const scoreStyle = CLASS_STYLE[score];
                  return (
                    <tr
                      key={rowNo}
                      onClick={() => setSelectedRow(isSelected ? null : row)}
                      className={`cursor-pointer transition-colors ${
                        isSelected ? "bg-violet-500/18" : "hover:bg-white/[0.04]"
                      }`}
                    >
                      {data.columns.map((col) => {
                        const val = String(row[col] ?? "");
                        if (col === "Credit_Score" && scoreStyle) {
                          return (
                            <td key={col} className="whitespace-nowrap px-3 py-2">
                              <span
                                className={`inline-flex rounded-full border px-2 py-0.5 text-[10px] font-semibold ${scoreStyle.bg} ${scoreStyle.border} ${scoreStyle.text}`}
                              >
                                {val}
                              </span>
                            </td>
                          );
                        }
                        return (
                          <td
                            key={col}
                            className={`max-w-[200px] truncate whitespace-nowrap px-3 py-2 ${
                              col === "Row_No" ? "font-mono text-zinc-500" : "text-zinc-300"
                            }`}
                            title={val}
                          >
                            {val === "" ? <span className="text-zinc-600">—</span> : val}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          ) : (
            <div className="p-10 text-center text-sm text-zinc-500">
              {loading ? "Menyiapkan data..." : "Tidak ada baris yang cocok dengan filter/pencarian."}
            </div>
          )}
        </div>

        {/* Selected Row Full 28-Column Inspector */}
        {selectedRow && (
          <div className="max-h-48 overflow-y-auto border-t border-violet-500/30 bg-[#12101B] px-5 py-3.5">
            <div className="mb-2 flex items-center justify-between">
              <p className="text-xs font-semibold text-violet-200">
                Inspeksi Lengkap Baris #{String(selectedRow.Row_No)} — Customer{" "}
                <span className="font-mono text-white">{String(selectedRow.Customer_ID ?? "")}</span>
              </p>
              <button
                type="button"
                onClick={() => setSelectedRow(null)}
                className="text-[11px] text-zinc-400 hover:text-white cursor-pointer"
              >
                Tutup Detail
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-6">
              {data?.columns
                .filter((c) => c !== "Row_No")
                .map((col) => (
                  <div
                    key={col}
                    className="rounded-lg border border-white/[0.06] bg-[#181622] px-2.5 py-1.5"
                  >
                    <p className="truncate text-[9.5px] font-medium text-zinc-500">{col}</p>
                    <p className="truncate text-[11px] font-medium text-zinc-100" title={String(selectedRow[col] ?? "")}>
                      {String(selectedRow[col] ?? "") || "—"}
                    </p>
                  </div>
                ))}
            </div>
          </div>
        )}

        {/* Pagination Footer */}
        <div className="flex flex-col gap-3 border-t border-white/[0.08] bg-[#111114] px-5 py-3 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-xs text-zinc-400">
            Menampilkan{" "}
            <strong className="text-white">
              {startRow.toLocaleString("id-ID")}–{endRow.toLocaleString("id-ID")}
            </strong>{" "}
            dari{" "}
            <strong className="text-white">
              {(data?.filtered_rows ?? 0).toLocaleString("id-ID")}
            </strong>{" "}
            baris
            {data && data.filtered_rows !== data.total_rows && (
              <span className="text-zinc-500">
                {" "}
                (total {data.total_rows.toLocaleString("id-ID")})
              </span>
            )}
          </p>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              disabled={page <= 1 || loading}
              onClick={() => setPage(1)}
              className="rounded-lg border border-white/[0.1] bg-[#18181F] p-1.5 text-zinc-300 hover:bg-white/[0.08] disabled:opacity-40 cursor-pointer"
              title="Halaman pertama"
            >
              <ChevronsLeft className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              disabled={page <= 1 || loading}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 rounded-lg border border-white/[0.1] bg-[#18181F] px-2.5 py-1.5 text-xs text-zinc-300 hover:bg-white/[0.08] disabled:opacity-40 cursor-pointer"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Prev
            </button>

            <form onSubmit={handleJumpSubmit} className="flex items-center gap-1.5 px-1 text-xs text-zinc-400">
              <span>Hal</span>
              <input
                type="number"
                min={1}
                max={totalPages}
                value={jumpInput}
                onChange={(e) => setJumpInput(e.target.value)}
                className="w-16 rounded-lg border border-white/[0.1] bg-[#18181F] px-2 py-1 text-center text-xs text-white outline-none focus:border-violet-400"
              />
              <span>/ {totalPages.toLocaleString("id-ID")}</span>
            </form>

            <button
              type="button"
              disabled={page >= totalPages || loading}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="inline-flex items-center gap-1 rounded-lg border border-white/[0.1] bg-[#18181F] px-2.5 py-1.5 text-xs text-zinc-300 hover:bg-white/[0.08] disabled:opacity-40 cursor-pointer"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              disabled={page >= totalPages || loading}
              onClick={() => setPage(totalPages)}
              className="rounded-lg border border-white/[0.1] bg-[#18181F] p-1.5 text-zinc-300 hover:bg-white/[0.08] disabled:opacity-40 cursor-pointer"
              title="Halaman terakhir"
            >
              <ChevronsRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
