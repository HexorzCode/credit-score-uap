import { NextResponse } from "next/server";

export const maxDuration = 60;

const ML_API_URL = (process.env.ML_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
const ML_API_KEY = process.env.ML_API_KEY ?? "";

export async function POST(req: Request) {
  try {
    const body = await req.json();
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    };
    if (ML_API_KEY) {
      headers["x-api-key"] = ML_API_KEY;
    }

    const res = await fetch(`${ML_API_URL}/predict-batch`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(55000),
    });

    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      return NextResponse.json(
        { error: data?.detail ?? "Gagal memproses prediksi batch pada backend ML." },
        { status: res.status }
      );
    }
    return NextResponse.json(data);
  } catch {
    return NextResponse.json(
      {
        error:
          "Backend ML tidak dapat dijangkau. Pastikan server FastAPI berjalan di ML_API_URL.",
      },
      { status: 503 }
    );
  }
}
