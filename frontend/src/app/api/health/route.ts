import { NextResponse } from "next/server";

export const maxDuration = 60;

const ML_API_URL = (process.env.ML_API_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

export async function GET() {
  try {
    const res = await fetch(`${ML_API_URL}/health`, {
      cache: "no-store",
      signal: AbortSignal.timeout(30000),
    });
    if (!res.ok) {
      return NextResponse.json(
        { status: "offline", offline: true, error: `Backend returned ${res.status}` },
        { status: 200 }
      );
    }
    const data = await res.json();
    return NextResponse.json({ ...data, offline: false });
  } catch {
    return NextResponse.json(
      { status: "offline", offline: true, error: "Backend ML tidak dapat dijangkau." },
      { status: 200 }
    );
  }
}
