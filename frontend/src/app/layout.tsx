import type { Metadata } from "next";
import { Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";

const plusJakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-plus-jakarta",
});

export const metadata: Metadata = {
  title: "CreditScore AI — Klasifikasi Skor Kredit (MLP, TabNet & XGBoost)",
  description:
    "Dashboard AI dark bento untuk prediksi kategori skor kredit nasabah dengan perbandingan MLP, TabNet, dan XGBoost serta Explainable AI (SHAP & TabNet Attention).",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="id" className={`dark ${plusJakarta.variable}`}>
      <body className="min-h-screen bg-[#060608] font-sans text-zinc-100 antialiased selection:bg-violet-500/30 selection:text-white">
        {children}
      </body>
    </html>
  );
}
