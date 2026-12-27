import type { CreditClass, CustomerFeatures, ModelKey } from "@/types/credit";

export const CLASS_ORDER: CreditClass[] = ["Poor", "Standard", "Good"];

export const MODEL_META: Record<
  ModelKey,
  { label: string; short: string; color: string; badgeClass: string; desc: string }
> = {
  mlp: {
    label: "MLP (PyTorch)",
    short: "MLP",
    color: "#60A5FA",
    badgeClass: "border-sky-400/25 bg-sky-500/15 text-sky-300",
    desc: "Feedforward Neural Network (256-128-64) dengan BatchNorm, SiLU, Dropout & pembobotan kelas ringan.",
  },
  tabnet: {
    label: "TabNet",
    short: "TabNet",
    color: "#9366FF",
    badgeClass: "border-violet-400/30 bg-violet-500/20 text-violet-300",
    desc: "Deep Learning khusus data tabular dengan sequential sparse attention (entmax) & interpretabilitas lokal.",
  },
  xgboost: {
    label: "XGBoost",
    short: "XGBoost",
    color: "#A3E635",
    badgeClass: "border-lime-400/30 bg-lime-400/15 text-lime-300",
    desc: "Gradient Boosted Decision Trees (histogram) dengan regularisasi L1/L2 & SHAP TreeExplainer eksak.",
  },
};

export const CLASS_STYLE: Record<
  CreditClass,
  {
    text: string;
    bg: string;
    border: string;
    bar: string;
    pillSolid: string;
    hex: string;
    labelId: string;
  }
> = {
  Poor: {
    text: "text-[#FF785A]",
    bg: "bg-[#F95738]/12",
    border: "border-[#F95738]/30",
    bar: "bg-[#F95738]",
    pillSolid: "bg-[#F95738] text-white",
    hex: "#F95738",
    labelId: "Poor (Berisiko Tinggi)",
  },
  Standard: {
    text: "text-[#B497FF]",
    bg: "bg-[#8B5CF6]/15",
    border: "border-[#8B5CF6]/30",
    bar: "bg-[#9366FF]",
    pillSolid: "bg-[#8B5CF6] text-white",
    hex: "#9366FF",
    labelId: "Standard (Moderat)",
  },
  Good: {
    text: "text-[#B3F24B]",
    bg: "bg-[#A3E635]/12",
    border: "border-[#A3E635]/30",
    bar: "bg-[#A3E635]",
    pillSolid: "bg-[#A3E635] text-zinc-950",
    hex: "#A3E635",
    labelId: "Good (Risiko Rendah)",
  },
};

export const FEATURE_LABELS: Record<string, string> = {
  Age: "Usia",
  Annual_Income: "Pendapatan Tahunan",
  Monthly_Inhand_Salary: "Gaji Bersih/bln",
  Num_Bank_Accounts: "Rekening Bank",
  Num_Credit_Card: "Kartu Kredit",
  Interest_Rate: "Suku Bunga (%)",
  Num_of_Loan: "Jumlah Pinjaman",
  Delay_from_due_date: "Hari Telat Bayar",
  Num_of_Delayed_Payment: "Frekuensi Telat",
  Changed_Credit_Limit: "Ubah Limit (%)",
  Num_Credit_Inquiries: "Cek Kredit",
  Outstanding_Debt: "Sisa Utang",
  Credit_Utilization_Ratio: "Pemakaian Kredit (%)",
  Credit_History_Months: "Riwayat Kredit (bln)",
  Total_EMI_per_month: "Cicilan EMI/bln",
  Amount_invested_monthly: "Investasi/bln",
  Monthly_Balance: "Saldo Bulanan",
  Credit_Mix: "Kualitas Kredit",
  Occupation: "Pekerjaan",
  Payment_of_Min_Amount: "Bayar Minimum",
  Payment_Behaviour: "Perilaku Bayar",
  Debt_to_Income_Ratio: "Rasio Utang/Income",
  EMI_to_Salary_Ratio: "Rasio EMI/Gaji",
  Investment_to_Salary_Ratio: "Rasio Investasi/Gaji",
  Balance_to_Salary_Ratio: "Rasio Saldo/Gaji",
  Credit_Burden_Score: "Skor Beban Kredit",
  Delay_Severity: "Keparahan Telat",
};

export const DEFAULT_FEATURES: CustomerFeatures = {
  Age: 34,
  Annual_Income: 58000,
  Monthly_Inhand_Salary: 4600,
  Num_Bank_Accounts: 4,
  Num_Credit_Card: 4,
  Interest_Rate: 14,
  Num_of_Loan: 2,
  Delay_from_due_date: 12,
  Num_of_Delayed_Payment: 8,
  Changed_Credit_Limit: 8.5,
  Num_Credit_Inquiries: 3,
  Outstanding_Debt: 820,
  Credit_Utilization_Ratio: 32.5,
  Credit_History_Months: 240,
  Total_EMI_per_month: 120,
  Amount_invested_monthly: 220,
  Monthly_Balance: 480,
  Credit_Mix: "Standard",
  Occupation: "Engineer",
  Payment_of_Min_Amount: "No",
  Payment_Behaviour: "High_spent_Medium_value_payments",
};

export const CSV_COLUMNS: (keyof CustomerFeatures)[] = [
  "Age",
  "Annual_Income",
  "Monthly_Inhand_Salary",
  "Num_Bank_Accounts",
  "Num_Credit_Card",
  "Interest_Rate",
  "Num_of_Loan",
  "Delay_from_due_date",
  "Num_of_Delayed_Payment",
  "Changed_Credit_Limit",
  "Num_Credit_Inquiries",
  "Outstanding_Debt",
  "Credit_Utilization_Ratio",
  "Credit_History_Months",
  "Total_EMI_per_month",
  "Amount_invested_monthly",
  "Monthly_Balance",
  "Credit_Mix",
  "Occupation",
  "Payment_of_Min_Amount",
  "Payment_Behaviour",
];

export const PAYMENT_BEHAVIOUR_LABELS: Record<string, string> = {
  High_spent_Large_value_payments: "Belanja Tinggi · Pembayaran Besar",
  High_spent_Medium_value_payments: "Belanja Tinggi · Pembayaran Sedang",
  High_spent_Small_value_payments: "Belanja Tinggi · Pembayaran Kecil",
  Low_spent_Large_value_payments: "Belanja Rendah · Pembayaran Besar",
  Low_spent_Medium_value_payments: "Belanja Rendah · Pembayaran Sedang",
  Low_spent_Small_value_payments: "Belanja Rendah · Pembayaran Kecil",
};

export function formatFeatureName(key: string): string {
  return FEATURE_LABELS[key] ?? key.replaceAll("_", " ");
}

export function formatPercent(val: number, digits = 1): string {
  return `${(val * 100).toFixed(digits)}%`;
}
