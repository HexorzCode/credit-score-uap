export type CreditClass = "Poor" | "Standard" | "Good";
export type ModelKey = "mlp" | "tabnet" | "xgboost";

export interface CustomerFeatures {
  Age: number;
  Annual_Income: number;
  Monthly_Inhand_Salary: number;
  Num_Bank_Accounts: number;
  Num_Credit_Card: number;
  Interest_Rate: number;
  Num_of_Loan: number;
  Delay_from_due_date: number;
  Num_of_Delayed_Payment: number;
  Changed_Credit_Limit: number;
  Num_Credit_Inquiries: number;
  Outstanding_Debt: number;
  Credit_Utilization_Ratio: number;
  Credit_History_Months: number;
  Total_EMI_per_month: number;
  Amount_invested_monthly: number;
  Monthly_Balance: number;
  Credit_Mix: "Bad" | "Standard" | "Good";
  Occupation: string;
  Payment_of_Min_Amount: "NM" | "No" | "Yes";
  Payment_Behaviour: string;
}

export interface ModelPredictionResult {
  key: ModelKey;
  name: string;
  predicted_class: CreditClass;
  confidence: number;
  probabilities: Record<CreditClass, number>;
  latency_ms: number;
}

export interface ConsensusResult {
  predicted_class: CreditClass;
  confidence: number;
  probabilities: Record<CreditClass, number>;
  agreement_count: number;
  agreement_label: string;
}

export interface ShapFeatureItem {
  feature: string;
  shap_value: number;
  abs_value: number;
  direction: "positive" | "negative";
  raw_value: string | number;
}

export interface AttentionFeatureItem {
  feature: string;
  attention_weight: number;
  raw_value: string | number;
}

export interface PredictResponse {
  models: ModelPredictionResult[];
  consensus: ConsensusResult;
  engineered_features: Record<string, number>;
  xai: {
    target_class: CreditClass;
    shap_top_features: ShapFeatureItem[];
    tabnet_attention: AttentionFeatureItem[];
  };
  insights: string[];
}

export interface BatchItemResult {
  index: number;
  mlp: CreditClass;
  tabnet: CreditClass;
  xgboost: CreditClass;
  consensus: CreditClass;
  confidence: number;
  agreement_label: string;
  probabilities: Record<CreditClass, number>;
}

export interface BatchPredictResponse {
  results: BatchItemResult[];
  summary: {
    total: number;
    distribution: Record<CreditClass, number>;
    unanimous_count: number;
  };
}

export interface PerClassMetrics {
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface ModelEvalMetrics {
  accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  macro_precision: number;
  macro_recall: number;
  roc_auc_ovr: number;
  per_class: Record<CreditClass, PerClassMetrics>;
  confusion_matrix: number[][];
  training_time_sec: number;
  inference_time_ms: number;
}

export interface ImportanceItem {
  feature: string;
  importance: number;
}

export interface MetricsPayload {
  dataset: {
    source: string;
    url: string;
    raw_rows: number;
    raw_columns: number;
    unique_customers: number;
    target_distribution: Record<string, number>;
    raw_missing_top: Record<string, number>;
    raw_features_used: number;
    engineered_features: string[];
    transformed_features: number;
    split_strategy: string;
    split_sizes: { train: number; val: number; test: number };
    split_customers: { train: number; val: number; test: number };
  };
  class_names: CreditClass[];
  best_model: ModelKey;
  models: Record<ModelKey, ModelEvalMetrics>;
  histories: {
    mlp: {
      train_loss: number[];
      val_loss: number[];
      val_acc: number[];
      val_macro_f1: number[];
      lr: number[];
    };
    tabnet: {
      loss: number[];
      val_logloss: number[];
      val_accuracy: number[];
    };
    xgboost: {
      train_mlogloss: number[];
      val_mlogloss: number[];
      best_iteration: number;
    };
  };
  xai: {
    shap_sample_size: number;
    shap_global_base: ImportanceItem[];
    shap_global_transformed: ImportanceItem[];
    shap_per_class: Record<CreditClass, ImportanceItem[]>;
    tabnet_global_base: ImportanceItem[];
    tabnet_global_transformed: ImportanceItem[];
    xgboost_gain_base: ImportanceItem[];
  };
  categories_map: Record<string, string[]>;
  source?: "live" | "fallback";
}

export interface PresetEntry {
  label: CreditClass;
  description: string;
  features: CustomerFeatures;
  expected_confidences: Record<ModelKey, number>;
}

export interface PresetsPayload {
  presets: Record<CreditClass, PresetEntry>;
  categories_map: Record<string, string[]>;
  source?: "live" | "fallback";
}

export interface HealthPayload {
  status: string;
  models_loaded?: Record<ModelKey, boolean>;
  best_model?: ModelKey;
  feature_count?: number;
  offline?: boolean;
  error?: string;
}

export interface DatasetPageResponse {
  total_rows: number;
  filtered_rows: number;
  page: number;
  page_size: number;
  total_pages: number;
  columns: string[];
  rows: Record<string, string | number>[];
  source?: "live" | "fallback";
}
