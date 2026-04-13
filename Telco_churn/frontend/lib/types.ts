export type PredictPayload = {
  gender: string;
  senior_citizen: number;
  partner: string;
  dependents: string;
  tenure_months: number;
  phone_service: string;
  multiple_lines: string;
  internet_service: string;
  online_security: string;
  online_backup: string;
  device_protection: string;
  tech_support: string;
  streaming_tv: string;
  streaming_movies: string;
  contract: string;
  paperless_billing: string;
  payment_method: string;
  monthly_charges: number;
  total_charges: number;
};

export type PredictResult = {
  churn_probability: number;
  predicted_label: number;
  threshold_used: number;
  model_name: string;
  model_version?: string | null;
};

export type PredictBatchResponse = {
  predictions: PredictResult[];
};
