import { z } from "zod";

export const apiBaseUrl =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export const predictionSchema = z.object({
  gender: z.enum(["Female", "Male"]),
  senior_citizen: z.union([z.literal(0), z.literal(1)]),
  partner: z.enum(["No", "Yes"]),
  dependents: z.enum(["No", "Yes"]),
  tenure_months: z.number().int().nonnegative(),
  phone_service: z.enum(["No", "Yes"]),
  multiple_lines: z.enum(["No", "Yes", "No phone service"]),
  internet_service: z.enum(["DSL", "Fiber optic", "No"]),
  online_security: z.enum(["No", "Yes", "No internet service"]),
  online_backup: z.enum(["No", "Yes", "No internet service"]),
  device_protection: z.enum(["No", "Yes", "No internet service"]),
  tech_support: z.enum(["No", "Yes", "No internet service"]),
  streaming_tv: z.enum(["No", "Yes", "No internet service"]),
  streaming_movies: z.enum(["No", "Yes", "No internet service"]),
  contract: z.enum(["Month-to-month", "One year", "Two year"]),
  paperless_billing: z.enum(["No", "Yes"]),
  payment_method: z.enum([
    "Bank transfer (automatic)",
    "Credit card (automatic)",
    "Electronic check",
    "Mailed check",
  ]),
  monthly_charges: z.number().nonnegative(),
  total_charges: z.number().nonnegative(),
});

export const requiredColumns = Object.keys(predictionSchema.shape);
