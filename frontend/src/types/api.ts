/**
 * Common API error and health response types
 */

export interface ApiValidationErrorDetail {
  loc: (string | number)[];
  msg: string;
  type: string;
}

export interface ApiErrorResponse {
  detail: string | ApiValidationErrorDetail[];
}

export interface HealthResponse {
  status: string;
  timestamp: string;
  version: string;
}
