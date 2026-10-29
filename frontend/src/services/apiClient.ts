/**
 * CampusIQ API Client
 * Reusable HTTP fetch wrapper with consistent FastAPI error parsing.
 */

import type { ApiErrorResponse, ApiValidationErrorDetail } from '../types/api'

export class ApiError extends Error {
  public status: number
  public data?: unknown
  public validationErrors?: ApiValidationErrorDetail[]

  constructor(message: string, status: number, data?: unknown) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.data = data

    if (
      typeof data === 'object' &&
      data !== null &&
      'detail' in data &&
      Array.isArray((data as ApiErrorResponse).detail)
    ) {
      this.validationErrors = (data as ApiErrorResponse).detail as ApiValidationErrorDetail[]
    }
  }
}

/**
 * Returns the configured base API URL, defaulting to '/api'.
 * Trims trailing slashes to guarantee clean path composition.
 */
export function getApiBaseUrl(): string {
  const envUrl = import.meta.env.VITE_API_BASE_URL
  if (typeof envUrl === 'string' && envUrl.trim()) {
    return envUrl.replace(/\/+$/, '')
  }
  return '/api'
}

/**
 * Parses error response payload from FastAPI and derives a user-friendly message.
 * Extracts string details and validation errors while avoiding leaking internal stack traces.
 */
export function parseErrorMessage(status: number, data: unknown): string {
  if (typeof data === 'object' && data !== null && 'detail' in data) {
    const detail = (data as { detail: unknown }).detail
    if (typeof detail === 'string' && detail.trim()) {
      return detail
    }
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item) => {
          if (typeof item === 'object' && item !== null && 'msg' in item) {
            return String(item.msg)
          }
          return typeof item === 'string' ? item : null
        })
        .filter(Boolean)

      if (messages.length > 0) {
        return messages.join('; ')
      }
    }
  }

  // Friendly status fallback messages without leaking internals
  switch (status) {
    case 400:
      return 'The request was invalid. Please check the document and parameters.'
    case 404:
      return 'The requested document or resource was not found.'
    case 413:
      return 'File size exceeds the 10 MiB limit.'
    case 422:
      return 'The query or document could not be processed. Please check the parameters.'
    case 429:
      return 'AI rate limit or quota exceeded. Please wait a moment and try again.'
    case 502:
      return 'Upstream AI generation service encountered an error. Please try again.'
    case 503:
      return 'The embedding model or Gemini service is temporarily unavailable.'
    case 504:
      return 'Answer generation timed out. Please try again.'
    case 500:
      return 'An unexpected server error occurred. Please try again.'

    default:
      return `Request failed with status ${status}.`
  }
}

export interface RequestOptions extends RequestInit {
  timeoutMs?: number
}

/**
 * Generic typed HTTP request function using native fetch.
 * Automatically handles JSON and FormData payloads without manual boundary settings.
 */
export async function apiRequest<T>(
  endpoint: string,
  options: RequestOptions = {}
): Promise<T> {
  const baseUrl = getApiBaseUrl()
  const cleanEndpoint = endpoint.startsWith('/') ? endpoint : `/${endpoint}`
  const url = `${baseUrl}${cleanEndpoint}`

  const isFormData = typeof FormData !== 'undefined' && options.body instanceof FormData

  const headers = new Headers(options.headers || {})
  headers.set('Accept', 'application/json')

  // IMPORTANT: For FormData, do NOT set Content-Type header so browser generates multipart boundary
  if (!isFormData && !headers.has('Content-Type') && options.body !== undefined) {
    headers.set('Content-Type', 'application/json')
  }

  let response: Response
  try {
    response = await fetch(url, {
      ...options,
      headers,
    })
  } catch (err) {
    // Network errors or connection refusals
    const message =
      err instanceof Error && err.name === 'AbortError'
        ? 'Request timed out. Please try again.'
        : 'Unable to connect to the CampusIQ server. Please verify the backend is running.'
    throw new ApiError(message, 0, err)
  }

  let data: unknown = null
  const contentType = response.headers.get('content-type') || ''
  if (contentType.includes('application/json')) {
    try {
      data = await response.json()
    } catch {
      data = null
    }
  } else {
    try {
      const text = await response.text()
      data = text ? { detail: text } : null
    } catch {
      data = null
    }
  }

  if (!response.ok) {
    const message = parseErrorMessage(response.status, data)
    throw new ApiError(message, response.status, data)
  }

  return data as T
}
