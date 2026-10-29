import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { apiRequest, ApiError, parseErrorMessage, getApiBaseUrl } from './apiClient'

describe('apiClient', () => {
  const originalFetch = globalThis.fetch

  beforeEach(() => {
    vi.restoreAllMocks()
  })

  afterEach(() => {
    globalThis.fetch = originalFetch
  })

  describe('getApiBaseUrl', () => {
    it('defaults to /api when env is not set', () => {
      expect(getApiBaseUrl()).toBe('/api')
    })
  })

  describe('parseErrorMessage', () => {
    it('extracts string detail message', () => {
      const msg = parseErrorMessage(400, { detail: 'File must be a PDF document' })
      expect(msg).toBe('File must be a PDF document')
    })

    it('formats FastAPI validation error array', () => {
      const msg = parseErrorMessage(422, {
        detail: [
          { loc: ['body', 'file'], msg: 'Field required', type: 'missing' },
          { loc: ['body', 'name'], msg: 'Invalid format', type: 'value_error' },
        ],
      })
      expect(msg).toBe('Field required; Invalid format')
    })

    it('provides friendly fallbacks for known HTTP status codes', () => {
      expect(parseErrorMessage(413, null)).toBe('File size exceeds the 10 MiB limit.')
      expect(parseErrorMessage(404, null)).toBe('The requested document or resource was not found.')
      expect(parseErrorMessage(503, null)).toBe(
        'The embedding model or Gemini service is temporarily unavailable.'
      )

      expect(parseErrorMessage(500, null)).toBe('An unexpected server error occurred. Please try again.')
    })
  })

  describe('apiRequest', () => {
    it('performs successful GET request and parses JSON', async () => {
      const mockData = { documents: [], total: 0 }
      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        headers: new Headers({ 'content-type': 'application/json' }),
        json: async () => mockData,
      })

      const result = await apiRequest('/documents')
      expect(result).toEqual(mockData)
      expect(globalThis.fetch).toHaveBeenCalledWith(
        '/api/documents',
        expect.objectContaining({
          headers: expect.any(Headers),
        })
      )
    })

    it('does NOT set Content-Type header when sending FormData', async () => {
      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: true,
        status: 201,
        headers: new Headers({ 'content-type': 'application/json' }),
        json: async () => ({ message: 'Uploaded' }),
      })

      const formData = new FormData()
      formData.append('file', new Blob(['test']), 'test.pdf')

      await apiRequest('/documents/upload', {
        method: 'POST',
        body: formData,
      })

      expect(globalThis.fetch).toHaveBeenCalled()
      const calls = (globalThis.fetch as ReturnType<typeof vi.fn>).mock.calls
      const headers = calls[0][1].headers as Headers
      expect(headers.has('Content-Type')).toBe(false)
      expect(headers.get('Accept')).toBe('application/json')
    })

    it('throws ApiError with parsed message on 400 Bad Request', async () => {
      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: false,
        status: 400,
        headers: new Headers({ 'content-type': 'application/json' }),
        json: async () => ({ detail: 'Only PDF documents are allowed' }),
      })

      await expect(apiRequest('/documents/upload')).rejects.toThrow(ApiError)
      await expect(apiRequest('/documents/upload')).rejects.toThrow('Only PDF documents are allowed')
    })

    it('throws ApiError on network connection failure', async () => {
      globalThis.fetch = vi.fn().mockRejectedValue(new TypeError('Failed to fetch'))

      await expect(apiRequest('/documents')).rejects.toThrow(
        'Unable to connect to the CampusIQ server'
      )
    })
  })
})
