/**
 * CampusIQ Document Service
 * Typed client methods for document management, extraction, and vector indexing.
 */

import { apiRequest } from './apiClient'
import type {
  DocumentDeleteResponse,
  DocumentListResponse,
  DocumentUploadResponse,
  IndexingSummary,
  ProcessingSummary,
} from '../types/document'

/**
 * Retrieves list of all uploaded academic documents from the backend manifest.
 */
export async function listDocuments(): Promise<DocumentListResponse> {
  return apiRequest<DocumentListResponse>('/documents', {
    method: 'GET',
  })
}

/**
 * Uploads an academic PDF document using multipart/form-data.
 * The browser automatically specifies the Content-Type boundary.
 *
 * @param file The PDF file selected by the user.
 */
export async function uploadDocument(file: File): Promise<DocumentUploadResponse> {
  const formData = new FormData()
  formData.append('file', file)

  return apiRequest<DocumentUploadResponse>('/documents/upload', {
    method: 'POST',
    body: formData,
  })
}

/**
 * Triggers PDF page-by-page text extraction and chunk generation.
 *
 * @param documentId Unique identifier of the uploaded document.
 */
export async function processDocument(documentId: string): Promise<ProcessingSummary> {
  return apiRequest<ProcessingSummary>(`/documents/${encodeURIComponent(documentId)}/process`, {
    method: 'POST',
  })
}

/**
 * Triggers dense vector embedding generation and ChromaDB indexing.
 * Requires the document to have been processed first.
 *
 * @param documentId Unique identifier of the processed document.
 */
export async function indexDocument(documentId: string): Promise<IndexingSummary> {
  return apiRequest<IndexingSummary>(`/documents/${encodeURIComponent(documentId)}/index`, {
    method: 'POST',
  })
}

/**
 * Permanently removes a document PDF, chunks, and metadata record.
 *
 * @param documentId Unique identifier of the document to delete.
 */
export async function deleteDocument(documentId: string): Promise<DocumentDeleteResponse> {
  return apiRequest<DocumentDeleteResponse>(`/documents/${encodeURIComponent(documentId)}`, {
    method: 'DELETE',
  })
}
