import React, { useState, useEffect } from 'react'
import {
  FileText,
  RotateCw,
  AlertCircle,
  CheckCircle2,
  Info,
  Layers,
  Database,
} from 'lucide-react'
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from '../common/Card'
import { Button } from '../common/Button'
import { Badge } from '../common/Badge'
import { Spinner } from '../common/Spinner'
import { DocumentUploadZone } from './DocumentUploadZone'
import { DocumentItem, type DocumentActionType } from './DocumentItem'
import { DeleteConfirmModal } from './DeleteConfirmModal'
import {
  listDocuments,
  uploadDocument,
  processDocument,
  indexDocument,
  deleteDocument,
  ApiError,
} from '../../services'
import type {
  DocumentMetadata,
  DocumentSessionStatus,
} from '../../types/document'

export const DocumentLibrary: React.FC = () => {
  // Document data and loading state
  const [documents, setDocuments] = useState<DocumentMetadata[]>([])
  const [isLoadingInitial, setIsLoadingInitial] = useState(true)
  const [isRefreshing, setIsRefreshing] = useState(false)
  const [listError, setListError] = useState<string | null>(null)

  // Upload state
  const [isUploading, setIsUploading] = useState(false)

  // Per-document action tracking (processing | indexing | deleting)
  const [actionsInProgress, setActionsInProgress] = useState<
    Record<string, DocumentActionType>
  >({})

  // Session-only processing and indexing indicators
  // NOTE: This status is intentionally session-only because the backend document-list endpoint
  // does not persist processing/indexing flags.
  const [sessionStatuses, setSessionStatuses] = useState<
    Record<string, DocumentSessionStatus>
  >({})

  // Global feedback notification banner
  const [notification, setNotification] = useState<{
    type: 'success' | 'warning' | 'error'
    message: string
  } | null>(null)

  // Delete confirmation modal state
  const [documentToDelete, setDocumentToDelete] = useState<DocumentMetadata | null>(
    null
  )

  const handleRefresh = async () => {
    setIsRefreshing(true)
    setListError(null)
    try {
      const response = await listDocuments()
      setDocuments(response.documents || [])
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Unable to load document library. Please verify the backend connection.'
      setListError(message)
    } finally {
      setIsRefreshing(false)
    }
  }

  // Initial load on mount
  useEffect(() => {
    let ignore = false
    listDocuments()
      .then((response) => {
        if (!ignore) {
          setDocuments(response.documents || [])
          setIsLoadingInitial(false)
        }
      })
      .catch((err) => {
        if (!ignore) {
          const message =
            err instanceof ApiError
              ? err.message
              : 'Unable to load document library. Please verify the backend connection.'
          setListError(message)
          setIsLoadingInitial(false)
        }
      })

    return () => {
      ignore = true
    }
  }, [])


  // Helper to update per-document action state
  const setDocumentAction = (id: string, action: DocumentActionType) => {
    setActionsInProgress((prev) => ({
      ...prev,
      [id]: action,
    }))
  }

  // Handle PDF Upload
  const handleUpload = async (file: File) => {
    setIsUploading(true)
    setNotification(null)

    try {
      const result = await uploadDocument(file)
      setNotification({
        type: 'success',
        message: `"${result.document.filename}" uploaded successfully.`,
      })

      // Refresh list after upload
      try {
        const refreshed = await listDocuments()
        setDocuments(refreshed.documents || [])
      } catch {
        setNotification({
          type: 'warning',
          message: `Document "${result.document.filename}" was uploaded, but refreshing the library list failed. Click Refresh to update.`,
        })
      }
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Failed to upload document. Please verify file format and size.'
      setNotification({
        type: 'error',
        message,
      })
    } finally {
      setIsUploading(false)
    }
  }

  // Handle Document Processing
  const handleProcess = async (documentId: string) => {
    setDocumentAction(documentId, 'processing')
    setNotification(null)

    // Clear previous error on this document
    setSessionStatuses((prev) => ({
      ...prev,
      [documentId]: {
        ...prev[documentId],
        lastError: null,
      },
    }))

    try {
      const summary = await processDocument(documentId)

      // Record processing result in session-only state
      setSessionStatuses((prev) => ({
        ...prev,
        [documentId]: {
          ...prev[documentId],
          isProcessed: true,
          processingSummary: summary,
          lastError: null,
        },
      }))

      setNotification({
        type: 'success',
        message: `"${summary.document_name}" processed into ${summary.total_chunks} chunks across ${summary.total_pages} page(s).`,
      })
    } catch (err) {
      let message = 'Failed to process document.'
      if (err instanceof ApiError) {
        if (err.status === 422) {
          message =
            'No extractable text was found. Scanned or image-only PDFs without an OCR text layer are not supported yet.'
        } else {
          message = err.message
        }
      }

      setSessionStatuses((prev) => ({
        ...prev,
        [documentId]: {
          ...prev[documentId],
          lastError: message,
        },
      }))
    } finally {
      setDocumentAction(documentId, null)
    }
  }

  // Handle Document Indexing
  const handleIndex = async (documentId: string) => {
    setDocumentAction(documentId, 'indexing')
    setNotification(null)

    // Clear previous error on this document
    setSessionStatuses((prev) => ({
      ...prev,
      [documentId]: {
        ...prev[documentId],
        lastError: null,
      },
    }))

    try {
      const summary = await indexDocument(documentId)

      // Record indexing result in session-only state
      setSessionStatuses((prev) => ({
        ...prev,
        [documentId]: {
          ...prev[documentId],
          isIndexed: true,
          indexingSummary: summary,
          lastError: null,
        },
      }))

      setNotification({
        type: 'success',
        message: `"${summary.document_name}" indexed: ${summary.chunks_indexed} vector embeddings stored in ChromaDB.`,
      })
    } catch (err) {
      let message = 'Failed to index document.'
      if (err instanceof ApiError) {
        if (err.status === 400 && err.message.toLowerCase().includes('not been processed')) {
          message =
            'This document must be processed before indexing. Please click "Process" first.'
        } else if (err.status === 503) {
          message =
            'The embedding model service is currently unavailable. Please verify backend configuration.'
        } else {
          message = err.message
        }
      }

      setSessionStatuses((prev) => ({
        ...prev,
        [documentId]: {
          ...prev[documentId],
          lastError: message,
        },
      }))
    } finally {
      setDocumentAction(documentId, null)
    }
  }

  // Trigger Deletion Modal
  const promptDelete = (doc: DocumentMetadata) => {
    setDocumentToDelete(doc)
  }

  // Confirm and Execute Deletion
  const handleConfirmDelete = async () => {
    if (!documentToDelete) return

    const docId = documentToDelete.id
    const filename = documentToDelete.filename

    setDocumentAction(docId, 'deleting')

    try {
      await deleteDocument(docId)

      // Clean session status
      setSessionStatuses((prev) => {
        const next = { ...prev }
        delete next[docId]
        return next
      })

      setNotification({
        type: 'success',
        message: `"${filename}" deleted successfully.`,
      })

      setDocumentToDelete(null)

      // Refresh document list
      try {
        const refreshed = await listDocuments()
        setDocuments(refreshed.documents || [])
      } catch {
        setNotification({
          type: 'warning',
          message: `"${filename}" was deleted, but refreshing the list failed. Click Refresh to update.`,
        })
      }
    } catch (err) {
      const message =
        err instanceof ApiError ? err.message : 'Failed to delete document from server.'
      setNotification({
        type: 'error',
        message,
      })
    } finally {
      setDocumentAction(docId, null)
      setDocumentToDelete(null)
    }
  }

  const dismissDocumentError = (id: string) => {
    setSessionStatuses((prev) => ({
      ...prev,
      [id]: {
        ...prev[id],
        lastError: null,
      },
    }))
  }

  return (
    <Card className="flex flex-col h-full min-h-0 min-w-0 overflow-hidden border-0 rounded-none shadow-none bg-white">
      {/* Workspace Header */}
      <CardHeader className="shrink-0 py-2.5 px-3.5 sm:py-3 sm:px-5 border-b border-[#f1edfa] flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="p-2 rounded-lg bg-[#f3effe] text-purple-600 shrink-0">
            <FileText className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <CardTitle>Document Library</CardTitle>
            <CardDescription className="truncate">
              Manage academic PDFs, extraction, and vector indexes
            </CardDescription>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <Badge variant="purple" size="sm">
            {documents.length} {documents.length === 1 ? 'doc' : 'docs'}
          </Badge>

          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={handleRefresh}
            disabled={isLoadingInitial || isRefreshing}
            isLoading={isRefreshing}
            aria-label="Refresh document list"
            title="Refresh document library from backend"
            className="px-2 py-1 min-h-[32px] text-slate-500 hover:text-purple-700 hover:bg-[#f3effe]"
          >
            <RotateCw className={`w-3.5 h-3.5 ${isRefreshing ? 'animate-spin' : ''}`} />
          </Button>

        </div>
      </CardHeader>

      <CardContent className="flex-1 min-h-0 flex flex-col gap-3 p-3.5 sm:p-5 min-w-0 overflow-hidden">
        {/* Session Status Notice */}
        <div className="shrink-0 p-2.5 sm:p-3 rounded-lg bg-[#faf8ff] border border-[#f1edfa] text-xs text-slate-600 flex items-start gap-2 leading-relaxed">
          <Info className="w-4 h-4 text-purple-600 shrink-0 mt-0.5" />
          <p className="min-w-0 flex-1">
            <span className="font-semibold text-slate-800">Session Status Note:</span>{' '}
            Processed and indexed badges reflect actions performed in this browser session.
            Reloading the page resets these badges, but your uploaded files remain safely stored
            on the server.
          </p>
        </div>

        {/* Global Action Notification Banner */}
        {notification && (
          <div
            role="alert"
            className={`shrink-0 p-3 rounded-xl border text-xs flex items-start gap-2.5 animate-in fade-in transition-all ${
              notification.type === 'success'
                ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                : notification.type === 'warning'
                ? 'bg-amber-50 border-amber-200 text-amber-800'
                : 'bg-rose-50 border-rose-200 text-rose-800'
            }`}
          >
            {notification.type === 'success' ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
            ) : (
              <AlertCircle
                className={`w-4 h-4 shrink-0 mt-0.5 ${
                  notification.type === 'warning' ? 'text-amber-600' : 'text-rose-600'
                }`}
              />
            )}
            <span className="flex-1 break-words leading-relaxed">{notification.message}</span>
            <button
              type="button"
              onClick={() => setNotification(null)}
              className="font-bold px-1.5 py-0.5 rounded-sm hover:opacity-75 cursor-pointer shrink-0"
              aria-label="Dismiss notification"
            >
              ×
            </button>
          </div>
        )}

        {/* PDF Drag-and-Drop & Picker Upload Zone */}
        <div className="shrink-0">
          <DocumentUploadZone onUpload={handleUpload} isUploading={isUploading} />
        </div>

        {/* Document List Section */}
        <div className="flex-1 min-h-0 flex flex-col min-w-0 overflow-hidden">
          <div className="flex items-center justify-between mb-2 shrink-0">
            <h4 className="text-xs font-semibold text-slate-700 uppercase tracking-wider">
              Uploaded Documents ({documents.length})
            </h4>
          </div>

          {/* Initial Loading State */}
          {isLoadingInitial && (
            <div className="flex-1 flex flex-col items-center justify-center py-12 text-center">
              <Spinner size="md" className="text-purple-600 mb-2" />
              <p className="text-xs text-slate-500">Loading document library...</p>
            </div>
          )}

          {/* List Load Error State */}
          {!isLoadingInitial && listError && (
            <div
              role="alert"
              className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs text-center flex flex-col items-center gap-2"
            >
              <AlertCircle className="w-5 h-5 text-rose-600" />
              <p className="font-medium">{listError}</p>
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={handleRefresh}
                className="mt-1 bg-white hover:bg-slate-50"
              >
                Retry Loading
              </Button>

            </div>
          )}

          {/* Empty State */}
          {!isLoadingInitial && !listError && documents.length === 0 && (
            <div className="flex-1 flex flex-col items-center justify-center py-10 px-4 text-center rounded-xl border border-dashed border-purple-200/80 bg-[#faf8ff]">
              <div className="w-12 h-12 rounded-xl bg-white border border-purple-100 flex items-center justify-center text-purple-400 mb-3 shadow-2xs">
                <FileText className="w-5 h-5 text-purple-500" />
              </div>
              <h5 className="text-sm font-semibold text-slate-800 tracking-tight">
                No Documents in Library
              </h5>
              <p className="text-xs text-slate-500 max-w-xs mt-1 leading-relaxed">
                Upload course syllabi, lecture notes, textbook chapters, or research papers above to start building your academic knowledge base.
              </p>
            </div>
          )}

          {/* Document Cards List */}
          {!isLoadingInitial && !listError && documents.length > 0 && (
            <div className="flex-1 min-h-0 overflow-y-auto flex flex-col gap-2.5 min-w-0 pr-1">
              {documents.map((doc) => (
                <DocumentItem
                  key={doc.id}
                  document={doc}
                  sessionStatus={sessionStatuses[doc.id]}
                  currentAction={actionsInProgress[doc.id] || null}
                  onProcess={handleProcess}
                  onIndex={handleIndex}
                  onDelete={promptDelete}
                  onDismissError={dismissDocumentError}
                />
              ))}
            </div>
          )}
        </div>
      </CardContent>

      {/* Footer Pipeline Info */}
      <CardFooter className="shrink-0 py-1.5 px-3 sm:px-4 border-t border-[#f1edfa] bg-[#faf8ff] text-[11px] text-slate-500 flex flex-wrap items-center justify-between gap-2">
        <span className="truncate">
          {documents.length} {documents.length === 1 ? 'document' : 'documents'} ready
        </span>
        <div className="flex items-center gap-2 text-slate-400 text-[10px]">
          <span className="inline-flex items-center gap-1">
            <Layers className="w-3 h-3 text-purple-600" /> PyMuPDF
          </span>
          <span>•</span>
          <span className="inline-flex items-center gap-1">
            <Database className="w-3 h-3 text-purple-600" /> ChromaDB
          </span>
        </div>
      </CardFooter>

      {/* Delete Confirmation Modal */}
      <DeleteConfirmModal
        isOpen={Boolean(documentToDelete)}
        document={documentToDelete}
        isDeleting={
          Boolean(documentToDelete) &&
          actionsInProgress[documentToDelete!.id] === 'deleting'
        }
        onConfirm={handleConfirmDelete}
        onCancel={() => setDocumentToDelete(null)}
      />
    </Card>
  )
}
