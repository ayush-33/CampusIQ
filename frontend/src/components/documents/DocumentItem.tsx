import React from 'react'
import {
  FileText,
  Layers,
  Database,
  Trash2,
  AlertCircle,
  CheckCircle2,
  Calendar,
  HardDrive,
} from 'lucide-react'
import { Button } from '../common/Button'
import { Badge } from '../common/Badge'
import { formatBytes, formatDate } from '../../lib/formatters'
import type { DocumentMetadata, DocumentSessionStatus } from '../../types/document'

export type DocumentActionType = 'processing' | 'indexing' | 'deleting' | null

export interface DocumentItemProps {
  document: DocumentMetadata
  sessionStatus?: DocumentSessionStatus
  currentAction: DocumentActionType
  onProcess: (id: string) => void
  onIndex: (id: string) => void
  onDelete: (document: DocumentMetadata) => void
  onDismissError: (id: string) => void
}

export const DocumentItem: React.FC<DocumentItemProps> = ({
  document,
  sessionStatus,
  currentAction,
  onProcess,
  onIndex,
  onDelete,
  onDismissError,
}) => {
  const isProcessing = currentAction === 'processing'
  const isIndexing = currentAction === 'indexing'
  const isDeleting = currentAction === 'deleting'
  const isBusy = Boolean(currentAction)

  const isProcessed = sessionStatus?.isProcessed
  const isIndexed = sessionStatus?.isIndexed
  const errorMessage = sessionStatus?.lastError

  return (
    <div className="p-3.5 sm:p-4 rounded-xl border border-slate-200/90 bg-white hover:border-slate-300 transition-colors shadow-2xs">
      {/* Top Header: Icon, Name, and Delete Button */}
      <div className="flex items-start justify-between gap-2.5 min-w-0">
        <div className="flex items-start gap-2.5 min-w-0 flex-1">
          <div className="p-2 rounded-lg bg-[#f3effe] text-purple-600 border border-purple-200/60 shrink-0 mt-0.5">
            <FileText className="w-4 h-4" />
          </div>
          <div className="min-w-0 flex-1">
            <h4
              title={document.filename}
              className="text-sm font-semibold text-slate-900 truncate"
            >
              {document.filename}
            </h4>

            {/* Metadata row: Size and Date */}
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500 mt-1">
              <span className="inline-flex items-center gap-1 shrink-0">
                <HardDrive className="w-3 h-3 text-slate-400" />
                {formatBytes(document.size_bytes)}
              </span>
              <span className="inline-flex items-center gap-1 shrink-0">
                <Calendar className="w-3 h-3 text-slate-400" />
                {formatDate(document.uploaded_at)}
              </span>
            </div>
          </div>
        </div>

        {/* Delete Trigger */}
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => onDelete(document)}
          disabled={isBusy}
          isLoading={isDeleting}
          aria-label={`Delete ${document.filename}`}
          title="Delete document"
          className="text-slate-400 hover:text-rose-600 hover:bg-rose-50 px-2 py-1 min-h-[32px] shrink-0"
        >
          <Trash2 className="w-4 h-4" />
        </Button>
      </div>

      {/* Session Status Badges */}
      <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
        {!isProcessed && !isIndexed && (
          <Badge variant="neutral" size="sm">
            Uploaded
          </Badge>
        )}

        {isProcessed && (
          <Badge
            variant="purple"
            size="sm"
            icon={<CheckCircle2 className="w-3 h-3 text-purple-600" />}
          >
            Processed ({sessionStatus?.processingSummary?.total_chunks ?? 0} chunks)
          </Badge>
        )}

        {isIndexed && (
          <Badge
            variant="success"
            size="sm"
            icon={<CheckCircle2 className="w-3 h-3 text-emerald-600" />}
          >
            Indexed in ChromaDB
          </Badge>
        )}
      </div>

      {/* Summary Details Callout (Page/Chunk/Embedding breakdown if present in session) */}
      {(sessionStatus?.processingSummary || sessionStatus?.indexingSummary) && (
        <div className="mt-2.5 p-2 rounded-lg bg-slate-50 border border-slate-200/70 text-[11px] text-slate-600 space-y-1">
          {sessionStatus?.processingSummary && (
            <div className="flex flex-wrap items-center justify-between gap-1">
              <span>Extraction:</span>
              <span className="font-medium text-slate-800">
                {sessionStatus.processingSummary.total_pages} pages •{' '}
                {sessionStatus.processingSummary.total_chunks} chunks (
                {sessionStatus.processingSummary.total_characters} chars)
              </span>
            </div>
          )}
          {sessionStatus?.indexingSummary && (
            <div className="flex flex-wrap items-center justify-between gap-1">
              <span>Vector Store:</span>
              <span className="font-medium text-slate-800">
                {sessionStatus.indexingSummary.chunks_indexed} vectors ({sessionStatus.indexingSummary.embedding_dimension}d)
              </span>
            </div>
          )}
        </div>
      )}

      {/* Document Action Error Notice */}
      {errorMessage && (
        <div
          role="alert"
          className="mt-2.5 p-2.5 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-start gap-2 animate-in fade-in"
        >
          <AlertCircle className="w-4 h-4 shrink-0 text-rose-500 mt-0.5" />
          <span className="flex-1 break-words">{errorMessage}</span>
          <button
            type="button"
            onClick={() => onDismissError(document.id)}
            className="text-rose-500 hover:text-rose-700 font-bold px-1 cursor-pointer shrink-0"
            aria-label="Dismiss error message"
          >
            ×
          </button>
        </div>
      )}

      {/* Actions Footer */}
      <div className="mt-3 pt-2.5 border-t border-slate-100 flex flex-wrap items-center justify-end gap-2">
        <Button
          type="button"
          variant={isProcessed ? 'outline' : 'secondary'}
          size="sm"
          onClick={() => onProcess(document.id)}
          disabled={isBusy}
          isLoading={isProcessing}
          leftIcon={<Layers className="w-3.5 h-3.5" />}
          title={
            isProcessed
              ? 'Re-process document to update chunks'
              : 'Extract text and create page-aware chunks'
          }
          className="flex-1 sm:flex-none text-xs"
        >
          {isProcessing ? 'Processing...' : isProcessed ? 'Re-Process' : 'Process'}
        </Button>

        <Button
          type="button"
          variant={isIndexed ? 'outline' : 'primary'}
          size="sm"
          onClick={() => onIndex(document.id)}
          disabled={isBusy}
          isLoading={isIndexing}
          leftIcon={<Database className="w-3.5 h-3.5" />}
          title={
            isIndexed
              ? 'Re-index chunks into vector store'
              : !isProcessed
                ? 'Requires document to be processed first'
                : 'Embed chunks and store in ChromaDB'
          }
          className="flex-1 sm:flex-none text-xs"
        >
          {isIndexing ? 'Indexing...' : isIndexed ? 'Re-Index' : 'Index'}
        </Button>
      </div>
    </div>
  )
}
