import React from 'react'
import {
  FileText,
  CheckCircle2,
  RotateCw,
  X,
  Upload,
  Layers,
  Info,
} from 'lucide-react'
import { Button } from '../common/Button'
import { Badge } from '../common/Badge'
import { Spinner } from '../common/Spinner'

export type ChatUploadStage =
  | 'queued'
  | 'uploading'
  | 'processing'
  | 'indexing'
  | 'attaching'
  | 'completed'
  | 'reused'
  | 'already_attached'
  | 'error'

export interface ChatUploadItem {
  id: string
  file: File
  targetConversationId: string
  stage: ChatUploadStage
  documentId?: string
  errorMessage?: string
  progressPercent?: number
}

export interface ChatUploadQueueProps {
  items: ChatUploadItem[]
  onRetry: (itemId: string) => void
  onDismiss: (itemId: string) => void
  onClearCompleted: () => void
  questionWaitCounts?: Record<string, number>
}

export const ChatUploadQueue: React.FC<ChatUploadQueueProps> = ({
  items,
  onRetry,
  onDismiss,
  onClearCompleted,
  questionWaitCounts,
}) => {
  if (items.length === 0) return null

  const activeCount = items.filter(
    (i) =>
      i.stage === 'queued' ||
      i.stage === 'uploading' ||
      i.stage === 'processing' ||
      i.stage === 'indexing' ||
      i.stage === 'attaching'
  ).length

  const completedCount = items.filter(
    (i) => i.stage === 'completed' || i.stage === 'reused' || i.stage === 'already_attached'
  ).length

  const errorCount = items.filter((i) => i.stage === 'error').length

  return (
    <div className="mb-3 rounded-xl border border-purple-200/80 bg-white/95 shadow-sm p-3 space-y-2.5 animate-in fade-in">
      {/* Header bar */}
      <div className="flex items-center justify-between gap-2 pb-2 border-b border-[#f1edfa]">
        <div className="flex items-center gap-2">
          <Upload className="w-4 h-4 text-purple-600" />
          <span className="text-xs font-bold text-slate-800">
            {activeCount > 0
              ? `Processing ${activeCount} Document${activeCount > 1 ? 's' : ''}...`
              : 'Chat Document Uploads'}
          </span>
          {activeCount > 0 && (
            <Badge variant="purple" size="sm">
              In Progress
            </Badge>
          )}
          {errorCount > 0 && (
            <Badge variant="destructive" size="sm">
              {errorCount} Failed
            </Badge>
          )}
        </div>

        {completedCount > 0 && (
          <button
            type="button"
            onClick={onClearCompleted}
            className="text-[11px] font-medium text-purple-600 hover:text-purple-800 cursor-pointer transition-colors"
          >
            Clear finished
          </button>
        )}
      </div>

      {/* File Item Rows */}
      <div className="max-h-48 overflow-y-auto space-y-2 pr-0.5">
        {items.map((item) => {
          const isBusy =
            item.stage === 'queued' ||
            item.stage === 'uploading' ||
            item.stage === 'processing' ||
            item.stage === 'indexing' ||
            item.stage === 'attaching'

          return (
            <div
              key={item.id}
              className="flex items-center justify-between gap-2 p-2 rounded-lg bg-[#faf8ff] border border-[#f1edfa] text-xs"
            >
              {/* File Info */}
              <div className="flex items-center gap-2 min-w-0 flex-1">
                <FileText className="w-4 h-4 text-purple-500 shrink-0" />
                <div className="min-w-0 flex-1">
                  <p className="font-semibold text-slate-800 truncate" title={item.file.name}>
                    {item.file.name}
                  </p>
                  <p className="text-[10px] text-slate-400">
                    {(item.file.size / (1024 * 1024)).toFixed(2)} MB
                  </p>
                </div>
              </div>

              {/* Status / Stage Badge */}
              <div className="flex items-center gap-2 shrink-0">
                {questionWaitCounts && questionWaitCounts[item.id] > 0 && (
                  <span
                    className="text-[10px] text-purple-700 bg-[#f3effe] border border-purple-200/80 rounded-md px-1.5 py-0.5 font-medium shrink-0"
                    title={`${questionWaitCounts[item.id]} question${questionWaitCounts[item.id] > 1 ? 's' : ''} waiting for this document`}
                  >
                    {questionWaitCounts[item.id]} waiting
                  </span>
                )}

                {item.stage === 'queued' && (
                  <Badge variant="neutral" size="sm" icon={<Spinner size="sm" className="text-slate-400" />}>
                    Queued
                  </Badge>
                )}

                {item.stage === 'uploading' && (
                  <Badge variant="purple" size="sm" icon={<Spinner size="sm" className="text-purple-600" />}>
                    Uploading...
                  </Badge>
                )}

                {item.stage === 'processing' && (
                  <Badge variant="purple" size="sm" icon={<Spinner size="sm" className="text-purple-600" />}>
                    Extracting text...
                  </Badge>
                )}

                {item.stage === 'indexing' && (
                  <Badge variant="purple" size="sm" icon={<Spinner size="sm" className="text-purple-600" />}>
                    Indexing ChromaDB...
                  </Badge>
                )}

                {item.stage === 'attaching' && (
                  <Badge variant="purple" size="sm" icon={<Spinner size="sm" className="text-purple-600" />}>
                    Attaching...
                  </Badge>
                )}

                {item.stage === 'completed' && (
                  <Badge variant="success" size="sm" icon={<CheckCircle2 className="w-3 h-3 text-emerald-600" />}>
                    {item.targetConversationId === 'staged' ? 'Ready' : 'Attached'}
                  </Badge>
                )}

                {item.stage === 'reused' && (
                  <Badge variant="success" size="sm" icon={<Layers className="w-3 h-3 text-emerald-600" />}>
                    {item.targetConversationId === 'staged' ? 'Ready' : 'Reused & Attached'}
                  </Badge>
                )}

                {item.stage === 'already_attached' && (
                  <Badge variant="warning" size="sm" icon={<Info className="w-3 h-3 text-amber-600" />}>
                    Already Attached
                  </Badge>
                )}

                {item.stage === 'error' && (
                  <div className="flex items-center gap-1.5">
                    <span
                      className="text-[11px] text-rose-600 max-w-[150px] truncate"
                      title={item.errorMessage || 'Upload failed'}
                    >
                      {item.errorMessage || 'Upload failed'}
                    </span>
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      onClick={() => onRetry(item.id)}
                      leftIcon={<RotateCw className="w-3 h-3" />}
                      className="px-2 py-0.5 text-[10px] h-6"
                    >
                      Retry
                    </Button>
                  </div>
                )}

                {/* Dismiss button */}
                <button
                  type="button"
                  onClick={() => onDismiss(item.id)}
                  disabled={isBusy}
                  className="p-1.5 rounded-lg text-slate-400 hover:text-slate-600 disabled:opacity-30 cursor-pointer min-w-[28px] min-h-[28px] flex items-center justify-center transition-colors"
                  aria-label={`Dismiss ${item.file.name}`}
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
