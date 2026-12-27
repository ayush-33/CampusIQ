import React, { useEffect, useRef } from 'react'
import {
  User,
  Sparkles,
  ShieldCheck,
  Bookmark,
  AlertTriangle,
  ChevronUp,
  FilePlus,
  BookOpen,
  FileText,
  Upload,
  RotateCw,
  AlertCircle,
} from 'lucide-react'
import { Button } from '../common/Button'
import { Badge } from '../common/Badge'
import { Spinner } from '../common/Spinner'
import { CitationsList } from '../qa/CitationsList'
import type { MessageResponse, QueuedQuestion } from '../../types/conversation'
import type { CitationItem } from '../../types/answer'

export interface MessageThreadProps {
  messages: MessageResponse[]
  isLoadingMessages: boolean
  isLoadingOlderMessages: boolean
  hasOlderMessages: boolean
  onLoadOlderMessages: () => void
  attachedDocsCount: number
  onOpenDocModal?: () => void
  onUploadClick?: () => void
  isSubmittingTurn: boolean
  queuedQuestions?: QueuedQuestion[]
  onRetryUpload?: (uploadId: string) => void
  onContinueWithoutUpload?: (questionId: string, uploadId: string) => void
  onRetryQuestion?: (questionId: string) => void
}

export const FormattedAnswerContent: React.FC<{ content: string }> = ({ content }) => {
  const docEvidenceHeader = '### Document Evidence'
  const aiExplanationHeader = '### Additional AI Explanation'

  if (content && content.includes(docEvidenceHeader) && content.includes(aiExplanationHeader)) {
    const afterDoc = content.split(docEvidenceHeader)[1] || ''
    const parts = afterDoc.split(aiExplanationHeader)
    const docText = parts[0] || ''
    const aiText = parts[1] || ''

    return (
      <div className="space-y-3 font-sans">
        {/* Document Evidence Section */}
        <div className="rounded-xl border border-[#f1edfa] bg-[#faf8ff] p-3.5 sm:p-4 space-y-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-slate-800 tracking-tight">
            <FileText className="w-3.5 h-3.5 text-purple-600" />
            <span>Document Evidence</span>
          </div>
          <div className="text-xs sm:text-sm text-slate-700 leading-relaxed whitespace-pre-wrap break-words font-sans">
            {docText.trim()}
          </div>
        </div>

        {/* Additional AI Explanation Section */}
        <div className="rounded-xl border border-[#ede8fc] bg-[#f3effe]/40 p-3.5 sm:p-4 space-y-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-purple-950 tracking-tight">
            <Sparkles className="w-3.5 h-3.5 text-purple-600" />
            <span>Additional AI Explanation</span>
          </div>
          <div className="text-xs sm:text-sm text-slate-800 leading-relaxed whitespace-pre-wrap break-words font-sans">
            {aiText.trim()}
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="text-xs sm:text-sm text-slate-800 leading-relaxed font-sans whitespace-pre-wrap break-words">
      {content}
    </div>
  )
}

export const MessageThread: React.FC<MessageThreadProps> = ({
  messages,
  isLoadingMessages,
  isLoadingOlderMessages,
  hasOlderMessages,
  onLoadOlderMessages,
  attachedDocsCount,
  onOpenDocModal,
  onUploadClick,
  isSubmittingTurn,
  queuedQuestions = [],
  onRetryUpload,
  onContinueWithoutUpload,
  onRetryQuestion,
}) => {
  const bottomRef = useRef<HTMLDivElement>(null)
  const queuedStatusesKey = queuedQuestions.map((q) => `${q.id}:${q.status}`).join('|')
  const hasExecutingQueued = queuedQuestions.some((q) => q.status === 'executing')

  // Auto-scroll to bottom when a new message is appended, turn is submitting, or question queued/updated
  useEffect(() => {
    if (!isLoadingOlderMessages && typeof bottomRef.current?.scrollIntoView === 'function') {
      bottomRef.current.scrollIntoView({ behavior: 'smooth' })
    }
  }, [messages.length, isSubmittingTurn, isLoadingOlderMessages, queuedStatusesKey])

  // Initial loading indicator
  if (isLoadingMessages && messages.length === 0) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center py-16 text-center space-y-3">
        <Spinner size="lg" className="text-purple-600" />
        <p className="text-sm font-semibold text-slate-800">Loading conversation history...</p>
        <p className="text-xs text-slate-400">Retrieving messages and verified citations...</p>
      </div>
    )
  }

  // Empty State: No messages yet and no queued questions (skip if a turn is currently starting)
  if (messages.length === 0 && queuedQuestions.length === 0 && !isSubmittingTurn) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center text-center py-10 px-4">
        <div className="w-12 h-12 rounded-2xl bg-[#f3effe] border border-[#ede8fc] flex items-center justify-center text-purple-600 mb-3 shadow-2xs">
          <BookOpen className="w-6 h-6" />
        </div>

        <h4 className="text-base sm:text-lg font-bold text-slate-900 tracking-tight">
          Academic Study Session
        </h4>
        <p className="text-xs sm:text-sm text-slate-500 max-w-md mt-1.5 leading-relaxed">
          Ask questions across your attached academic materials. Answers are strictly grounded in indexed passages with verified page citations.
        </p>

        {attachedDocsCount === 0 ? (
          <div className="mt-5 p-4 rounded-2xl bg-amber-50/70 border border-amber-200/80 text-amber-900 text-xs max-w-md flex flex-col items-center gap-2.5 shadow-2xs">
            <div className="flex items-center gap-2 font-semibold text-amber-900">
              <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0" />
              <span>No Documents Attached</span>
            </div>
            <p className="text-center text-amber-800 leading-relaxed text-[11px] sm:text-xs">
              This session currently has no attached documents. Upload PDFs directly or attach course materials from your library to enable grounded AI answers.
            </p>
            <div className="flex flex-wrap items-center justify-center gap-2 mt-1">
              {onUploadClick && (
                <Button
                  type="button"
                  variant="primary"
                  size="sm"
                  onClick={onUploadClick}
                  leftIcon={<Upload className="w-3.5 h-3.5" />}
                >
                  Upload Course PDFs
                </Button>
              )}
              {onOpenDocModal && (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={onOpenDocModal}
                  leftIcon={<FilePlus className="w-3.5 h-3.5" />}
                  className="bg-white hover:bg-amber-100/50 border-amber-300 text-amber-900"
                >
                  Attach Course Documents
                </Button>
              )}
            </div>
          </div>
        ) : (
          <div className="w-full max-w-md mt-5 grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-left">
            <div className="p-3.5 rounded-xl bg-white border border-[#f1edfa] shadow-2xs flex items-start gap-2.5">
              <ShieldCheck className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
              <div>
                <p className="text-xs font-semibold text-slate-900">Strictly Grounded</p>
                <p className="text-[11px] text-slate-500 mt-0.5 leading-normal">
                  Scoped exclusively to your {attachedDocsCount} attached document{attachedDocsCount > 1 ? 's' : ''}.
                </p>
              </div>
            </div>

            <div className="p-3.5 rounded-xl bg-white border border-[#f1edfa] shadow-2xs flex items-start gap-2.5">
              <Bookmark className="w-4 h-4 text-purple-600 shrink-0 mt-0.5" />
              <div>
                <p className="text-xs font-semibold text-slate-900">Verified Citations</p>
                <p className="text-[11px] text-slate-500 mt-0.5 leading-normal">
                  Exact page numbers, document names, and verifiable text excerpts.
                </p>
              </div>
            </div>
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="flex-1 min-h-0 flex flex-col space-y-4 sm:space-y-5 overflow-y-auto px-1 py-2">
      {/* Load Older Messages Button (Pagination) */}
      {hasOlderMessages && (
        <div className="text-center pb-2">
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={onLoadOlderMessages}
            disabled={isLoadingOlderMessages}
            isLoading={isLoadingOlderMessages}
            leftIcon={<ChevronUp className="w-3.5 h-3.5" />}
            className="text-xs text-slate-600 bg-white border-[#f1edfa] shadow-2xs hover:bg-[#faf8ff] hover:text-purple-700"
          >
            Load older messages
          </Button>
        </div>
      )}

      {/* Chronological Messages */}
      {messages.map((msg) => {
        const isUser = msg.role === 'user'

        if (isUser) {
          return (
            <div
              key={msg.id}
              className="flex items-start justify-end gap-2.5 animate-in fade-in"
            >
              <div className="max-w-[85%] sm:max-w-[75%] md:max-w-[70%] rounded-2xl rounded-tr-xs bg-[#7c3aed] text-white p-3.5 sm:p-4 shadow-xs">
                <div className="flex items-center justify-between gap-3 mb-1">
                  <span className="text-[11px] font-semibold text-purple-200 flex items-center gap-1">
                    <User className="w-3 h-3" />
                    You
                  </span>
                  <span className="text-[10px] text-purple-200/80">
                    {msg.created_at ? new Date(msg.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : ''}
                  </span>
                </div>
                <div className="text-xs sm:text-sm leading-relaxed whitespace-pre-wrap break-words font-sans text-white">
                  {msg.content}
                </div>
              </div>
            </div>
          )
        }

        // Assistant Message Card
        const citationsList: CitationItem[] = (msg.citations || []).map((c) => ({
          source_id: c.source_id,
          document_id: c.document_id,
          document_name: c.document_name,
          page_number: c.page_number,
          chunk_id: c.chunk_id,
          excerpt: c.excerpt,
        }))

        return (
          <div
            key={msg.id}
            className="flex items-start gap-2.5 sm:gap-3 animate-in fade-in"
          >
            <div className="w-7 h-7 sm:w-8 sm:h-8 rounded-xl bg-[#f3effe] border border-[#ede8fc] flex items-center justify-center text-purple-600 shrink-0 mt-0.5 shadow-2xs">
              <Sparkles className="w-4 h-4" />
            </div>

            <div className="flex-1 min-w-0 p-4 sm:p-5 rounded-2xl border border-[#f1edfa] bg-white shadow-2xs space-y-3.5">
              {/* Header */}
              <div className="flex items-center justify-between gap-2 pb-2.5 border-b border-[#f1edfa]">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-bold text-slate-900">VidyaAI</span>
                  <Badge variant="purple" size="sm">
                    Grounded Answer
                  </Badge>
                </div>
                <div className="flex items-center gap-2">
                  <Badge variant="neutral" size="sm">
                    {msg.retrieved_chunks_count} chunks analyzed
                  </Badge>
                  <span className="text-[10px] text-slate-400">
                    {msg.created_at ? new Date(msg.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : ''}
                  </span>
                </div>
              </div>

              {/* Insufficient Evidence Warning */}
              {msg.insufficient_evidence && (
                <div
                  role="alert"
                  className="p-3 rounded-xl bg-amber-50/80 border border-amber-200/80 text-amber-900 text-xs flex items-start gap-2.5 leading-relaxed"
                >
                  <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                  <div>
                    <span className="font-semibold block mb-0.5">
                      Insufficient Evidence in Attached Documents
                    </span>
                    <span>
                      The attached documents did not contain sufficient verified evidence to answer this question authoritatively. Try attaching more materials or broadening your question.
                    </span>
                  </div>
                </div>
              )}

              {/* Answer Content */}
              <FormattedAnswerContent content={msg.content} />

              {/* Citations List */}
              {citationsList.length > 0 && <CitationsList citations={citationsList} />}
            </div>
          </div>
        )
      })}

      {/* In-Flight Submitting Indicator (positioned right below the active user message) */}
      {isSubmittingTurn && !hasExecutingQueued && (
        <div className="flex items-center gap-2.5 text-xs text-purple-900 p-3 bg-[#f3effe]/60 rounded-xl border border-[#ede8fc] animate-pulse">
          <Spinner size="sm" className="text-purple-600" />
          <span>Searching attached documents & synthesizing grounded answer...</span>
        </div>
      )}

      {/* Queued Questions Waiting for Uploads or Sequential Execution (Stage 3.2E) */}
      {queuedQuestions.map((q) => (
        <div key={q.id} className="space-y-2 animate-in fade-in">
          {/* User message bubble */}
          <div className="flex items-start justify-end gap-2.5">
            <div className="max-w-[85%] sm:max-w-[75%] md:max-w-[70%] rounded-2xl rounded-tr-xs bg-[#7c3aed] text-white p-3.5 sm:p-4 shadow-xs">
              <div className="flex items-center justify-between gap-3 mb-1">
                <span className="text-[11px] font-semibold text-purple-200 flex items-center gap-1">
                  <User className="w-3 h-3" />
                  You
                </span>
                <span
                  className={
                    q.status === 'failed'
                      ? 'text-[10px] text-rose-200 font-semibold'
                      : 'text-[10px] text-purple-200/90 font-medium'
                  }
                >
                  {q.status === 'failed'
                    ? 'Failed'
                    : q.status === 'paused'
                      ? 'Paused'
                      : q.status === 'executing'
                        ? 'Processing'
                        : 'Queued'}
                </span>
              </div>
              <div className="text-xs sm:text-sm leading-relaxed whitespace-pre-wrap break-words font-sans text-white">
                {q.question}
              </div>
            </div>
          </div>

          {/* Status Indicator / Controls */}
          {q.status === 'pending' && (
            <div className="flex items-center gap-2 text-xs text-amber-900 bg-amber-50/90 border border-amber-200 rounded-xl p-2.5 max-w-[85%] sm:max-w-[75%] ml-auto shadow-2xs">
              <Spinner size="sm" className="text-amber-600" />
              <span>
                {q.requiredUploadIds.length > 0
                  ? 'Queued — Waiting for document upload & indexing to complete...'
                  : 'Queued — Waiting for previous turn to finish...'}
              </span>
            </div>
          )}

          {q.status === 'executing' && (
            <div className="flex items-center gap-2 text-xs text-purple-900 bg-[#f3effe] border border-[#ede8fc] rounded-xl p-2.5 max-w-[85%] sm:max-w-[75%] ml-auto animate-pulse">
              <Spinner size="sm" className="text-purple-600" />
              <span>Synthesizing grounded answer with citations...</span>
            </div>
          )}

          {q.status === 'paused' && (
            <div
              role="alert"
              className="p-3 rounded-xl bg-amber-50/90 border border-amber-200/80 text-amber-950 text-xs space-y-2 max-w-[85%] sm:max-w-[75%] ml-auto shadow-2xs"
            >
              <div className="flex items-center gap-2 font-semibold text-amber-900">
                <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0" />
                <span>
                  Upload paused: {q.failedDocName ? `"${q.failedDocName}" failed` : 'Document upload failed'} ({q.errorMessage || 'Error'}).
                </span>
              </div>
              <p className="text-[11px] text-amber-800 leading-normal">
                You can retry uploading the document or continue asking without this document.
              </p>
              <div className="flex flex-wrap items-center gap-2 pt-1">
                {q.failedUploadId && onRetryUpload && (
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => onRetryUpload(q.failedUploadId!)}
                    leftIcon={<RotateCw className="w-3 h-3" />}
                    className="bg-white hover:bg-amber-100/50 text-amber-900 border-amber-300 text-xs h-7"
                  >
                    Retry Upload
                  </Button>
                )}
                {q.failedUploadId && onContinueWithoutUpload && (
                  <Button
                    type="button"
                    size="sm"
                    variant="ghost"
                    onClick={() => onContinueWithoutUpload(q.id, q.failedUploadId!)}
                    className="text-xs text-amber-900 hover:text-amber-950 hover:bg-amber-100 h-7"
                  >
                    Continue without this document
                  </Button>
                )}
              </div>
            </div>
          )}

          {q.status === 'failed' && (
            <div
              role="alert"
              className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center justify-between gap-2 max-w-[85%] sm:max-w-[75%] ml-auto"
            >
              <div className="flex items-center gap-2 min-w-0">
                <AlertCircle className="w-4 h-4 text-rose-600 shrink-0" />
                <span className="truncate">{q.errorMessage || 'Failed to submit question.'}</span>
              </div>
              {onRetryQuestion && (
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => onRetryQuestion(q.id)}
                  leftIcon={<RotateCw className="w-3 h-3" />}
                  className="bg-white text-xs h-7 shrink-0"
                >
                  Retry Question
                </Button>
              )}
            </div>
          )}
        </div>
      ))}

      <div ref={bottomRef} />
    </div>
  )
}

