import React, { useState, useEffect, useRef, useCallback } from 'react'
import {
  Sparkles,
  Search,
  Send,
  AlertCircle,
  AlertTriangle,
  RotateCw,
  Sliders,
  Filter,
  X,
  Layers,
  FileText,
  Plus,
  ShieldCheck,
  GraduationCap,
  Paperclip,
  ChevronDown,
} from 'lucide-react'
import { Card, CardContent, CardFooter } from '../common/Card'
import { Button } from '../common/Button'
import { Badge } from '../common/Badge'
import { Spinner } from '../common/Spinner'
import { CitationsList } from './CitationsList'
import { SearchResultsList } from './SearchResultsList'
import { MessageThread, FormattedAnswerContent } from '../conversations/MessageThread'
import { ConversationDocumentModal } from '../conversations/ConversationDocumentModal'
import { ChatUploadQueue, type ChatUploadItem } from '../conversations/ChatUploadQueue'
import { ChatUploadDropzoneOverlay } from '../conversations/ChatUploadDropzone'
import { useConversationSafe } from '../../context/ConversationContext'
import {
  askQuestion,
  searchDocuments,
  listDocuments,
  uploadDocument,
  processDocument,
  indexDocument,
  ApiError,
} from '../../services'
import type { AskResponse, AnswerMode } from '../../types/answer'
import type { SearchResponse } from '../../types/retrieval'
import type { DocumentMetadata } from '../../types/document'
import type { QueuedQuestion } from '../../types/conversation'
import { cn } from '../../lib/utils'

export type QAMode = 'ask' | 'search'

export const STORAGE_KEY_ANSWER_MODE = 'vidyaai_answer_mode'

/**
 * Optional browser-side SHA-256 calculation for fast deduplication check.
 * Falls back safely to null if crypto.subtle is unavailable in the environment.
 */
async function computeSha256(file: File): Promise<string | null> {
  try {
    if (typeof window === 'undefined' || !window.crypto?.subtle) {
      return null
    }
    const buffer = await file.arrayBuffer()
    const hashBuffer = await crypto.subtle.digest('SHA-256', buffer)
    const hashArray = Array.from(new Uint8Array(hashBuffer))
    return hashArray.map((b) => b.toString(16).padStart(2, '0')).join('')
  } catch {
    return null
  }
}

export const QuestionWorkspace: React.FC = () => {
  const convContext = useConversationSafe()
  const activeConvIdRef = useRef<string | null>(convContext?.activeConversationId ?? null)
  useEffect(() => {
    activeConvIdRef.current = convContext?.activeConversationId ?? null
  }, [convContext?.activeConversationId])
  const [mode, setMode] = useState<QAMode>('ask')

  // Answer Mode State (Default: document_plus_explanation)
  const [answerMode, setAnswerMode] = useState<AnswerMode>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY_ANSWER_MODE)
      if (
        saved === 'strict_document' ||
        saved === 'document_plus_explanation' ||
        saved === 'general_tutor'
      ) {
        return saved as AnswerMode
      }
    } catch {
      // ignore
    }
    return 'document_plus_explanation'
  })

  const handleAnswerModeChange = (newMode: AnswerMode) => {
    setAnswerMode(newMode)
    try {
      localStorage.setItem(STORAGE_KEY_ANSWER_MODE, newMode)
    } catch {
      // ignore
    }
  }

  // Available library documents and multi-selection state for Search mode
  const [documents, setDocuments] = useState<DocumentMetadata[]>([])
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([])
  const [isMultiSelectOpen, setIsMultiSelectOpen] = useState(false)
  const [isDocModalOpen, setIsDocModalOpen] = useState(false)

  // Ask VidyaAI State
  const [askQuery, setAskQuery] = useState('')
  const [askTopK, setAskTopK] = useState(5)
  const [isAsking, setIsAsking] = useState(false)
  const [askResponse, setAskResponse] = useState<AskResponse | null>(null)
  const [askError, setAskError] = useState<string | null>(null)

  // Semantic Search State
  const [searchQuery, setSearchQuery] = useState('')
  const [searchTopK, setSearchTopK] = useState(5)
  const [isSearching, setIsSearching] = useState(false)
  const [searchResponse, setSearchResponse] = useState<SearchResponse | null>(null)
  const [searchError, setSearchError] = useState<string | null>(null)

  // Client validation error for input
  const [inputValidationError, setInputValidationError] = useState<string | null>(null)

  // Configuration controls collapsible state (expanded by default for immediate access)
  const [isConfigExpanded, setIsConfigExpanded] = useState(true)

  // Chat Upload State
  const [uploadQueue, setUploadQueue] = useState<ChatUploadItem[]>([])
  const [isDragOverChat, setIsDragOverChat] = useState(false)
  const dragCounterRef = useRef(0)
  const chatFileInputRef = useRef<HTMLInputElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // Auto-resize textarea to fit multi-line content up to a max-height of 144px (~6 lines)
  useEffect(() => {
    const textarea = textareaRef.current
    if (!textarea) return

    textarea.style.height = 'auto'
    const nextHeight = Math.min(textarea.scrollHeight, 144)
    textarea.style.height = `${Math.max(nextHeight, 36)}px`
  }, [askQuery, searchQuery, mode])

  const handleComposerKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter') {
      if (e.shiftKey) {
        // Shift + Enter: allow natural newline insertion
        return
      }
      // Plain Enter: submit question or search
      e.preventDefault()
      if (mode === 'ask') {
        handleAsk()
      } else {
        handleSearch()
      }
    }
  }

  // Stage 3.2E: Asynchronous Question Submission Queue
  const [questionQueue, setQuestionQueue] = useState<QueuedQuestion[]>([])
  const [, setQueueWakeup] = useState(0)
  const isQueueProcessingRef = useRef(false)
  const isImmediateSubmitInFlightRef = useRef(false)
  const lastSubmissionRef = useRef<{ text: string; target: string; at: number } | null>(null)

  // Upload Pipeline: processes a single upload queue item
  const processUploadItem = useCallback(
    async (item: ChatUploadItem) => {
      // 1. Client-side Validation: PDF check and size limit (10MB)
      const isPdf =
        item.file.name.toLowerCase().endsWith('.pdf') || item.file.type === 'application/pdf'
      if (!isPdf) {
        setUploadQueue((prev) =>
          prev.map((q) =>
            q.id === item.id
              ? { ...q, stage: 'error', errorMessage: 'Only PDF files are supported.' }
              : q
          )
        )
        return
      }

      if (item.file.size > 10 * 1024 * 1024) {
        setUploadQueue((prev) =>
          prev.map((q) =>
            q.id === item.id
              ? { ...q, stage: 'error', errorMessage: 'File exceeds 10MB limit.' }
              : q
          )
        )
        return
      }

      // Compute client-side SHA-256 hash (fast browser optimization)
      const fileHash = await computeSha256(item.file)

      // 2. Check if already attached in target conversation based on content identity
      if (item.targetConversationId === 'staged') {
        const isAlreadyStaged = documents.some((d) => {
          if (selectedDocIds.includes(d.id)) {
            if (fileHash && d.sha256_hash) {
              return d.sha256_hash === fileHash
            }
            if (!d.sha256_hash) {
              return d.filename.toLowerCase() === item.file.name.toLowerCase()
            }
          }
          return false
        })
        if (isAlreadyStaged) {
          setUploadQueue((prev) =>
            prev.map((q) => (q.id === item.id ? { ...q, stage: 'already_attached' } : q))
          )
          return
        }
      } else if (
        convContext?.activeConversationId === item.targetConversationId &&
        convContext.attachedDocuments.some((d) => {
          if (fileHash && d.sha256_hash) {
            return d.sha256_hash === fileHash
          }
          if (!d.sha256_hash) {
            return d.filename.toLowerCase() === item.file.name.toLowerCase()
          }
          return false
        })
      ) {
        setUploadQueue((prev) =>
          prev.map((q) => (q.id === item.id ? { ...q, stage: 'already_attached' } : q))
        )
        return
      }

      // 3. Central Library Reuse Check: Avoid re-uploading/re-indexing existing indexed documents
      let libraryDocs = documents
      try {
        const freshRes = await listDocuments()
        if (freshRes.documents) {
          libraryDocs = freshRes.documents
          setDocuments(libraryDocs)
        }
      } catch {
        // Fallback to local documents state
      }

      const existingDoc = libraryDocs.find((d) => {
        if (fileHash && d.sha256_hash) {
          return (
            d.sha256_hash === fileHash &&
            (d.indexing_status === 'completed' || !d.indexing_status)
          )
        }
        if (!d.sha256_hash) {
          return (
            d.filename.toLowerCase() === item.file.name.toLowerCase() &&
            (d.indexing_status === 'completed' || !d.indexing_status)
          )
        }
        return false
      })

      if (existingDoc) {
        // Document already exists in library!
        if (item.targetConversationId === 'staged') {
          setSelectedDocIds((prev) =>
            prev.includes(existingDoc.id) ? prev : [...prev, existingDoc.id]
          )
          setUploadQueue((prev) =>
            prev.map((q) =>
              q.id === item.id
                ? { ...q, stage: 'reused', documentId: existingDoc.id }
                : q
            )
          )
          return
        }

        // Directly attach to target session without re-indexing
        setUploadQueue((prev) =>
          prev.map((q) =>
            q.id === item.id ? { ...q, stage: 'attaching', documentId: existingDoc.id } : q
          )
        )

        try {
          if (convContext) {
            await convContext.attachDocument(existingDoc.id, item.targetConversationId)
          }
          setUploadQueue((prev) =>
            prev.map((q) => (q.id === item.id ? { ...q, stage: 'reused' } : q))
          )
        } catch (err) {
          const msg =
            err instanceof ApiError
              ? err.message
              : err instanceof Error
                ? err.message
                : 'Failed to attach existing document.'
          setUploadQueue((prev) =>
            prev.map((q) => (q.id === item.id ? { ...q, stage: 'error', errorMessage: msg } : q))
          )
        }
        return
      }

      // 4. Standard Lifecycle: upload -> process -> index -> attach to target conversation
      let docId = item.documentId
      try {
        if (!docId) {
          setUploadQueue((prev) =>
            prev.map((q) => (q.id === item.id ? { ...q, stage: 'uploading' } : q))
          )
          const uploadRes = await uploadDocument(item.file)
          docId = uploadRes.document.id
          setUploadQueue((prev) =>
            prev.map((q) => (q.id === item.id ? { ...q, documentId: docId } : q))
          )

          // Check if backend recognized this content as already indexed (authoritative deduplication)
          const isAlreadyCompleted =
            uploadRes.document.indexing_status === 'completed' ||
            uploadRes.message.toLowerCase().includes('already')

          if (isAlreadyCompleted) {
            if (item.targetConversationId === 'staged') {
              setSelectedDocIds((prev) =>
                prev.includes(docId!) ? prev : [...prev, docId!]
              )
              setUploadQueue((prev) =>
                prev.map((q) => (q.id === item.id ? { ...q, stage: 'reused', documentId: docId } : q))
              )
              return
            }
            setUploadQueue((prev) =>
              prev.map((q) => (q.id === item.id ? { ...q, stage: 'attaching' } : q))
            )
            if (convContext) {
              await convContext.attachDocument(docId, item.targetConversationId)
            }
            setUploadQueue((prev) =>
              prev.map((q) => (q.id === item.id ? { ...q, stage: 'reused' } : q))
            )
            return
          }
        }

        // Text Extraction & Chunking
        setUploadQueue((prev) =>
          prev.map((q) => (q.id === item.id ? { ...q, stage: 'processing' } : q))
        )
        await processDocument(docId)

        // Vector Indexing into ChromaDB
        setUploadQueue((prev) =>
          prev.map((q) => (q.id === item.id ? { ...q, stage: 'indexing' } : q))
        )
        await indexDocument(docId)

        // Sync Document Library state
        try {
          const refreshed = await listDocuments()
          if (refreshed.documents) setDocuments(refreshed.documents)
        } catch {
          // Non-blocking
        }

        // Attach to target session strictly after successful indexing
        if (item.targetConversationId === 'staged') {
          setSelectedDocIds((prev) =>
            prev.includes(docId!) ? prev : [...prev, docId!]
          )
          setUploadQueue((prev) =>
            prev.map((q) => (q.id === item.id ? { ...q, stage: 'completed', documentId: docId } : q))
          )
        } else {
          setUploadQueue((prev) =>
            prev.map((q) => (q.id === item.id ? { ...q, stage: 'attaching' } : q))
          )
          if (convContext) {
            await convContext.attachDocument(docId, item.targetConversationId)
          }
          setUploadQueue((prev) =>
            prev.map((q) => (q.id === item.id ? { ...q, stage: 'completed' } : q))
          )
        }
      } catch (err) {
        const msg =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : 'Failed to upload/index document.'
        setUploadQueue((prev) =>
          prev.map((q) =>
            q.id === item.id ? { ...q, stage: 'error', errorMessage: msg, documentId: docId } : q
          )
        )
      }
    },
    [convContext, documents, selectedDocIds]
  )

  // Enqueue single or multiple files
  const handleFilesQueue = useCallback(
    (files: FileList | File[]) => {
      const targetId = convContext?.activeConversationId || 'staged'
      const newItems: ChatUploadItem[] = Array.from(files).map((file) => ({
        id: `upload-${Date.now()}-${Math.random().toString(36).substring(2, 9)}`,
        file,
        targetConversationId: targetId,
        stage: 'queued',
      }))

      setUploadQueue((prev) => [...prev, ...newItems])
      newItems.forEach((item) => {
        processUploadItem(item)
      })
    },
    [convContext?.activeConversationId, processUploadItem]
  )

  // Drag-and-drop handlers
  const handleDragEnter = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (mode !== 'ask') return
    dragCounterRef.current += 1
    if (e.dataTransfer.items && e.dataTransfer.items.length > 0) {
      setIsDragOverChat(true)
    }
  }

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (mode !== 'ask') return
  }

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    if (mode !== 'ask') return
    dragCounterRef.current -= 1
    if (dragCounterRef.current <= 0) {
      dragCounterRef.current = 0
      setIsDragOverChat(false)
    }
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    e.stopPropagation()
    dragCounterRef.current = 0
    setIsDragOverChat(false)
    if (mode !== 'ask') return

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFilesQueue(e.dataTransfer.files)
    }
  }

  // Retry failed upload item
  const handleRetryUpload = useCallback(
    (itemId: string) => {
      setUploadQueue((prev) =>
        prev.map((item) => {
          if (item.id === itemId) {
            const resetItem: ChatUploadItem = {
              ...item,
              stage: 'queued',
              errorMessage: undefined,
            }
            setTimeout(() => {
              processUploadItem(resetItem)
            }, 0)
            return resetItem
          }
          return item
        })
      )

      // Unpause any questions that were waiting on this upload
      setQuestionQueue((prev) =>
        prev.map((q) =>
          q.failedUploadId === itemId
            ? {
              ...q,
              status: 'pending',
              failedUploadId: undefined,
              failedDocName: undefined,
              errorMessage: undefined,
            }
            : q
        )
      )
    },
    [processUploadItem]
  )

  // Stage 3.2E: Continue question without a failed upload
  const handleContinueWithoutUpload = useCallback(
    (questionId: string, uploadId: string) => {
      setQuestionQueue((prev) =>
        prev.map((q) => {
          if (q.id === questionId) {
            const nextRequired = q.requiredUploadIds.filter((id) => id !== uploadId)
            return {
              ...q,
              requiredUploadIds: nextRequired,
              failedUploadId: q.failedUploadId === uploadId ? undefined : q.failedUploadId,
              failedDocName: q.failedUploadId === uploadId ? undefined : q.failedDocName,
              errorMessage: q.failedUploadId === uploadId ? undefined : q.errorMessage,
              status: 'pending' as const,
            }
          }
          return q
        })
      )
    },
    []
  )

  // Stage 3.2E: Retry a question that failed submission
  const handleRetryQuestion = useCallback((questionId: string) => {
    setQuestionQueue((prev) =>
      prev.map((q) =>
        q.id === questionId
          ? { ...q, status: 'pending', errorMessage: undefined }
          : q
      )
    )
  }, [])

  // Dismiss item from queue
  const handleDismissUpload = useCallback((itemId: string) => {
    setUploadQueue((prev) => prev.filter((i) => i.id !== itemId))
    // Also remove from any dependent queued questions
    setQuestionQueue((prev) =>
      prev.map((q) => {
        if (q.requiredUploadIds.includes(itemId)) {
          const nextRequired = q.requiredUploadIds.filter((id) => id !== itemId)
          return {
            ...q,
            requiredUploadIds: nextRequired,
            failedUploadId: q.failedUploadId === itemId ? undefined : q.failedUploadId,
            failedDocName: q.failedUploadId === itemId ? undefined : q.failedDocName,
            errorMessage: q.failedUploadId === itemId ? undefined : q.errorMessage,
            status: (q.failedUploadId === itemId ? 'pending' : q.status) as any,
          }
        }
        return q
      })
    )
  }, [])

  // Clear all finished/reused items
  const handleClearCompletedUploads = useCallback(() => {
    setUploadQueue((prev) =>
      prev.filter(
        (i) => i.stage !== 'completed' && i.stage !== 'reused' && i.stage !== 'already_attached'
      )
    )
  }, [])

  // Waiting question count per upload item for visual badge
  const questionWaitCounts = React.useMemo(() => {
    const counts: Record<string, number> = {}
    questionQueue.forEach((q) => {
      q.requiredUploadIds.forEach((uid) => {
        counts[uid] = (counts[uid] || 0) + 1
      })
    })
    return counts
  }, [questionQueue])

  // Load available documents for filter dropdown
  useEffect(() => {
    let ignore = false
    listDocuments()
      .then((res) => {
        if (!ignore && res.documents) {
          setDocuments(res.documents)
        }
      })
      .catch(() => {
        // Non-blocking: filter will simply show "All Documents"
      })
    return () => {
      ignore = true
    }
  }, [])

  // Handle Ask Submission
  const handleAsk = async (e?: React.FormEvent) => {
    if (e) e.preventDefault()
    setInputValidationError(null)

    const trimmed = askQuery.trim()
    if (!trimmed) {
      setInputValidationError('Please enter a question.')
      return
    }

    if (trimmed.length > 1000) {
      setInputValidationError('Question cannot exceed 1000 characters.')
      return
    }

    const submittedQuestion = trimmed

    // Multi-turn conversation mode (with active ConversationContext)
    if (convContext) {
      const currentTarget = convContext.activeConversationId || 'staged'

      // Synchronous duplicate-submission guard (prevents rapid double-Enter / double-click bounce)
      const now = Date.now()
      if (
        lastSubmissionRef.current &&
        lastSubmissionRef.current.text === submittedQuestion &&
        lastSubmissionRef.current.target === currentTarget &&
        now - lastSubmissionRef.current.at < 400
      ) {
        setAskQuery('')
        return
      }
      lastSubmissionRef.current = { text: submittedQuestion, target: currentTarget, at: now }

      const submittedDocIds = selectedDocIds.length > 0 ? [...selectedDocIds] : undefined

      // Clear input & staged selection immediately after capturing values so user can keep typing
      setAskQuery('')
      setSelectedDocIds([])

      const activeUploadsForTarget = uploadQueue.filter((item) => {
        const isTarget =
          item.targetConversationId === currentTarget ||
          (!item.targetConversationId && currentTarget === 'staged')
        return (
          isTarget &&
          (item.stage === 'queued' ||
            item.stage === 'uploading' ||
            item.stage === 'processing' ||
            item.stage === 'indexing' ||
            item.stage === 'attaching' ||
            item.stage === 'error')
        )
      })

      // If there are uploads in progress OR questions already queued OR turn is submitting:
      if (
        activeUploadsForTarget.length > 0 ||
        questionQueue.length > 0 ||
        convContext.isSubmittingTurn ||
        isQueueProcessingRef.current ||
        isImmediateSubmitInFlightRef.current
      ) {
        const failedUpload = activeUploadsForTarget.find((i) => i.stage === 'error')
        const requiredUploadIds = activeUploadsForTarget.map((i) => i.id)

        const newQueuedQuestion: QueuedQuestion = {
          id: `queue-${Date.now()}-${Math.random().toString(36).substring(2, 9)}`,
          conversationId: currentTarget,
          question: submittedQuestion,
          topK: askTopK,
          answerMode,
          documentIds: submittedDocIds,
          status: failedUpload ? 'paused' : 'pending',
          requiredUploadIds,
          failedUploadId: failedUpload?.id,
          failedDocName: failedUpload?.file.name,
          errorMessage: failedUpload?.errorMessage,
          createdAt: new Date().toISOString(),
        }

        setQuestionQueue((prev) => [...prev, newQueuedQuestion])
        return
      }

      // No in-flight uploads, empty queue, and idle: immediate submission
      isImmediateSubmitInFlightRef.current = true
      try {
        const response = submittedDocIds
          ? await convContext.submitTurn(submittedQuestion, askTopK, answerMode, submittedDocIds)
          : await convContext.submitTurn(submittedQuestion, askTopK, answerMode)

        const resultingConvId =
          response?.conversation_id ||
          convContext.getActiveConversationId?.() ||
          activeConvIdRef.current
        if (currentTarget === 'staged' && resultingConvId) {
          setQuestionQueue((prev) =>
            prev.map((item) =>
              item.conversationId === 'staged'
                ? { ...item, conversationId: resultingConvId }
                : item
            )
          )
          setUploadQueue((prev) =>
            prev.map((item) =>
              item.targetConversationId === 'staged'
                ? { ...item, targetConversationId: resultingConvId }
                : item
            )
          )
        }

        handleClearCompletedUploads()
      } catch (err) {
        const msg =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : 'Failed to submit question.'

        // Resolve conversation ID synchronously in case lazy creation succeeded before failure
        const resolvedConvId =
          convContext.getActiveConversationId?.() || activeConvIdRef.current
        const fallbackConvId = resolvedConvId || currentTarget
        if (currentTarget === 'staged' && resolvedConvId) {
          setUploadQueue((prev) =>
            prev.map((item) =>
              item.targetConversationId === 'staged'
                ? { ...item, targetConversationId: resolvedConvId }
                : item
            )
          )
        }
        setQuestionQueue((prev) => [
          ...prev.map((item) =>
            currentTarget === 'staged' && resolvedConvId && item.conversationId === 'staged'
              ? { ...item, conversationId: resolvedConvId }
              : item
          ),
          {
            id: `failed-${Date.now()}-${Math.random().toString(36).substring(2, 9)}`,
            conversationId: fallbackConvId,
            question: submittedQuestion,
            topK: askTopK,
            answerMode,
            documentIds: submittedDocIds,
            requiredUploadIds: [],
            status: 'failed',
            errorMessage: msg,
            createdAt: new Date().toISOString(),
          },
        ])
        convContext.clearTurnError()
      } finally {
        isImmediateSubmitInFlightRef.current = false
        setQueueWakeup((n) => n + 1)
      }
      return
    }

    // Standalone fallback (when outside ConversationProvider)
    setIsAsking(true)
    setAskError(null)

    try {
      const singleDocId = selectedDocIds.length === 1 ? selectedDocIds[0] : null
      const isMulti = selectedDocIds.length > 1
      const response = await askQuestion({
        question: submittedQuestion,
        top_k: askTopK,
        document_id: singleDocId,
        ...(isMulti ? { document_ids: selectedDocIds } : {}),
        answer_mode: answerMode,
      })
      setAskResponse(response)
      setAskQuery((current) => (current.trim() === submittedQuestion ? '' : current))
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Unable to generate answer. Please verify backend and Gemini API connection.'
      setAskError(message)
    } finally {
      setIsAsking(false)
    }
  }

  // Stage 3.2E: Queue Processor - executes pending questions when required uploads are ready
  useEffect(() => {
    if (mode !== 'ask' || !convContext) return
    if (
      isQueueProcessingRef.current ||
      isImmediateSubmitInFlightRef.current ||
      convContext.isSubmittingTurn
    ) {
      return
    }

    // 1. Check if any pending question needs to be paused because an upload failed
    questionQueue.forEach((q) => {
      if (q.status === 'pending') {
        const failedUpload = uploadQueue.find(
          (u) => q.requiredUploadIds.includes(u.id) && u.stage === 'error'
        )
        if (failedUpload) {
          setQuestionQueue((prev) =>
            prev.map((item) =>
              item.id === q.id
                ? {
                  ...item,
                  status: 'paused',
                  failedUploadId: failedUpload.id,
                  failedDocName: failedUpload.file.name,
                  errorMessage: failedUpload.errorMessage || 'Upload failed',
                }
                : item
            )
          )
        }
      }
    })

    // 2. Find head pending question whose required uploads are all ready
    const nextQuestion = questionQueue.find((q) => {
      if (q.status !== 'pending') return false

      const hasUnfinishedUpload = q.requiredUploadIds.some((uploadId) => {
        const uploadItem = uploadQueue.find((u) => u.id === uploadId)
        if (!uploadItem) return false
        return (
          uploadItem.stage === 'queued' ||
          uploadItem.stage === 'uploading' ||
          uploadItem.stage === 'processing' ||
          uploadItem.stage === 'indexing' ||
          uploadItem.stage === 'attaching' ||
          uploadItem.stage === 'error'
        )
      })

      return !hasUnfinishedUpload
    })

    if (!nextQuestion) return

    isQueueProcessingRef.current = true
    const currentQuestion = nextQuestion

    // Mark as executing in state
    setQuestionQueue((prev) =>
      prev.map((item) =>
        item.id === currentQuestion.id ? { ...item, status: 'executing' } : item
      )
    )

    const execute = async () => {
      try {
        const response = await convContext.submitTurn(
          currentQuestion.question,
          currentQuestion.topK,
          currentQuestion.answerMode,
          currentQuestion.documentIds,
          currentQuestion.conversationId,
          true // skipOptimisticUserMsg
        )

        const resultingConvId =
          response?.conversation_id ||
          convContext.getActiveConversationId?.() ||
          activeConvIdRef.current
        if (currentQuestion.conversationId === 'staged' && resultingConvId) {
          setUploadQueue((prev) =>
            prev.map((item) =>
              item.targetConversationId === 'staged'
                ? { ...item, targetConversationId: resultingConvId }
                : item
            )
          )
        }

        // Release lock & atomically migrate + remove completed item so next queued turn triggers cleanly
        isQueueProcessingRef.current = false
        setQuestionQueue((prev) => {
          const remaining = prev
            .filter((item) => item.id !== currentQuestion.id)
            .map((item) =>
              currentQuestion.conversationId === 'staged' &&
              resultingConvId &&
              item.conversationId === 'staged'
                ? { ...item, conversationId: resultingConvId }
                : item
            )
          if (remaining.length === 0) {
            handleClearCompletedUploads()
          }
          return remaining
        })
      } catch (err) {
        const msg =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : 'Failed to submit question.'
        const resolvedConvId =
          convContext.getActiveConversationId?.() || activeConvIdRef.current
        if (currentQuestion.conversationId === 'staged' && resolvedConvId) {
          setUploadQueue((prev) =>
            prev.map((item) =>
              item.targetConversationId === 'staged'
                ? { ...item, targetConversationId: resolvedConvId }
                : item
            )
          )
        }
        isQueueProcessingRef.current = false
        setQuestionQueue((prev) =>
          prev.map((item) => {
            const migrated =
              currentQuestion.conversationId === 'staged' &&
              resolvedConvId &&
              item.conversationId === 'staged'
                ? { ...item, conversationId: resolvedConvId }
                : item
            return item.id === currentQuestion.id
              ? { ...migrated, status: 'failed', errorMessage: msg }
              : migrated
          })
        )
      } finally {
        isQueueProcessingRef.current = false
        setQueueWakeup((n) => n + 1)
      }
    }

    execute()
  }, [
    questionQueue,
    uploadQueue,
    convContext,
    mode,
    handleClearCompletedUploads,
  ])

  // Handle Search Submission
  const handleSearch = async (e?: React.FormEvent) => {
    if (e) e.preventDefault()
    setInputValidationError(null)

    const trimmed = searchQuery.trim()
    if (!trimmed) {
      setInputValidationError('Please enter a search query.')
      return
    }

    if (trimmed.length > 1000) {
      setInputValidationError('Query cannot exceed 1000 characters.')
      return
    }

    const submittedQuery = trimmed
    setIsSearching(true)
    setSearchError(null)

    try {
      const singleDocId = selectedDocIds.length === 1 ? selectedDocIds[0] : null
      const isMulti = selectedDocIds.length > 1
      const response = await searchDocuments({
        query: submittedQuery,
        top_k: searchTopK,
        document_id: singleDocId,
        ...(isMulti ? { document_ids: selectedDocIds } : {}),
      })
      setSearchResponse(response)
      setSearchQuery((current) => (current.trim() === submittedQuery ? '' : current))
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Unable to execute semantic search. Please verify backend vector store connection.'
      setSearchError(message)
    } finally {
      setIsSearching(false)
    }
  }

  const isCurrentBusy =
    mode === 'ask'
      ? convContext
        ? convContext.isSubmittingTurn
        : isAsking
      : isSearching

  // Stage 3.2E: Check if active uploads are in progress for the current conversation target
  const hasActiveUploads =
    mode === 'ask' &&
    uploadQueue.some((item) => {
      const isRelevant = convContext?.activeConversationId
        ? item.targetConversationId === convContext.activeConversationId
        : !item.targetConversationId || item.targetConversationId === 'staged'

      if (!isRelevant) return false

      return (
        item.stage === 'queued' ||
        item.stage === 'uploading' ||
        item.stage === 'processing' ||
        item.stage === 'indexing' ||
        item.stage === 'attaching'
      )
    })

  // Combobox value mapping for backward compatibility with single-doc tests
  const selectValue =
    selectedDocIds.length === 1
      ? selectedDocIds[0]
      : selectedDocIds.length > 1
        ? '__multi__'
        : ''

  return (
    <Card className="flex flex-col h-full min-h-0 min-w-0 overflow-hidden border-0 rounded-none shadow-none bg-white">
      <CardContent
        className="relative flex-1 min-h-0 flex flex-col p-2.5 sm:p-3.5 gap-2 min-w-0 overflow-hidden bg-white"
        onDragEnter={handleDragEnter}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
      >
        <ChatUploadDropzoneOverlay isDragOver={isDragOverChat} />

        {/* Compact Controls Toolbar */}
        <div className="shrink-0 flex flex-col gap-1.5 p-2 sm:p-2.5 rounded-xl bg-[#faf8ff] border border-[#f1edfa] text-xs">
          {/* Main Toolbar Row: Mode Switcher + Document Controls + Settings Toggle */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            {/* Segmented Mode Switcher */}
            <div className="flex p-0.5 bg-[#f3effe] rounded-xl border border-[#ede8fc] shrink-0">
              <button
                type="button"
                onClick={() => {
                  setMode('ask')
                  setInputValidationError(null)
                }}
                className={cn(
                  'px-2.5 py-1 text-xs font-semibold rounded-lg transition-all cursor-pointer flex items-center justify-center gap-1.5',
                  mode === 'ask'
                    ? 'bg-white text-purple-700 shadow-2xs'
                    : 'text-slate-600 hover:text-slate-900'
                )}
                aria-pressed={mode === 'ask'}
              >
                <Sparkles className="w-3 h-3 text-purple-600" />
                <span>Ask AI</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  setMode('search')
                  setInputValidationError(null)
                }}
                className={cn(
                  'px-2.5 py-1 text-xs font-semibold rounded-lg transition-all cursor-pointer flex items-center justify-center gap-1.5',
                  mode === 'search'
                    ? 'bg-white text-purple-700 shadow-2xs'
                    : 'text-slate-600 hover:text-slate-900'
                )}
                aria-pressed={mode === 'search'}
              >
                <Search className="w-3 h-3 text-purple-600" />
                <span>Search Passages</span>
              </button>
            </div>

            {/* Document Controls & Advanced Settings Toggle */}
            <div className="flex items-center gap-2 min-w-0 flex-1 justify-end">
              {mode === 'ask' && convContext?.activeConversation ? (
                /* Attached Documents Pill for Active Session */
                <>
                  <div className="flex items-center gap-1.5 min-w-0">
                    <FileText className="w-3.5 h-3.5 text-purple-600 shrink-0" />
                    <span className="hidden sm:inline text-xs text-slate-700 truncate font-medium">
                      {convContext.attachedDocuments.length === 0
                        ? 'No attached documents'
                        : `${convContext.attachedDocuments.length} document${convContext.attachedDocuments.length !== 1 ? 's' : ''} attached`}
                    </span>
                  </div>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => setIsDocModalOpen(true)}
                    leftIcon={<Layers className="w-3.5 h-3.5 text-purple-600" />}
                    className="text-xs h-7 py-0 px-2.5 bg-white border-[#e9d5ff] hover:bg-[#f3effe] text-purple-700 hover:text-purple-800 shrink-0 shadow-2xs font-medium"
                  >
                    Manage Docs
                  </Button>
                </>
              ) : (
                /* Scope Selection Dropdown (Used in Search mode & standalone test mode) */
                <div className="flex items-center gap-1.5 min-w-0 max-w-xs flex-1">
                  <Filter className="w-3.5 h-3.5 text-purple-500 shrink-0" />
                  <label htmlFor="document-scope-select" className="sr-only">
                    Filter by Document
                  </label>

                  <select
                    id="document-scope-select"
                    value={selectValue}
                    onChange={(e) => {
                      const val = e.target.value
                      if (val === '') {
                        setSelectedDocIds([])
                      } else if (val === '__multi__') {
                        setIsMultiSelectOpen(true)
                      } else {
                        setSelectedDocIds([val])
                      }
                    }}
                    onFocus={() => {
                      listDocuments()
                        .then((res) => {
                          if (res.documents) setDocuments(res.documents)
                        })
                        .catch(() => { })
                    }}
                    disabled={isCurrentBusy}
                    className="w-full bg-white border border-[#e9d5ff] rounded-lg px-2.5 py-1 text-xs text-slate-700 truncate focus:outline-none focus:ring-1 focus:ring-purple-500 cursor-pointer disabled:opacity-50 shadow-2xs"
                  >
                    <option value="">
                      {documents.length === 0
                        ? 'No indexed documents in library'
                        : `All Documents (${documents.length})`}
                    </option>
                    {selectedDocIds.length > 1 && (
                      <option value="__multi__">
                        {selectedDocIds.length} Documents Selected (Multi-select)
                      </option>
                    )}
                    {documents.map((doc) => (
                      <option key={doc.id} value={doc.id}>
                        {doc.filename}
                      </option>
                    ))}
                  </select>

                  {documents.length > 1 && (
                    <button
                      type="button"
                      onClick={() => setIsMultiSelectOpen(!isMultiSelectOpen)}
                      disabled={isCurrentBusy}
                      className={cn(
                        'px-2 py-1 text-xs font-medium rounded-lg border flex items-center gap-1 shrink-0 transition-colors cursor-pointer disabled:opacity-50 shadow-2xs',
                        selectedDocIds.length > 1
                          ? 'bg-[#f3effe] border-purple-300 text-purple-700 font-semibold'
                          : 'bg-white border-[#e9d5ff] text-slate-600 hover:bg-[#f3effe] hover:text-purple-700'
                      )}
                      title="Configure multi-document selection"
                      aria-expanded={isMultiSelectOpen}
                    >
                      <Layers className="w-3 h-3 text-purple-600" />
                      <span>Multi</span>
                      {selectedDocIds.length > 1 && (
                        <span className="w-4 h-4 rounded-full bg-purple-600 text-white text-[10px] flex items-center justify-center font-bold">
                          {selectedDocIds.length}
                        </span>
                      )}
                    </button>
                  )}
                </div>
              )}

              {/* Collapsible Configuration Controls Toggle */}
              <button
                type="button"
                onClick={() => setIsConfigExpanded((prev) => !prev)}
                className={cn(
                  'flex items-center gap-1 px-2.5 h-7 rounded-lg border text-xs font-medium transition-colors cursor-pointer shrink-0 shadow-2xs',
                  isConfigExpanded
                    ? 'bg-[#f3effe] border-purple-300 text-purple-700 font-semibold'
                    : 'bg-white border-[#e9d5ff] text-slate-600 hover:bg-[#f3effe] hover:text-purple-700'
                )}
                aria-expanded={isConfigExpanded}
                aria-label="Toggle answer configuration controls"
                title={isConfigExpanded ? 'Collapse controls' : 'Configure answer mode & evidence chunks'}
              >
                <Sliders className="w-3 h-3" />
                <span className="hidden sm:inline">Settings</span>
                <ChevronDown
                  className={cn(
                    'w-3 h-3 text-slate-400 transition-transform duration-150',
                    isConfigExpanded && 'rotate-180 text-purple-600'
                  )}
                />
              </button>
            </div>
          </div>

          {/* Multi-Document Selection Popover (Search mode / standalone) */}
          {isMultiSelectOpen && (
            <div className="p-3 bg-white rounded-xl border border-purple-200/80 shadow-md space-y-2.5 animate-in fade-in">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5 font-semibold text-xs text-slate-800">
                  <Filter className="w-3.5 h-3.5 text-purple-600" />
                  <span>Select Target Documents</span>
                </div>
                <button
                  type="button"
                  onClick={() => setIsMultiSelectOpen(false)}
                  className="text-slate-400 hover:text-slate-600 cursor-pointer p-0.5 rounded transition-colors"
                  aria-label="Close document selector"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {documents.length === 0 ? (
                <div className="text-center py-3 text-slate-500 text-xs">
                  No indexed documents in library.
                </div>
              ) : (
                <>
                  <div className="flex items-center gap-2 text-xs">
                    <button
                      type="button"
                      onClick={() => setSelectedDocIds([])}
                      className={cn(
                        'px-2 py-1 rounded-md text-[11px] font-medium transition-colors cursor-pointer',
                        selectedDocIds.length === 0
                          ? 'bg-purple-600 text-white font-semibold'
                          : 'bg-[#f3effe] text-purple-700 hover:bg-[#ede8fc]'
                      )}
                    >
                      All Documents (None selected)
                    </button>
                    <button
                      type="button"
                      onClick={() => setSelectedDocIds(documents.map((d) => d.id))}
                      className="px-2 py-1 rounded-md text-[11px] font-medium bg-[#f3effe] text-purple-700 hover:bg-[#ede8fc] transition-colors cursor-pointer"
                    >
                      Select All ({documents.length})
                    </button>
                    {selectedDocIds.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setSelectedDocIds([])}
                        className="px-2 py-1 rounded-md text-[11px] font-medium text-rose-600 hover:bg-rose-50 transition-colors cursor-pointer"
                      >
                        Clear Selection
                      </button>
                    )}
                  </div>

                  <div className="max-h-44 overflow-y-auto space-y-1 border border-purple-100 rounded-lg p-2 bg-[#faf8ff]">
                    {documents.map((doc) => {
                      const isChecked = selectedDocIds.includes(doc.id)
                      return (
                        <label
                          key={doc.id}
                          className="flex items-center gap-2 py-1 px-1.5 hover:bg-white rounded cursor-pointer text-xs text-slate-700 transition-colors"
                        >
                          <input
                            type="checkbox"
                            checked={isChecked}
                            onChange={() => {
                              setSelectedDocIds((prev) =>
                                prev.includes(doc.id)
                                  ? prev.filter((x) => x !== doc.id)
                                  : [...prev, doc.id]
                              )
                            }}
                            className="rounded border-slate-300 text-purple-600 focus:ring-purple-500 cursor-pointer"
                          />
                          <span className="truncate flex-1 font-medium">{doc.filename}</span>
                        </label>
                      )
                    })}
                  </div>
                </>
              )}

              <div className="flex justify-between items-center pt-1 border-t border-[#f1edfa]">
                <span className="text-[11px] text-slate-500">
                  {selectedDocIds.length === 0
                    ? `Searching All Documents (${documents.length})`
                    : `${selectedDocIds.length} document${selectedDocIds.length > 1 ? 's' : ''} selected`}
                </span>
                <Button
                  type="button"
                  size="sm"
                  variant="primary"
                  onClick={() => setIsMultiSelectOpen(false)}
                >
                  Done
                </Button>
              </div>
            </div>
          )}

          {/* Collapsible / Compact Configuration Controls Section */}
          {isConfigExpanded && (
            <div className="pt-2 border-t border-slate-200/60 flex flex-wrap items-center justify-between gap-2.5 animate-in fade-in duration-100">
              {/* Answer Mode Selector (Visible in Ask AI mode) */}
              {mode === 'ask' && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] font-semibold text-slate-600 shrink-0">
                    Answer Mode:
                  </span>
                  <div className="flex flex-wrap p-0.5 bg-[#f3effe] rounded-xl border border-[#ede8fc] gap-0.5">
                    <button
                      type="button"
                      onClick={() => handleAnswerModeChange('document_plus_explanation')}
                      className={cn(
                        'px-2 py-0.5 text-[11px] font-semibold rounded-md transition-all cursor-pointer flex items-center gap-1',
                        answerMode === 'document_plus_explanation'
                          ? 'bg-white text-purple-700 shadow-2xs'
                          : 'text-slate-600 hover:text-slate-900'
                      )}
                      title="Document Evidence + AI Explanation (Default)"
                      aria-pressed={answerMode === 'document_plus_explanation'}
                    >
                      <Sparkles className="w-3 h-3 text-purple-600" />
                      <span>Doc + AI Explanation</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => handleAnswerModeChange('strict_document')}
                      className={cn(
                        'px-2 py-0.5 text-[11px] font-semibold rounded-md transition-all cursor-pointer flex items-center gap-1',
                        answerMode === 'strict_document'
                          ? 'bg-white text-purple-700 shadow-2xs'
                          : 'text-slate-600 hover:text-slate-900'
                      )}
                      title="Strict Document Evidence Only"
                      aria-pressed={answerMode === 'strict_document'}
                    >
                      <ShieldCheck className="w-3 h-3 text-emerald-600" />
                      <span>Strict Document</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => handleAnswerModeChange('general_tutor')}
                      className={cn(
                        'px-2 py-0.5 text-[11px] font-semibold rounded-md transition-all cursor-pointer flex items-center gap-1',
                        answerMode === 'general_tutor'
                          ? 'bg-white text-purple-700 shadow-2xs'
                          : 'text-slate-600 hover:text-slate-900'
                      )}
                      title="General Academic Tutor Knowledge"
                      aria-pressed={answerMode === 'general_tutor'}
                    >
                      <GraduationCap className="w-3 h-3 text-amber-600" />
                      <span>General Tutor</span>
                    </button>
                  </div>
                </div>
              )}

              {/* Top-K Context Slider */}
              <div className="flex items-center gap-2 ml-auto">
                <Sliders className="w-3 h-3 text-slate-400 shrink-0" />
                <span className="font-medium text-slate-600 text-[11px] shrink-0">
                  {mode === 'ask' ? 'Top-K Evidence Chunks:' : 'Max Passages:'}
                </span>
                <input
                  type="range"
                  min={1}
                  max={mode === 'ask' ? 10 : 50}
                  value={mode === 'ask' ? askTopK : searchTopK}
                  onChange={(e) => {
                    const val = parseInt(e.target.value, 10)
                    if (mode === 'ask') setAskTopK(val)
                    else setSearchTopK(val)
                  }}
                  disabled={isCurrentBusy}
                  className="w-20 sm:w-28 accent-purple-600 cursor-pointer disabled:cursor-not-allowed"
                  aria-label={mode === 'ask' ? 'Top-K Evidence Chunks' : 'Max Passages'}
                />
                <span className="font-mono font-bold text-purple-700 text-xs w-4 text-right">
                  {mode === 'ask' ? askTopK : searchTopK}
                </span>
              </div>
            </div>
          )}

          {/* Attached Document Chips for Active Conversation in Ask mode */}
          {mode === 'ask' && convContext?.activeConversation && convContext.attachedDocuments.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 pt-1.5 border-t border-slate-200/60 max-h-16 overflow-y-auto">
              <span className="text-[11px] font-medium text-slate-500 shrink-0">Attached:</span>
              {convContext.attachedDocuments.map((doc) => (
                <span
                  key={doc.id}
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#f3effe] border border-[#e9d5ff] text-purple-700 text-[11px] font-medium"
                >
                  <FileText className="w-3 h-3 text-purple-500 shrink-0" />
                  <span className="max-w-[130px] truncate">{doc.filename}</span>
                  <button
                    type="button"
                    onClick={() => convContext.detachDocument(doc.id)}
                    className="hover:text-rose-600 cursor-pointer p-0.5"
                    aria-label={`Detach ${doc.filename}`}
                  >
                    <X className="w-3 h-3" />
                  </button>
                </span>
              ))}
            </div>
          )}

          {/* Selected Document Tags Pill Display (in Search mode or standalone) */}
          {(mode === 'search' || !convContext?.activeConversation) && selectedDocIds.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 pt-1.5 border-t border-slate-200/60 max-h-16 overflow-y-auto">
              <span className="text-[11px] font-medium text-slate-500 shrink-0">Selected:</span>
              {selectedDocIds.map((id) => {
                const doc = documents.find((d) => d.id === id)
                return (
                  <span
                    key={id}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-[#f3effe] border border-[#e9d5ff] text-purple-700 text-[11px] font-medium"
                  >
                    <span className="max-w-[130px] truncate">{doc?.filename || id}</span>
                    <button
                      type="button"
                      onClick={() =>
                        setSelectedDocIds((prev) => prev.filter((x) => x !== id))
                      }
                      className="hover:text-purple-900 cursor-pointer p-0.5"
                      aria-label={`Remove ${doc?.filename || id}`}
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </span>
                )
              })}
            </div>
          )}
        </div>

        {/* Dynamic Workspace Body */}
        <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
          {/* ASK MODE WITH CONVERSATION CONTEXT */}
          {mode === 'ask' && convContext && (
            (convContext.activeConversationId ||
              convContext.isSubmittingTurn ||
              questionQueue.some((q) => q.conversationId === 'staged')) ? (
              <MessageThread
                messages={convContext.messages}
                isLoadingMessages={convContext.isLoadingMessages}
                isLoadingOlderMessages={convContext.isLoadingOlderMessages}
                hasOlderMessages={convContext.hasOlderMessages}
                onLoadOlderMessages={convContext.loadOlderMessages}
                attachedDocsCount={convContext.attachedDocuments.length}
                onOpenDocModal={() => setIsDocModalOpen(true)}
                onUploadClick={() => chatFileInputRef.current?.click()}
                isSubmittingTurn={convContext.isSubmittingTurn}
                queuedQuestions={questionQueue.filter((q) => {
                  const currentTarget = convContext.activeConversationId || 'staged'
                  return q.conversationId === currentTarget
                })}
                onRetryUpload={handleRetryUpload}
                onContinueWithoutUpload={handleContinueWithoutUpload}
                onRetryQuestion={handleRetryQuestion}
              />
            ) : (
              /* No Active Conversation Welcome Screen */
              <div className="flex-1 min-h-0 flex flex-col items-center justify-center text-center py-8 px-4 overflow-y-auto">
                <div className="w-14 h-14 rounded-2xl bg-[#f3effe] border border-purple-200/60 flex items-center justify-center text-purple-600 mb-3.5 shadow-2xs">
                  <Sparkles className="w-7 h-7" />
                </div>
                <h3 className="text-base font-bold text-slate-900 tracking-tight">
                  No Study Session Selected
                </h3>
                <p className="text-xs text-slate-500 max-w-sm mt-1.5 leading-relaxed">
                  Ask any question below to begin immediately, or select a study session from the sidebar.
                </p>
                <Button
                  type="button"
                  variant="primary"
                  size="sm"
                  onClick={() => convContext.createConversation()}
                  leftIcon={<Plus className="w-3.5 h-3.5" />}
                  className="mt-4"
                >
                  Start New Study Session
                </Button>
              </div>
            )
          )}

          {/* ASK MODE STANDALONE (When outside ConversationProvider) */}
          {mode === 'ask' && !convContext && (
            <div className="flex-1 min-h-0 overflow-y-auto space-y-4 min-w-0 pr-1">
              {isAsking && (
                <div className="py-10 flex flex-col items-center justify-center text-center space-y-3">
                  <Spinner size="lg" className="text-purple-600" />
                  <div>
                    <p className="text-sm font-semibold text-slate-800">
                      Synthesizing Grounded Answer
                    </p>
                    <p className="text-xs text-slate-500 mt-1 max-w-sm">
                      Retrieving top-{askTopK} context passages and generating grounded answer with Gemini...
                    </p>
                  </div>
                </div>
              )}

              {!isAsking && askError && (
                <div
                  role="alert"
                  className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex flex-col items-center text-center gap-2 animate-in fade-in"
                >
                  <AlertCircle className="w-5 h-5 text-rose-600" />
                  <p className="font-semibold text-sm">Failed to Generate Answer</p>
                  <p className="text-rose-700 leading-relaxed max-w-md">{askError}</p>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => handleAsk()}
                    leftIcon={<RotateCw className="w-3.5 h-3.5" />}
                    className="mt-1 bg-white hover:bg-slate-50"
                  >
                    Try Again
                  </Button>
                </div>
              )}

              {!isAsking && !askError && !askResponse && (
                <div className="flex flex-col items-center justify-center text-center py-8">
                  <div className="w-12 h-12 rounded-2xl bg-[#f3effe] flex items-center justify-center text-purple-600 mb-3 border border-purple-200/60">
                    <Sparkles className="w-6 h-6" />
                  </div>
                  <h4 className="text-sm font-semibold text-slate-800 tracking-tight">
                    Academic Question & Answer
                  </h4>
                  <p className="text-xs text-slate-500 max-w-md mt-1 leading-relaxed">
                    Ask questions across your uploaded syllabi, lecture notes, or textbooks. Answers are strictly grounded in indexed passages with verified academic citations.
                  </p>
                </div>
              )}

              {!isAsking && !askError && askResponse && (
                <div className="p-4 sm:p-5 rounded-2xl border border-slate-200 bg-white shadow-2xs space-y-3.5 min-w-0 animate-in fade-in">
                  {askResponse.insufficient_evidence && (
                    <div
                      role="alert"
                      className="p-3 rounded-xl bg-amber-50 border border-amber-200 text-amber-800 text-xs flex items-start gap-2.5 leading-relaxed"
                    >
                      <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                      <div>
                        <span className="font-semibold block mb-0.5">
                          Insufficient Evidence in Indexed Materials
                        </span>
                        <span>
                          The retrieved document passages did not contain sufficient verified evidence to answer this question authoritatively.
                        </span>
                      </div>
                    </div>
                  )}

                  <div className="flex flex-col gap-1 pb-2.5 border-b border-slate-100">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-800">Answer</span>
                      <Badge variant="neutral" size="sm">
                        {askResponse.retrieved_chunks_count} chunks analyzed
                      </Badge>
                    </div>
                    {askResponse.question && (
                      <p className="text-xs text-slate-600 font-medium italic">
                        &ldquo;{askResponse.question}&rdquo;
                      </p>
                    )}
                  </div>

                  <FormattedAnswerContent content={askResponse.answer} />

                  <CitationsList citations={askResponse.citations} />
                </div>
              )}
            </div>
          )}

          {/* SEARCH MODE ACTIVE */}
          {mode === 'search' && (
            <div className="flex-1 min-h-0 overflow-y-auto space-y-4 min-w-0 pr-1">
              {isSearching && (
                <div className="py-10 flex flex-col items-center justify-center text-center space-y-3">
                  <Spinner size="lg" className="text-purple-600" />
                  <div>
                    <p className="text-sm font-semibold text-slate-800">
                      Searching Academic Vector Store
                    </p>
                    <p className="text-xs text-slate-500 mt-1 max-w-sm">
                      Generating query embedding and querying ChromaDB for top-{searchTopK} similar passages...
                    </p>
                  </div>
                </div>
              )}

              {!isSearching && searchError && (
                <div
                  role="alert"
                  className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex flex-col items-center text-center gap-2 animate-in fade-in"
                >
                  <AlertCircle className="w-5 h-5 text-rose-600" />
                  <p className="font-semibold text-sm">Semantic Search Failed</p>
                  <p className="text-rose-700 leading-relaxed max-w-md">{searchError}</p>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => handleSearch()}
                    leftIcon={<RotateCw className="w-3.5 h-3.5" />}
                    className="mt-1 bg-white hover:bg-slate-50"
                  >
                    Retry Search
                  </Button>
                </div>
              )}

              {!isSearching && !searchError && !searchResponse && (
                <div className="flex flex-col items-center justify-center text-center py-8">
                  <div className="w-12 h-12 rounded-2xl bg-[#f3effe] flex items-center justify-center text-purple-600 mb-3 border border-purple-200/60">
                    <Search className="w-6 h-6" />
                  </div>
                  <h4 className="text-sm font-semibold text-slate-800 tracking-tight">
                    Direct Vector Passage Retrieval
                  </h4>
                  <p className="text-xs text-slate-500 max-w-sm mt-1 leading-relaxed">
                    Retrieve ranked text passages directly from ChromaDB with cosine similarity scores and page numbers without sending queries to an LLM.
                  </p>
                </div>
              )}

              {!isSearching && !searchError && searchResponse && (
                <SearchResultsList response={searchResponse} />
              )}
            </div>
          )}
        </div>

        {/* Input Bar Form / Question Composer (Pinned to Bottom) */}
        <div className="shrink-0 pt-2 border-t border-slate-100 bg-white">
          {inputValidationError && (
            <p className="text-xs text-rose-600 font-medium mb-1.5 animate-in fade-in">
              {inputValidationError}
            </p>
          )}

          {convContext?.turnError && (
            <div
              role="alert"
              className="p-2.5 mb-2 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center justify-between gap-2"
            >
              <div className="flex items-center gap-2 min-w-0">
                <AlertCircle className="w-4 h-4 text-rose-600 shrink-0" />
                <span className="truncate">{convContext.turnError}</span>
              </div>
              <button
                type="button"
                onClick={convContext.clearTurnError}
                className="p-1 rounded text-rose-600 hover:bg-rose-100 cursor-pointer shrink-0"
                aria-label="Dismiss error"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {/* Chat Upload Progress & Queue */}
          {mode === 'ask' && uploadQueue.length > 0 && (
            <ChatUploadQueue
              items={uploadQueue}
              onRetry={handleRetryUpload}
              onDismiss={handleDismissUpload}
              onClearCompleted={handleClearCompletedUploads}
              questionWaitCounts={questionWaitCounts}
            />
          )}

          <form
            onSubmit={mode === 'ask' ? handleAsk : handleSearch}
            className="relative flex items-end gap-1.5 sm:gap-2 p-1.5 sm:p-2 bg-white rounded-2xl border border-[#e2d9f3] shadow-xs focus-within:border-purple-500 focus-within:ring-2 focus-within:ring-purple-500/20 transition-all"
          >
            {mode === 'ask' && (
              <>
                <input
                  ref={chatFileInputRef}
                  type="file"
                  multiple
                  accept="application/pdf,.pdf"
                  className="hidden"
                  data-testid="chat-file-input"
                  onChange={(e) => {
                    if (e.target.files && e.target.files.length > 0) {
                      handleFilesQueue(e.target.files)
                      e.target.value = ''
                    }
                  }}
                />
                <button
                  type="button"
                  onClick={() => {
                    chatFileInputRef.current?.click()
                  }}
                  disabled={mode === 'ask' && !convContext && isAsking}
                  className="p-2 text-slate-400 hover:text-purple-600 rounded-xl hover:bg-[#f3effe] transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed shrink-0 mb-0.5"
                  title="Upload academic PDF to attach"
                  aria-label="Upload PDF"
                >
                  <Paperclip className="w-4 h-4" />
                </button>
              </>
            )}

            <textarea
              ref={textareaRef}
              id="question-workspace-input"
              rows={1}
              value={mode === 'ask' ? askQuery : searchQuery}
              onChange={(e) => {
                setInputValidationError(null)
                if (convContext?.turnError) convContext.clearTurnError()
                if (mode === 'ask') setAskQuery(e.target.value)
                else setSearchQuery(e.target.value)
              }}
              onKeyDown={handleComposerKeyDown}
              disabled={mode === 'ask' ? (!convContext && isAsking) : isSearching}
              placeholder={
                mode === 'ask'
                  ? 'Ask an academic question... (Shift+Enter for newline)'
                  : 'Enter keywords or passage query... (e.g. "gradient descent optimization")'
              }
              aria-label={mode === 'ask' ? 'Ask academic question' : 'Search academic passages'}
              maxLength={1000}
              className="flex-1 min-h-[36px] max-h-36 bg-transparent px-2.5 py-2 text-xs sm:text-sm text-slate-800 placeholder:text-slate-400 focus:outline-none resize-none overflow-y-auto leading-relaxed"
            />

            <Button
              type="submit"
              variant="primary"
              size="sm"
              disabled={
                mode === 'ask'
                  ? (!convContext && isAsking)
                  : (isSearching || !searchQuery.trim())
              }
              isLoading={mode === 'ask' ? (!convContext && isAsking) : isSearching}
              aria-label={mode === 'ask' ? 'Submit question' : 'Submit search'}
              className="w-9 h-9 p-0 rounded-xl shrink-0 mb-0.5 justify-center"
            >
              {mode === 'ask' ? (
                <Send className="w-4 h-4" />
              ) : (
                <Search className="w-4 h-4" />
              )}
            </Button>
          </form>

          <div className="flex items-center justify-between text-[11px] text-slate-400 mt-1 px-1.5">
            <span>
              {hasActiveUploads ? (
                <span className="text-purple-600 font-medium flex items-center gap-1.5">
                  <span className="w-1.5 h-1.5 rounded-full bg-purple-500 animate-pulse inline-block" />
                  Document processing... You can send questions now; they will answer automatically once ready.
                </span>
              ) : mode === 'ask' ? (
                'Answers strictly grounded in indexed materials'
              ) : (
                'Direct semantic vector search (cosine similarity)'
              )}
            </span>
            <span className="font-mono text-slate-400">
              {(mode === 'ask' ? askQuery : searchQuery).length}/1000
            </span>
          </div>
        </div>
      </CardContent>

      {/* Workspace Footer */}
      <CardFooter className="py-1.5 px-3 sm:px-4 border-t border-[#f1edfa] bg-[#faf8ff] text-[11px] text-slate-500 flex flex-wrap items-center justify-between gap-2 shrink-0">
        <span className="truncate">
          Scope:{' '}
          <span className="font-medium text-slate-700">
            {mode === 'ask' && convContext?.activeConversation
              ? `${convContext.attachedDocuments.length} Attached Document${convContext.attachedDocuments.length !== 1 ? 's' : ''}`
              : selectedDocIds.length === 0
                ? `All Documents (${documents.length})`
                : selectedDocIds.length === 1
                  ? documents.find((d) => d.id === selectedDocIds[0])?.filename || 'Selected Document'
                  : `${selectedDocIds.length} Documents Selected`}
          </span>
        </span>
        <div className="flex items-center gap-2 text-slate-400 text-[10px]">
          <span>Grounded RAG</span>
          <span>•</span>
          <span>PyMuPDF</span>
          <span>•</span>
          <span>ChromaDB</span>
        </div>
      </CardFooter>

      {/* Document Association Modal for Active Session */}
      {convContext && (
        <ConversationDocumentModal
          isOpen={isDocModalOpen}
          onClose={() => setIsDocModalOpen(false)}
        />
      )}
    </Card>
  )
}
