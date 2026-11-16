import React, {
  createContext,
  useContext,
  useState,
  useEffect,
  useCallback,
  useRef,
} from 'react'
import type {
  ConversationSummary,
  ConversationDetail,
  AttachedDocumentResponse,
  MessageResponse,
} from '../types/conversation'
import type { AskResponse, AnswerMode } from '../types/answer'
import {
  listConversations as apiListConversations,
  getConversation as apiGetConversation,
  createConversation as apiCreateConversation,
  updateConversation as apiUpdateConversation,
  deleteConversation as apiDeleteConversation,
  attachDocument as apiAttachDocument,
  detachDocument as apiDetachDocument,
  listConversationMessages as apiListConversationMessages,
} from '../services/conversationService'
import { askQuestion as apiAskQuestion } from '../services/qaService'
import { ApiError } from '../services/apiClient'

export interface ConversationContextValue {
  // Conversation List
  conversations: ConversationSummary[]
  isLoadingConversations: boolean
  conversationsError: string | null
  totalConversations: number
  hasMoreConversations: boolean
  loadMoreConversations: () => Promise<void>
  refreshConversations: () => Promise<void>

  // Active Conversation
  activeConversationId: string | null
  activeConversation: ConversationDetail | null
  isLoadingActiveConversation: boolean
  activeConversationError: string | null
  setActiveConversationId: (id: string | null) => Promise<void>

  // Conversation Management
  createConversation: (title?: string) => Promise<ConversationDetail>
  renameConversation: (id: string, title: string) => Promise<void>
  deleteConversation: (id: string) => Promise<void>

  // Document Associations
  attachedDocuments: AttachedDocumentResponse[]
  isLoadingAttachedDocs: boolean
  attachDocument: (documentId: string, targetConvId?: string) => Promise<void>
  detachDocument: (documentId: string) => Promise<void>

  // Message Thread & History
  messages: MessageResponse[]
  isLoadingMessages: boolean
  messagesError: string | null
  totalMessages: number
  hasOlderMessages: boolean
  isLoadingOlderMessages: boolean
  loadOlderMessages: () => Promise<void>
  refreshMessages: () => Promise<void>

  // Turn Execution
  isSubmittingTurn: boolean
  turnError: string | null
  clearTurnError: () => void
  submitTurn: (
    question: string,
    topK?: number,
    answerMode?: AnswerMode,
    stagedDocIds?: string[],
    targetConversationId?: string,
    skipOptimisticUserMsg?: boolean
  ) => Promise<AskResponse>
}

// ---------------------------------------------------------------------------
// Stage 3.2A: Title Generation and Normalization
// ---------------------------------------------------------------------------

const GREETING_PATTERN =
  /^(?:(?:hi|hello|hey|heyy|greetings|howdy|good\s+(?:morning|afternoon|evening))\s*[,!?:-]*\s*)*(?:hi|hello|hey|heyy|greetings|howdy|good\s+(?:morning|afternoon|evening)|how\s+are\s+you(?:\s+doing)?|how\s+is\s+it\s+going|how['’]s\s+it\s+going|what['’]s\s+up|whats\s+up|who\s+are\s+you|thank\s+you|thanks|thx)[\s!?. ,;:]*$/i

const FILLER_PREFIXES =
  /^(?:(?:hi|hello|hey)\s*[,!?:-]*\s*)?(?:what\s+is\s+(?:the\s+|an\s+|a\s+)?|what\s+are\s+(?:the\s+)?|how\s+does\s+|how\s+do\s+|can\s+you\s+(?:explain\s+|tell\s+me\s+about\s+)?|could\s+you\s+(?:explain\s+|tell\s+me\s+about\s+)?|explain\s+(?:the\s+|to\s+me\s+)?|summarize\s+(?:the\s+)?|tell\s+me\s+about\s+|give\s+me\s+an\s+overview\s+of\s+|define\s+|describe\s+|please\s+explain\s+|please\s+tell\s+me\s+)/i

export function generateConversationTitle(query: string): string {
  const cleaned = (query || '').trim()
  if (!cleaned) {
    return 'New Chat'
  }

  if (GREETING_PATTERN.test(cleaned)) {
    return 'General Inquiry'
  }

  let trimmed = cleaned.replace(FILLER_PREFIXES, '').trim()
  if (!trimmed) {
    trimmed = cleaned
  }

  trimmed = trimmed.replace(/[?!.,;:]+$/, '').trim()
  if (!trimmed) {
    return 'New Chat'
  }

  const words = trimmed.split(/\s+/)
  let title = words.length > 6 ? words.slice(0, 6).join(' ') + '...' : words.join(' ')

  if (title.length > 40) {
    title = title.substring(0, 37).trimEnd() + '...'
  }

  if (!title) {
    return 'New Chat'
  }

  return title.charAt(0).toUpperCase() + title.slice(1)
}

export const STORAGE_KEY_ACTIVE_CONV = 'vidyaai_active_conversation_id'

const ConversationContext = createContext<ConversationContextValue | null>(null)

export const ConversationProvider: React.FC<{ children: React.ReactNode }> = ({
  children,
}) => {
  // Conversation List State
  const [conversations, setConversations] = useState<ConversationSummary[]>([])
  const [isLoadingConversations, setIsLoadingConversations] = useState(false)
  const [conversationsError, setConversationsError] = useState<string | null>(null)
  const [totalConversations, setTotalConversations] = useState(0)

  // Active Conversation State
  const [activeConversationId, setActiveConvIdState] = useState<string | null>(null)
  const [activeConversation, setActiveConversation] = useState<ConversationDetail | null>(null)
  const [isLoadingActiveConversation, setIsLoadingActiveConversation] = useState(false)
  const [activeConversationError, setActiveConversationError] = useState<string | null>(null)

  // Attached Documents State
  const [attachedDocuments, setAttachedDocuments] = useState<AttachedDocumentResponse[]>([])
  const [isLoadingAttachedDocs, setIsLoadingAttachedDocs] = useState(false)

  // Message Thread State
  const [messages, setMessages] = useState<MessageResponse[]>([])
  const [isLoadingMessages, setIsLoadingMessages] = useState(false)
  const [messagesError, setMessagesError] = useState<string | null>(null)
  const [totalMessages, setTotalMessages] = useState(0)
  const [oldestLoadedSkip, setOldestLoadedSkip] = useState(0)
  const [isLoadingOlderMessages, setIsLoadingOlderMessages] = useState(false)

  // Turn Submission State
  const [isSubmittingTurn, setIsSubmittingTurn] = useState(false)
  const [turnError, setTurnError] = useState<string | null>(null)

  // Stage 3.2A: Mutex locks for rapid submissions and lazy conversation creation
  const isSubmittingTurnRef = useRef<boolean>(false)
  const isCreatingConversationRef = useRef<boolean>(false)
  const pendingCreationPromiseRef = useRef<Promise<ConversationDetail> | null>(null)

  // Request counter to cancel stale responses
  const activeRequestIdRef = useRef<number>(0)
  const activeConversationIdRef = useRef<string | null>(activeConversationId)

  useEffect(() => {
    activeConversationIdRef.current = activeConversationId
  }, [activeConversationId])

  // -------------------------------------------------------------------------
  // 1. Fetch Conversations List
  // -------------------------------------------------------------------------
  const refreshConversations = useCallback(async () => {
    setIsLoadingConversations(true)
    setConversationsError(null)
    try {
      const res = await apiListConversations(0, 20)
      setConversations(res.conversations || [])
      setTotalConversations(res.total || 0)
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Failed to load conversations.'
      setConversationsError(msg)
    } finally {
      setIsLoadingConversations(false)
    }
  }, [])

  // Pagination for conversation list
  const loadMoreConversations = useCallback(async () => {
    if (isLoadingConversations || conversations.length >= totalConversations) return
    setIsLoadingConversations(true)
    try {
      const res = await apiListConversations(conversations.length, 20)
      setConversations((prev) => {
        const existingIds = new Set(prev.map((c) => c.id))
        const newItems = (res.conversations || []).filter((c) => !existingIds.has(c.id))
        return [...prev, ...newItems]
      })
      setTotalConversations(res.total)
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Failed to load more conversations.'
      setConversationsError(msg)
    } finally {
      setIsLoadingConversations(false)
    }
  }, [conversations.length, totalConversations, isLoadingConversations])

  // -------------------------------------------------------------------------
  // 2. Select / Switch Active Conversation
  // -------------------------------------------------------------------------
  const setActiveConversationId = useCallback(async (id: string | null) => {
    const requestId = ++activeRequestIdRef.current
    setActiveConvIdState(id)
    setTurnError(null)

    if (!id) {
      try {
        localStorage.removeItem(STORAGE_KEY_ACTIVE_CONV)
      } catch {
        // Safe fallback in restricted environments
      }
      setActiveConversation(null)
      setAttachedDocuments([])
      setMessages([])
      setTotalMessages(0)
      setOldestLoadedSkip(0)
      return
    }

    try {
      localStorage.setItem(STORAGE_KEY_ACTIVE_CONV, id)
    } catch {
      // Safe fallback in restricted environments
    }

    setIsLoadingActiveConversation(true)
    setIsLoadingMessages(true)
    setActiveConversationError(null)
    setMessagesError(null)

    try {
      // 1. Fetch conversation details (including attached documents)
      const detail = await apiGetConversation(id)
      if (requestId !== activeRequestIdRef.current) return

      setActiveConversation(detail)
      setAttachedDocuments(detail.documents || [])

      // 2. Compute message pagination offset for initial load (latest 50 messages)
      const msgCount = detail.message_count || 0
      const initialSkip = Math.max(0, msgCount - 50)
      const msgLimit = 50

      const msgRes = await apiListConversationMessages(id, initialSkip, msgLimit)
      if (requestId !== activeRequestIdRef.current) return

      setMessages(msgRes.messages || [])
      setTotalMessages(msgRes.total || 0)
      setOldestLoadedSkip(initialSkip)
    } catch (err) {
      if (requestId !== activeRequestIdRef.current) return
      const msg = err instanceof ApiError ? err.message : 'Failed to load conversation details.'
      setActiveConversationError(msg)
      setMessagesError(msg)
    } finally {
      if (requestId === activeRequestIdRef.current) {
        setIsLoadingActiveConversation(false)
        setIsLoadingMessages(false)
      }
    }
  }, [])

  // -------------------------------------------------------------------------
  // 3. Load Older Messages (Pagination)
  // -------------------------------------------------------------------------
  const loadOlderMessages = useCallback(async () => {
    const convId = activeConversationIdRef.current
    if (!convId || isLoadingOlderMessages || oldestLoadedSkip <= 0) return

    const requestId = activeRequestIdRef.current
    setIsLoadingOlderMessages(true)

    const batchSize = Math.min(50, oldestLoadedSkip)
    const nextSkip = oldestLoadedSkip - batchSize

    try {
      const res = await apiListConversationMessages(convId, nextSkip, batchSize)
      if (requestId !== activeRequestIdRef.current) return

      setMessages((prev) => {
        const existingIds = new Set(prev.map((m) => m.id))
        const older = (res.messages || []).filter((m) => !existingIds.has(m.id))
        return [...older, ...prev]
      })
      setOldestLoadedSkip(nextSkip)
      setTotalMessages(res.total)
    } catch (err) {
      if (requestId !== activeRequestIdRef.current) return
      const msg = err instanceof ApiError ? err.message : 'Failed to load older messages.'
      setMessagesError(msg)
    } finally {
      if (requestId === activeRequestIdRef.current) {
        setIsLoadingOlderMessages(false)
      }
    }
  }, [oldestLoadedSkip, isLoadingOlderMessages])

  // Refresh current messages
  const refreshMessages = useCallback(async () => {
    const convId = activeConversationIdRef.current
    if (!convId) return
    const requestId = activeRequestIdRef.current
    setIsLoadingMessages(true)
    setMessagesError(null)

    try {
      const detail = await apiGetConversation(convId)
      if (requestId !== activeRequestIdRef.current) return
      setActiveConversation(detail)
      setAttachedDocuments(detail.documents || [])

      const msgCount = detail.message_count || 0
      const initialSkip = Math.max(0, msgCount - 50)
      const res = await apiListConversationMessages(convId, initialSkip, 50)
      if (requestId !== activeRequestIdRef.current) return

      setMessages(res.messages || [])
      setTotalMessages(res.total || 0)
      setOldestLoadedSkip(initialSkip)
    } catch (err) {
      if (requestId !== activeRequestIdRef.current) return
      const msg = err instanceof ApiError ? err.message : 'Failed to refresh messages.'
      setMessagesError(msg)
    } finally {
      if (requestId === activeRequestIdRef.current) {
        setIsLoadingMessages(false)
      }
    }
  }, [])

  // -------------------------------------------------------------------------
  // 4. Initial Mount: Load conversation list
  // -------------------------------------------------------------------------
  useEffect(() => {
    let ignore = false
    setIsLoadingConversations(true)
    apiListConversations(0, 20)
      .then((res) => {
        if (ignore) return
        const list = res.conversations || []
        setConversations(list)
        setTotalConversations(res.total || 0)

        // Clarification 1 & Phase 3.6: If no conversations exist, do NOT automatically create one.
        // If conversations exist, restore saved active conversation from localStorage or fallback to first.
        if (list.length > 0) {
          let targetId = list[0].id
          try {
            const savedId = localStorage.getItem(STORAGE_KEY_ACTIVE_CONV)
            if (savedId && list.some((c) => c.id === savedId)) {
              targetId = savedId
            }
          } catch {
            // Ignore localStorage read errors
          }
          setActiveConversationId(targetId)
        } else {
          try {
            localStorage.removeItem(STORAGE_KEY_ACTIVE_CONV)
          } catch {
            // Ignore localStorage removal errors
          }
          setActiveConversationId(null)
        }
      })
      .catch((err) => {
        if (ignore) return
        const msg = err instanceof ApiError ? err.message : 'Failed to load conversations.'
        setConversationsError(msg)
      })
      .finally(() => {
        if (!ignore) setIsLoadingConversations(false)
      })

    return () => {
      ignore = true
    }
  }, [setActiveConversationId])

  // -------------------------------------------------------------------------
  // 5. Create, Rename, Delete Conversations
  // -------------------------------------------------------------------------
  const createConversation = useCallback(
    async (title?: string): Promise<ConversationDetail> => {
      setTurnError(null)
      const created = await apiCreateConversation(title ? { title } : undefined)

      // Prepend to conversations list
      const summary: ConversationSummary = {
        id: created.id,
        title: created.title,
        created_at: created.created_at,
        updated_at: created.updated_at,
        document_count: created.document_count,
        message_count: created.message_count,
      }
      setConversations((prev) => [summary, ...prev.filter((c) => c.id !== created.id)])
      setTotalConversations((prev) => prev + 1)

      // Set as active
      await setActiveConversationId(created.id)
      return created
    },
    [setActiveConversationId]
  )

  const renameConversation = useCallback(
    async (id: string, title: string) => {
      const updated = await apiUpdateConversation(id, { title })

      // Update in conversation list
      setConversations((prev) =>
        prev.map((c) =>
          c.id === id ? { ...c, title: updated.title, updated_at: updated.updated_at } : c
        )
      )

      // Update active if matched
      if (activeConversationIdRef.current === id) {
        setActiveConversation((prev) =>
          prev ? { ...prev, title: updated.title, updated_at: updated.updated_at } : prev
        )
      }
    },
    []
  )

  const deleteConversation = useCallback(
    async (id: string) => {
      await apiDeleteConversation(id)

      setConversations((prev) => {
        const filtered = prev.filter((c) => c.id !== id)
        return filtered
      })
      setTotalConversations((prev) => Math.max(0, prev - 1))

      // If active conversation was deleted, select next available or null
      if (activeConversationIdRef.current === id) {
        setConversations((currentList) => {
          if (currentList.length > 0) {
            setActiveConversationId(currentList[0].id)
          } else {
            setActiveConversationId(null)
          }
          return currentList
        })
      }
    },
    [setActiveConversationId]
  )

  // -------------------------------------------------------------------------
  // 6. Attach / Detach Documents
  // -------------------------------------------------------------------------
  const attachDocument = useCallback(
    async (documentId: string, targetConvId?: string) => {
      const convId = targetConvId || activeConversationIdRef.current
      if (!convId) throw new Error('No active conversation.')

      setIsLoadingAttachedDocs(true)
      try {
        const attached = await apiAttachDocument(convId, documentId)

        // Only update active conversation states if this is the currently viewed session
        if (activeConversationIdRef.current === convId) {
          setAttachedDocuments((prev) => {
            const filtered = prev.filter((d) => d.id !== attached.id)
            return [...filtered, attached]
          })

          setActiveConversation((prev) =>
            prev && prev.id === convId
              ? {
                ...prev,
                document_count: prev.document_count + 1,
                documents: [...prev.documents.filter((d) => d.id !== attached.id), attached],
              }
              : prev
          )
        }

        // Always update summary counts for the target conversation in the list
        setConversations((prev) =>
          prev.map((c) =>
            c.id === convId ? { ...c, document_count: c.document_count + 1 } : c
          )
        )
      } finally {
        setIsLoadingAttachedDocs(false)
      }
    },
    []
  )

  const detachDocument = useCallback(
    async (documentId: string) => {
      const convId = activeConversationIdRef.current
      if (!convId) throw new Error('No active conversation.')

      setIsLoadingAttachedDocs(true)
      try {
        await apiDetachDocument(convId, documentId)

        setAttachedDocuments((prev) => prev.filter((d) => d.id !== documentId))

        // Update counts
        setActiveConversation((prev) =>
          prev
            ? {
              ...prev,
              document_count: Math.max(0, prev.document_count - 1),
              documents: prev.documents.filter((d) => d.id !== documentId),
            }
            : prev
        )

        setConversations((prev) =>
          prev.map((c) =>
            c.id === convId
              ? { ...c, document_count: Math.max(0, c.document_count - 1) }
              : c
          )
        )
      } finally {
        setIsLoadingAttachedDocs(false)
      }
    },
    []
  )

  // -------------------------------------------------------------------------
  // 7. Submit Turn (Lazy Creation + Optimistic Turn + Title Normalization)
  // -------------------------------------------------------------------------
  const submitTurn = useCallback(
    async (
      question: string,
      topK: number = 5,
      answerMode?: AnswerMode,
      stagedDocIds?: string[],
      targetConversationId?: string,
      skipOptimisticUserMsg?: boolean
    ): Promise<AskResponse> => {
      // 1. Synchronous mutex lock against rapid duplicate submissions
      if (isSubmittingTurnRef.current) {
        throw new Error('A question submission is already in progress.')
      }
      isSubmittingTurnRef.current = true
      setIsSubmittingTurn(true)
      setTurnError(null)

      let targetConvId =
        targetConversationId && targetConversationId !== 'staged'
          ? targetConversationId
          : activeConversationIdRef.current

      // 2. Stage 3.2A & 3.2B: Lazy Conversation Creation if no active session
      if (!targetConvId) {
        try {
          if (isCreatingConversationRef.current && pendingCreationPromiseRef.current) {
            const existingPromise = pendingCreationPromiseRef.current
            const created = await existingPromise
            targetConvId = created.id
          } else {
            isCreatingConversationRef.current = true
            const initialTitle = generateConversationTitle(question)
            const creationPromise = apiCreateConversation({ title: initialTitle })
            pendingCreationPromiseRef.current = creationPromise
            const created = await creationPromise

            targetConvId = created.id
            activeConversationIdRef.current = targetConvId
            setActiveConvIdState(targetConvId)
            setActiveConversation(created)

            // Stage 3.2B: Attach any staged document IDs to this newly created session
            if (stagedDocIds && stagedDocIds.length > 0) {
              const uniqueDocIds = Array.from(new Set(stagedDocIds))
              const attachedList: AttachedDocumentResponse[] = []
              for (const docId of uniqueDocIds) {
                try {
                  const attachedDoc = await apiAttachDocument(targetConvId, docId)
                  attachedList.push(attachedDoc)
                } catch (attachErr) {
                  console.error(`Failed to attach staged document ${docId}:`, attachErr)
                }
              }
              if (attachedList.length > 0) {
                setAttachedDocuments(attachedList)
                created.document_count = attachedList.length
                created.documents = attachedList
                setActiveConversation({ ...created })
              }
            }

            const summary: ConversationSummary = {
              id: created.id,
              title: created.title,
              created_at: created.created_at,
              updated_at: created.updated_at,
              document_count: created.document_count,
              message_count: created.message_count,
            }
            setConversations((prev) => [summary, ...prev.filter((c) => c.id !== created.id)])
            setTotalConversations((prev) => prev + 1)

            try {
              localStorage.setItem(STORAGE_KEY_ACTIVE_CONV, targetConvId)
            } catch {
              // LocalStorage fallback
            }
          }
        } catch (createErr) {
          isSubmittingTurnRef.current = false
          setIsSubmittingTurn(false)
          const msg =
            createErr instanceof ApiError
              ? createErr.message
              : 'Failed to create study session. Please try again.'
          setTurnError(msg)
          throw createErr
        } finally {
          isCreatingConversationRef.current = false
          pendingCreationPromiseRef.current = null
        }
      } else if (stagedDocIds && stagedDocIds.length > 0) {
        // Stage 3.2B: If target conversation already exists, attach any unattached staged documents
        const uniqueDocIds = Array.from(new Set(stagedDocIds))
        for (const docId of uniqueDocIds) {
          const isAlreadyAttached = attachedDocuments.some((d) => d.id === docId)
          if (!isAlreadyAttached) {
            try {
              const attachedDoc = await apiAttachDocument(targetConvId, docId)
              setAttachedDocuments((prev) => {
                if (prev.some((d) => d.id === attachedDoc.id)) return prev
                return [...prev, attachedDoc]
              })
              setActiveConversation((prev) => {
                if (!prev || prev.id !== targetConvId) return prev
                return {
                  ...prev,
                  document_count: prev.document_count + 1,
                  documents: [...prev.documents.filter((d) => d.id !== attachedDoc.id), attachedDoc],
                }
              })
            } catch (attachErr) {
              console.error(`Failed to attach document ${docId}:`, attachErr)
            }
          }
        }
      }

      const tempUserId = `temp-user-${Date.now()}`
      const optimisticUserMsg: MessageResponse = {
        id: tempUserId,
        conversation_id: targetConvId,
        role: 'user',
        content: question,
        insufficient_evidence: false,
        retrieved_chunks_count: 0,
        created_at: new Date().toISOString(),
        citations: [],
      }

      // Optimistically append user message if viewing the target conversation
      if (!skipOptimisticUserMsg && activeConversationIdRef.current === targetConvId) {
        setMessages((prev) => [...prev, optimisticUserMsg])
      }

      try {
        // Strict contract: ONLY pass conversation_id, do NOT pass document_id or document_ids
        const response = await apiAskQuestion({
          question,
          top_k: topK,
          conversation_id: targetConvId,
          answer_mode: answerMode || 'document_plus_explanation',
        })

        // Stale check: if the user switched conversations while awaiting Gemini
        if (activeConversationIdRef.current !== targetConvId) {
          return response
        }

        const realUserMsgId = response.user_message_id || tempUserId
        const realAsstMsgId = response.assistant_message_id || `asst-${Date.now()}`

        const persistedUserMsg: MessageResponse = {
          id: realUserMsgId,
          conversation_id: targetConvId,
          role: 'user',
          content: question,
          insufficient_evidence: false,
          retrieved_chunks_count: 0,
          created_at: new Date().toISOString(),
          citations: [],
        }

        const persistedAsstMsg: MessageResponse = {
          id: realAsstMsgId,
          conversation_id: targetConvId,
          role: 'assistant',
          content: response.answer,
          insufficient_evidence: response.insufficient_evidence,
          retrieved_chunks_count: response.retrieved_chunks_count,
          created_at: new Date().toISOString(),
          citations: (response.citations || []).map((cit, idx) => ({
            id: `cit-${realAsstMsgId}-${idx}`,
            message_id: realAsstMsgId,
            document_id: cit.document_id,
            source_id: cit.source_id,
            document_name: cit.document_name,
            page_number: cit.page_number,
            chunk_id: cit.chunk_id,
            excerpt: cit.excerpt,
            created_at: new Date().toISOString(),
          })),
        }

        // Replace temporary user message and append persisted assistant message
        setMessages((prev) => {
          const withoutTemp = prev.filter((m) => m.id !== tempUserId && m.id !== realUserMsgId)
          return [...withoutTemp, persistedUserMsg, persistedAsstMsg]
        })

        setTotalMessages((prev) => prev + 2)

        const generatedTitle = generateConversationTitle(question)

        // Update active conversation message count and title (if still default title)
        setActiveConversation((prev) => {
          if (!prev || prev.id !== targetConvId) return prev
          const shouldUpdateTitle = prev.title === 'New Study Session'
          return {
            ...prev,
            title: shouldUpdateTitle ? generatedTitle : prev.title,
            message_count: prev.message_count + 2,
            updated_at: new Date().toISOString(),
          }
        })

        // Update and re-order conversations list (move active conversation to top)
        setConversations((prev) => {
          const current = prev.find((c) => c.id === targetConvId)
          if (!current) return prev
          const shouldUpdateTitle = current.title === 'New Study Session'
          const updatedSummary: ConversationSummary = {
            ...current,
            title: shouldUpdateTitle ? generatedTitle : current.title,
            message_count: current.message_count + 2,
            updated_at: new Date().toISOString(),
          }
          return [updatedSummary, ...prev.filter((c) => c.id !== targetConvId)]
        })

        return response
      } catch (err) {
        // Revert optimistic user message on failure
        if (!skipOptimisticUserMsg && activeConversationIdRef.current === targetConvId) {
          setMessages((prev) => prev.filter((m) => m.id !== tempUserId))
        }
        const msg =
          err instanceof ApiError
            ? err.message
            : 'Unable to generate answer. Please verify backend connection.'
        setTurnError(msg)
        throw err
      } finally {
        isSubmittingTurnRef.current = false
        setIsSubmittingTurn(false)
      }
    },
    []
  )

  const clearTurnError = useCallback(() => {
    setTurnError(null)
  }, [])

  const contextValue: ConversationContextValue = {
    conversations,
    isLoadingConversations,
    conversationsError,
    totalConversations,
    hasMoreConversations: conversations.length < totalConversations,
    loadMoreConversations,
    refreshConversations,

    activeConversationId,
    activeConversation,
    isLoadingActiveConversation,
    activeConversationError,
    setActiveConversationId,

    createConversation,
    renameConversation,
    deleteConversation,

    attachedDocuments,
    isLoadingAttachedDocs,
    attachDocument,
    detachDocument,

    messages,
    isLoadingMessages,
    messagesError,
    totalMessages,
    hasOlderMessages: oldestLoadedSkip > 0,
    isLoadingOlderMessages,
    loadOlderMessages,
    refreshMessages,

    isSubmittingTurn,
    turnError,
    clearTurnError,
    submitTurn,
  }

  return (
    <ConversationContext.Provider value={contextValue}>
      {children}
    </ConversationContext.Provider>
  )
}

export function useConversationSafe(): ConversationContextValue | null {
  return useContext(ConversationContext)
}

export function useConversation(): ConversationContextValue {
  const context = useContext(ConversationContext)
  if (!context) {
    throw new Error('useConversation must be used within a ConversationProvider')
  }
  return context
}
