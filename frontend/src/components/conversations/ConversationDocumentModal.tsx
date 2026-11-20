import React, { useState, useEffect, useMemo, useRef } from 'react'
import {
  FileText,
  X,
  Check,
  Plus,
  Search,
  BookOpen,
  AlertCircle,
} from 'lucide-react'
import { Button } from '../common/Button'
import { Spinner } from '../common/Spinner'
import { useConversationSafe } from '../../context/ConversationContext'
import { listDocuments } from '../../services/documentService'
import type { DocumentMetadata } from '../../types/document'
import { formatBytes } from '../../lib/formatters'
import { cn } from '../../lib/utils'

export interface ConversationDocumentModalProps {
  isOpen: boolean
  onClose: () => void
}

export const ConversationDocumentModal: React.FC<ConversationDocumentModalProps> = ({
  isOpen,
  onClose,
}) => {
  const convContext = useConversationSafe()

  const activeConversation = convContext?.activeConversation ?? null
  const attachedDocuments = useMemo(
    () => convContext?.attachedDocuments ?? [],
    [convContext?.attachedDocuments]
  )
  const attachDocument = convContext?.attachDocument ?? (async () => {})
  const detachDocument = convContext?.detachDocument ?? (async () => {})
  const isLoadingAttachedDocs = convContext?.isLoadingAttachedDocs ?? false

  const [libraryDocuments, setLibraryDocuments] = useState<DocumentMetadata[]>([])
  const [isLoadingLibrary, setIsLoadingLibrary] = useState(false)
  const [libraryError, setLibraryError] = useState<string | null>(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [togglingDocId, setTogglingDocId] = useState<string | null>(null)

  const modalRef = useRef<HTMLDivElement>(null)

  // Fetch library documents when modal opens
  useEffect(() => {
    if (!isOpen) return

    let ignore = false
    setIsLoadingLibrary(true)
    setLibraryError(null)

    listDocuments()
      .then((res) => {
        if (!ignore) {
          setLibraryDocuments(res.documents || [])
        }
      })
      .catch(() => {
        if (!ignore) {
          setLibraryError('Failed to load documents from your library.')
        }
      })
      .finally(() => {
        if (!ignore) {
          setIsLoadingLibrary(false)
        }
      })

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', handleKeyDown)

    return () => {
      ignore = true
      window.removeEventListener('keydown', handleKeyDown)
    }
  }, [isOpen, onClose])

  // Set of attached document IDs
  const attachedDocIds = useMemo(() => {
    return new Set((attachedDocuments || []).map((d) => d.id))
  }, [attachedDocuments])

  // Filtered library documents
  const filteredLibraryDocs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    if (!q) return libraryDocuments
    return libraryDocuments.filter((d) => d.filename.toLowerCase().includes(q))
  }, [libraryDocuments, searchQuery])

  // Handle attach / detach toggle
  const handleToggleDoc = async (docId: string) => {
    setTogglingDocId(docId)
    try {
      if (attachedDocIds.has(docId)) {
        await detachDocument(docId)
      } else {
        await attachDocument(docId)
      }
    } catch {
      // Handled by context error states
    } finally {
      setTogglingDocId(null)
    }
  }

  if (!isOpen) return null

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="attached-docs-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-4 bg-slate-900/40 backdrop-blur-xs transition-opacity duration-150 animate-in fade-in"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div
        ref={modalRef}
        className="w-full max-w-xl bg-white rounded-2xl shadow-xl border border-[#f1edfa] overflow-hidden flex flex-col max-h-[85vh]"
      >
        {/* Modal Header */}
        <div className="p-4 sm:p-5 border-b border-[#f1edfa] flex items-center justify-between">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="p-2 rounded-xl bg-[#f3effe] text-purple-600 shrink-0">
              <BookOpen className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h3
                id="attached-docs-modal-title"
                className="text-sm sm:text-base font-bold text-slate-900 truncate"
              >
                Attached Academic Documents
              </h3>
              <p className="text-xs text-slate-500 truncate">
                Session: <span className="font-semibold text-slate-700">{activeConversation?.title || 'Current Study Session'}</span>
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-[#f3effe] transition-colors cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Modal Controls / Search */}
        <div className="p-3.5 sm:px-5 bg-[#faf8ff] border-b border-[#f1edfa] flex items-center justify-between gap-3">
          <div className="relative flex-1">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search library documents..."
              className="w-full bg-white border border-[#e9d5ff] rounded-lg pl-8 pr-3 py-1.5 text-xs text-slate-700 placeholder:text-slate-400 focus:outline-none focus:ring-1 focus:ring-purple-500 focus:border-purple-400"
            />
          </div>
          <span className="text-xs font-semibold text-purple-700 bg-[#f3effe] px-2.5 py-1 rounded-md border border-purple-200/60 shrink-0">
            {attachedDocuments.length} Attached
          </span>
        </div>

        {/* Document List */}
        <div className="flex-1 overflow-y-auto p-4 space-y-2">
          {isLoadingLibrary ? (
            <div className="py-12 flex flex-col items-center justify-center text-center space-y-2">
              <Spinner size="md" className="text-purple-600" />
              <p className="text-xs text-slate-500">Loading document library...</p>
            </div>
          ) : libraryError ? (
            <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{libraryError}</span>
            </div>
          ) : libraryDocuments.length === 0 ? (
            <div className="py-12 text-center px-4">
              <FileText className="w-8 h-8 text-slate-300 mx-auto mb-2" />
              <p className="text-xs font-semibold text-slate-700">No documents in library</p>
              <p className="text-[11px] text-slate-400 mt-1 max-w-sm mx-auto">
                Please upload PDFs using the Document Library workspace to attach them to your study sessions.
              </p>
            </div>
          ) : filteredLibraryDocs.length === 0 ? (
            <div className="py-8 text-center text-xs text-slate-400">
              No documents matching &ldquo;{searchQuery}&rdquo;
            </div>
          ) : (
            filteredLibraryDocs.map((doc) => {
              const isAttached = attachedDocIds.has(doc.id)
              const isToggling = togglingDocId === doc.id

              return (
                <div
                  key={doc.id}
                  className={cn(
                    'p-3 rounded-xl border transition-all flex items-center justify-between gap-3 text-xs',
                    isAttached
                      ? 'bg-[#f3effe]/60 border-purple-200/80 shadow-2xs'
                      : 'bg-white border-slate-200/80 hover:border-purple-200 hover:bg-[#faf8ff]/50'
                  )}
                >
                  <div className="flex items-center gap-2.5 min-w-0 flex-1">
                    <div
                      className={cn(
                        'p-2 rounded-lg shrink-0',
                        isAttached
                          ? 'bg-purple-600 text-white'
                          : 'bg-slate-100 text-slate-500'
                      )}
                    >
                      <FileText className="w-4 h-4" />
                    </div>
                    <div className="min-w-0 flex-1">
                      <p className="font-semibold text-slate-800 truncate">
                        {doc.filename}
                      </p>
                      <div className="flex items-center gap-2 mt-0.5 text-[11px] text-slate-400">
                        <span>{formatBytes(doc.size_bytes)}</span>
                        <span>•</span>
                        <span className="capitalize">{doc.content_type.replace('application/', '')}</span>
                      </div>
                    </div>
                  </div>

                  {/* Attach / Detach Action Button */}
                  <Button
                    type="button"
                    variant={isAttached ? 'outline' : 'primary'}
                    size="sm"
                    disabled={isToggling || isLoadingAttachedDocs}
                    isLoading={isToggling}
                    onClick={() => handleToggleDoc(doc.id)}
                    leftIcon={
                      isAttached ? (
                        <Check className="w-3.5 h-3.5 text-emerald-600" />
                      ) : (
                        <Plus className="w-3.5 h-3.5" />
                      )
                    }
                    className={cn(
                      'shrink-0 text-xs',
                      isAttached && 'hover:bg-rose-50 hover:text-rose-700 hover:border-rose-200'
                    )}
                  >
                    {isAttached ? 'Attached' : 'Attach'}
                  </Button>
                </div>
              )
            })
          )}
        </div>

        {/* Modal Footer */}
        <div className="p-3.5 sm:px-5 bg-[#faf8ff] border-t border-[#f1edfa] flex items-center justify-between">
          <p className="text-[11px] text-slate-400">
            {attachedDocuments.length === 0
              ? 'No documents attached. Questions will search across entire index or prompt for materials.'
              : `${attachedDocuments.length} document${attachedDocuments.length > 1 ? 's' : ''} scoped to this session.`}
          </p>
          <Button type="button" variant="primary" size="sm" onClick={onClose}>
            Done
          </Button>
        </div>
      </div>
    </div>
  )
}
