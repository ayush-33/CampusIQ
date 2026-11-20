import React, { useState, useMemo } from 'react'
import {
  Plus,
  MessageSquare,
  FileText,
  Search,
  Edit2,
  Trash2,
  Check,
  X,
  Sparkles,
  ChevronDown,
} from 'lucide-react'
import { Button } from '../common/Button'
import { Spinner } from '../common/Spinner'
import { DeleteConversationModal } from './DeleteConversationModal'
import { useConversation } from '../../context/ConversationContext'
import type { ConversationSummary } from '../../types/conversation'
import { cn } from '../../lib/utils'

export interface ConversationSidebarProps {
  className?: string
  onSelectConversation?: () => void
}

export const ConversationSidebar: React.FC<ConversationSidebarProps> = ({
  className,
  onSelectConversation,
}) => {
  const {
    conversations,
    isLoadingConversations,
    conversationsError,
    totalConversations,
    hasMoreConversations,
    loadMoreConversations,
    activeConversationId,
    setActiveConversationId,
    renameConversation,
    deleteConversation,
  } = useConversation()

  // Local State
  const [searchQuery, setSearchQuery] = useState('')
  const [editingId, setEditingId] = useState<string | null>(null)
  const [editTitle, setEditTitle] = useState('')
  const [isRenaming, setIsRenaming] = useState(false)
  const [convToDelete, setConvToDelete] = useState<ConversationSummary | null>(null)
  const [isDeleting, setIsDeleting] = useState(false)

  // Filter conversations by search term
  const filteredConversations = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    if (!q) return conversations
    return conversations.filter((c) => c.title.toLowerCase().includes(q))
  }, [conversations, searchQuery])

  // Start renaming
  const handleStartRename = (conv: ConversationSummary, e: React.MouseEvent) => {
    e.stopPropagation()
    setEditingId(conv.id)
    setEditTitle(conv.title)
  }

  // Submit rename
  const handleSaveRename = async (id: string, e?: React.FormEvent) => {
    if (e) e.preventDefault()
    const trimmed = editTitle.trim()
    if (!trimmed || trimmed === conversations.find((c) => c.id === id)?.title) {
      setEditingId(null)
      return
    }
    setIsRenaming(true)
    try {
      await renameConversation(id, trimmed)
      setEditingId(null)
    } finally {
      setIsRenaming(false)
    }
  }

  // Cancel rename
  const handleCancelRename = (e: React.MouseEvent) => {
    e.stopPropagation()
    setEditingId(null)
  }

  // Handle New Session: Open fresh workspace, clear active selection without premature DB creation
  const handleNewSession = async () => {
    await setActiveConversationId(null)
    if (onSelectConversation) onSelectConversation()
  }

  // Confirm delete
  const handleConfirmDelete = async () => {
    if (!convToDelete) return
    setIsDeleting(true)
    try {
      await deleteConversation(convToDelete.id)
      setConvToDelete(null)
    } finally {
      setIsDeleting(false)
    }
  }

  return (
    <aside
      aria-label="Study Sessions Sidebar"
      className={cn(
        'flex flex-col h-full min-h-0 bg-[var(--sidebar,#f8f6fc)] overflow-hidden select-none',
        className
      )}
    >
      {/* Header & New Session Button */}
      <div className="p-3.5 sm:p-4 border-b border-[#f1edfa] flex flex-col gap-2.5 shrink-0">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="p-1.5 rounded-lg bg-[#f3effe] text-purple-600">
              <Sparkles className="w-4 h-4" />
            </div>
            <h2 className="text-sm font-bold text-slate-900 tracking-tight">Study Sessions</h2>
          </div>
          <span className="text-[11px] font-semibold text-slate-400">
            {totalConversations} total
          </span>
        </div>

        <Button
          type="button"
          variant="primary"
          size="sm"
          onClick={handleNewSession}
          leftIcon={<Plus className="w-3.5 h-3.5" />}
          className="w-full justify-center shadow-xs"
        >
          New Study Session
        </Button>
      </div>

      {/* Filter / Search Input */}
      {conversations.length > 3 && (
        <div className="px-3.5 pt-2 pb-1 shrink-0">
          <div className="relative flex items-center">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 pointer-events-none" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search sessions..."
              className="w-full bg-white border border-[#e2d9f3] text-xs rounded-xl pl-8 pr-2.5 py-1.5 text-slate-700 placeholder:text-slate-400 focus:outline-none focus:ring-1 focus:ring-purple-500 focus:border-purple-500 transition-colors"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery('')}
                className="absolute right-2 text-slate-400 hover:text-slate-600 cursor-pointer p-0.5"
                aria-label="Clear session search"
              >
                <X className="w-3 h-3" />
              </button>
            )}
          </div>
        </div>
      )}

      {/* Conversations List */}
      <div className="flex-1 min-h-0 overflow-y-auto p-2 sm:p-2.5 space-y-1">
        {isLoadingConversations && conversations.length === 0 ? (
          <div className="py-8 flex flex-col items-center justify-center text-center space-y-2">
            <Spinner size="md" className="text-purple-600" />
            <p className="text-xs text-slate-500">Loading sessions...</p>
          </div>
        ) : conversationsError ? (
          <div className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs text-center">
            <p className="font-semibold mb-1">Error</p>
            <p>{conversationsError}</p>
          </div>
        ) : filteredConversations.length === 0 ? (
          <div className="py-8 text-center px-4">
            <MessageSquare className="w-8 h-8 text-purple-300 mx-auto mb-2" />
            <p className="text-xs font-semibold text-slate-700">No sessions found</p>
            <p className="text-[11px] text-slate-400 mt-0.5">
              {searchQuery
                ? 'Try a different search term.'
                : 'Click "New Study Session" to start.'}
            </p>
          </div>
        ) : (
          filteredConversations.map((conv) => {
            const isActive = conv.id === activeConversationId
            const isEditingThis = editingId === conv.id

            return (
              <div
                key={conv.id}
                role="button"
                tabIndex={0}
                onClick={() => {
                  if (!isEditingThis) {
                    setActiveConversationId(conv.id)
                    if (onSelectConversation) onSelectConversation()
                  }
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    if (!isEditingThis) {
                      setActiveConversationId(conv.id)
                      if (onSelectConversation) onSelectConversation()
                    }
                  }
                }}
                className={cn(
                  'group relative w-full text-left p-2.5 rounded-xl text-xs transition-all cursor-pointer border select-none',
                  isActive
                    ? 'bg-[#f3effe] border-l-2 border-purple-600 shadow-2xs text-purple-950 font-medium'
                    : 'bg-transparent hover:bg-[#ede8fc]/60 border-l-2 border-transparent text-slate-700'
                )}
              >
                {/* Editing Inline Form */}
                {isEditingThis ? (
                  <form
                    onSubmit={(e) => handleSaveRename(conv.id, e)}
                    onClick={(e) => e.stopPropagation()}
                    className="flex items-center gap-1.5"
                  >
                    <input
                      type="text"
                      value={editTitle}
                      onChange={(e) => setEditTitle(e.target.value)}
                      disabled={isRenaming}
                      maxLength={255}
                      autoFocus
                      className="flex-1 bg-white border border-purple-400 rounded-lg px-2 py-1 text-xs text-slate-800 focus:outline-none focus:ring-1 focus:ring-purple-500"
                    />
                    <button
                      type="submit"
                      disabled={isRenaming || !editTitle.trim()}
                      className="p-1 rounded-md text-emerald-600 hover:bg-emerald-50 cursor-pointer"
                      aria-label="Save title"
                    >
                      <Check className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={handleCancelRename}
                      disabled={isRenaming}
                      className="p-1 rounded-md text-slate-400 hover:text-slate-600 hover:bg-slate-100 cursor-pointer"
                      aria-label="Cancel editing"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </form>
                ) : (
                  <>
                    {/* Session Title & Action Icons */}
                    <div className="flex items-center justify-between gap-1.5">
                      <span className={cn(
                        'font-semibold truncate text-xs flex-1',
                        isActive ? 'text-purple-950' : 'text-slate-800'
                      )}>
                        {conv.title}
                      </span>

                      {/* Action Buttons */}
                      <div className="opacity-100 sm:opacity-0 sm:group-hover:opacity-100 sm:focus-within:opacity-100 flex items-center gap-0.5 shrink-0 transition-opacity">
                        <button
                          type="button"
                          onClick={(e) => handleStartRename(conv, e)}
                          className="p-1 rounded text-slate-400 hover:text-purple-600 hover:bg-purple-100/60 cursor-pointer transition-colors"
                          aria-label={`Rename ${conv.title}`}
                        >
                          <Edit2 className="w-3 h-3" />
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation()
                            setConvToDelete(conv)
                          }}
                          className="p-1 rounded text-slate-400 hover:text-rose-600 hover:bg-rose-50 cursor-pointer transition-colors"
                          aria-label={`Delete ${conv.title}`}
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    </div>

                    {/* Metadata Badges */}
                    <div className="flex items-center gap-3 mt-1.5 text-[11px] text-slate-400">
                      <span className="flex items-center gap-1">
                        <FileText className="w-3 h-3 text-slate-400 shrink-0" />
                        <span>{conv.document_count} doc{conv.document_count !== 1 ? 's' : ''}</span>
                      </span>
                      <span className="flex items-center gap-1">
                        <MessageSquare className="w-3 h-3 text-slate-400 shrink-0" />
                        <span>{conv.message_count} msg{conv.message_count !== 1 ? 's' : ''}</span>
                      </span>
                    </div>
                  </>
                )}
              </div>
            )
          })
        )}

        {/* Load More Button for Pagination */}
        {hasMoreConversations && (
          <div className="pt-2 text-center">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={loadMoreConversations}
              isLoading={isLoadingConversations}
              leftIcon={<ChevronDown className="w-3.5 h-3.5" />}
              className="w-full text-xs text-slate-600"
            >
              Load more sessions
            </Button>
          </div>
        )}
      </div>

      {/* Delete Confirmation Modal */}
      <DeleteConversationModal
        isOpen={convToDelete !== null}
        conversation={convToDelete}
        isDeleting={isDeleting}
        onConfirm={handleConfirmDelete}
        onCancel={() => setConvToDelete(null)}
      />
    </aside>
  )
}

