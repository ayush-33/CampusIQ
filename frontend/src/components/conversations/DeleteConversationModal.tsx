import React, { useEffect, useRef } from 'react'
import { AlertTriangle } from 'lucide-react'
import { Button } from '../common/Button'
import type { ConversationSummary } from '../../types/conversation'

export interface DeleteConversationModalProps {
  isOpen: boolean
  conversation: ConversationSummary | null
  isDeleting: boolean
  onConfirm: () => void
  onCancel: () => void
}

export const DeleteConversationModal: React.FC<DeleteConversationModalProps> = ({
  isOpen,
  conversation,
  isDeleting,
  onConfirm,
  onCancel,
}) => {
  const cancelButtonRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (isOpen) {
      cancelButtonRef.current?.focus()

      const handleKeyDown = (e: KeyboardEvent) => {
        if (e.key === 'Escape' && !isDeleting) {
          onCancel()
        }
      }
      window.addEventListener('keydown', handleKeyDown)
      return () => window.removeEventListener('keydown', handleKeyDown)
    }
  }, [isOpen, isDeleting, onCancel])

  if (!isOpen || !conversation) return null

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/60 backdrop-blur-xs transition-opacity duration-150 animate-in fade-in"
      onClick={(e) => {
        if (e.target === e.currentTarget && !isDeleting) {
          onCancel()
        }
      }}
      role="presentation"
    >
      <div
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="delete-conv-dialog-title"
        aria-describedby="delete-conv-dialog-description"
        className="w-full max-w-md bg-white rounded-2xl shadow-xl border border-slate-200/90 overflow-hidden transform transition-all duration-150"
      >
        <div className="p-5 sm:p-6">
          <div className="flex items-start gap-3.5">
            <div className="p-2.5 rounded-xl bg-rose-50 text-rose-600 border border-rose-100 shrink-0">
              <AlertTriangle className="w-5 h-5" />
            </div>
            <div className="min-w-0 flex-1">
              <h3
                id="delete-conv-dialog-title"
                className="text-base font-semibold text-slate-900 tracking-tight"
              >
                Delete Study Session?
              </h3>
              <p
                id="delete-conv-dialog-description"
                className="text-xs sm:text-sm text-slate-600 mt-1.5 leading-relaxed"
              >
                Are you sure you want to delete{' '}
                <span className="font-semibold text-slate-800 break-all">
                  &ldquo;{conversation.title}&rdquo;
                </span>
                ? This will permanently remove its message history and citations. Attached documents will remain safely in your library.
              </p>
            </div>
          </div>
        </div>

        <div className="px-5 py-3.5 sm:px-6 bg-slate-50 border-t border-slate-100 flex items-center justify-end gap-2.5">
          <Button
            ref={cancelButtonRef}
            variant="outline"
            size="sm"
            onClick={onCancel}
            disabled={isDeleting}
          >
            Cancel
          </Button>
          <Button
            variant="destructive"
            size="sm"
            onClick={onConfirm}
            isLoading={isDeleting}
          >
            Delete Session
          </Button>
        </div>
      </div>
    </div>
  )
}

