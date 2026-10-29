import React, { useEffect, useRef } from 'react'
import { AlertTriangle } from 'lucide-react'
import { Button } from '../common/Button'
import type { DocumentMetadata } from '../../types/document'

export interface DeleteConfirmModalProps {
  isOpen: boolean
  document: DocumentMetadata | null
  isDeleting: boolean
  onConfirm: () => void
  onCancel: () => void
}

export const DeleteConfirmModal: React.FC<DeleteConfirmModalProps> = ({
  isOpen,
  document,
  isDeleting,
  onConfirm,
  onCancel,
}) => {
  const cancelButtonRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (isOpen) {
      // Focus the cancel button for safe keyboard accessibility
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

  if (!isOpen || !document) return null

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
        aria-labelledby="delete-dialog-title"
        aria-describedby="delete-dialog-description"
        className="w-full max-w-md bg-white rounded-2xl shadow-xl border border-slate-200/90 overflow-hidden transform transition-all duration-150"
      >
        <div className="p-5 sm:p-6">
          <div className="flex items-start gap-3.5">
            <div className="p-2.5 rounded-xl bg-rose-50 text-rose-600 border border-rose-100 shrink-0">
              <AlertTriangle className="w-5 h-5" />
            </div>
            <div className="min-w-0 flex-1">
              <h3
                id="delete-dialog-title"
                className="text-base font-semibold text-slate-900 tracking-tight"
              >
                Delete Academic Document?
              </h3>
              <p
                id="delete-dialog-description"
                className="text-xs sm:text-sm text-slate-600 mt-1.5 leading-relaxed"
              >
                Are you sure you want to permanently delete{' '}
                <span className="font-semibold text-slate-800 break-all">
                  "{document.filename}"
                </span>
                ? This will remove the stored PDF, extracted chunks, and vector embeddings from the backend.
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
            Delete Document
          </Button>
        </div>
      </div>
    </div>
  )
}
