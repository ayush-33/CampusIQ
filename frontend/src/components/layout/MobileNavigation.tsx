import React, { useEffect, useRef } from 'react'
import { FileText, MessageSquare, BookOpen, Sparkles, X } from 'lucide-react'
import { cn } from '../../lib/utils'
import type { ActiveTab } from './AppHeader'

export interface MobileNavigationProps {
  isOpen: boolean
  onClose: () => void
  activeTab: ActiveTab
  onSelectTab: (tab: ActiveTab) => void
}

export const MobileNavigation: React.FC<MobileNavigationProps> = ({
  isOpen,
  onClose,
  activeTab,
  onSelectTab,
}) => {
  const panelRef = useRef<HTMLDivElement>(null)

  // Close on Escape key press
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && isOpen) {
        onClose()
      }
    }
    if (isOpen) {
      window.addEventListener('keydown', handleKeyDown)
      // Prevent body scrolling when mobile drawer is open
      document.body.style.overflow = 'hidden'
    } else {
      document.body.style.overflow = ''
    }
    return () => {
      window.removeEventListener('keydown', handleKeyDown)
      document.body.style.overflow = ''
    }
  }, [isOpen, onClose])

  if (!isOpen) return null

  return (
    <div
      id="mobile-navigation"
      role="dialog"
      aria-modal="true"
      aria-label="Mobile Navigation"
      className="fixed inset-0 z-50 md:hidden"
    >
      {/* Backdrop */}
      <div
        className="fixed inset-0 bg-slate-900/40 backdrop-blur-xs transition-opacity duration-200"
        onClick={onClose}
        aria-hidden="true"
      />

      {/* Drawer Panel */}
      <div
        ref={panelRef}
        className="fixed inset-y-0 right-0 w-full max-w-xs bg-white shadow-xl flex flex-col z-10 transition-transform duration-200"
      >
        {/* Drawer Header */}
        <div className="flex items-center justify-between px-4 py-4 border-b border-[#f1edfa]">
          <div className="flex items-center gap-2.5">
            <div className="flex items-center justify-center w-7 h-7 rounded-lg bg-purple-600 text-white shadow-2xs">
              <BookOpen className="w-4 h-4" />
            </div>
            <span className="font-bold text-slate-900 text-sm tracking-tight">Navigation</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close menu"
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-[#f3effe] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-purple-500 cursor-pointer transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Drawer Navigation Links */}
        <div className="p-4 flex-1 overflow-y-auto space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 px-3 py-1">
            Workspaces
          </div>

          <button
            type="button"
            onClick={() => {
              onSelectTab('sessions')
              onClose()
            }}
            className={cn(
              'w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors text-left cursor-pointer',
              activeTab === 'sessions'
                ? 'bg-[#f3effe] text-purple-700 font-semibold border border-purple-200/60'
                : 'text-slate-700 hover:bg-[#faf8ff]'
            )}
          >
            <div className="flex items-center gap-3">
              <Sparkles className="w-4 h-4 text-purple-600 shrink-0" />
              <span>Study Sessions</span>
            </div>
            {activeTab === 'sessions' && (
              <span className="w-1.5 h-1.5 rounded-full bg-purple-600" />
            )}
          </button>

          <button
            type="button"
            onClick={() => {
              onSelectTab('ask')
              onClose()
            }}
            className={cn(
              'w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors text-left cursor-pointer',
              activeTab === 'ask'
                ? 'bg-[#f3effe] text-purple-700 font-semibold border border-purple-200/60'
                : 'text-slate-700 hover:bg-[#faf8ff]'
            )}
          >
            <div className="flex items-center gap-3">
              <MessageSquare className="w-4 h-4 text-purple-600 shrink-0" />
              <span>Ask & Chat</span>
            </div>
            {activeTab === 'ask' && (
              <span className="w-1.5 h-1.5 rounded-full bg-purple-600" />
            )}
          </button>

          <button
            type="button"
            onClick={() => {
              onSelectTab('documents')
              onClose()
            }}
            className={cn(
              'w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl text-sm font-medium transition-colors text-left cursor-pointer',
              activeTab === 'documents'
                ? 'bg-[#f3effe] text-purple-700 font-semibold border border-purple-200/60'
                : 'text-slate-700 hover:bg-[#faf8ff]'
            )}
          >
            <div className="flex items-center gap-3">
              <FileText className="w-4 h-4 text-purple-600 shrink-0" />
              <span>Document Library</span>
            </div>
            {activeTab === 'documents' && (
              <span className="w-1.5 h-1.5 rounded-full bg-purple-600" />
            )}
          </button>
        </div>

        {/* Drawer Footer Information */}
        <div className="p-4 border-t border-[#f1edfa] bg-[#faf8ff]">
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <Sparkles className="w-3.5 h-3.5 text-purple-600" />
            <span>VidyaAI Academic Platform</span>
          </div>
          <p className="text-[11px] text-slate-400 mt-1">
            Grounded academic study assistant with verified citations
          </p>
        </div>
      </div>
    </div>
  )
}
