import React from 'react'
import { BookOpen, Sparkles, Menu, X, FileText, MessageSquare } from 'lucide-react'
import { cn } from '../../lib/utils'

export type ActiveTab = 'documents' | 'ask' | 'sessions'

export interface AppHeaderProps {
  activeTab: ActiveTab
  onTabChange: (tab: ActiveTab) => void
  isMobileMenuOpen: boolean
  onToggleMobileMenu: () => void
}

export const AppHeader: React.FC<AppHeaderProps> = ({
  activeTab,
  onTabChange,
  isMobileMenuOpen,
  onToggleMobileMenu,
}) => {
  return (
    <header className="shrink-0 sticky top-0 z-30 w-full bg-white/95 backdrop-blur-xs border-b border-slate-200/90 shadow-2xs">
      <div className="max-w-7xl mx-auto px-3.5 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-14 sm:h-16 gap-3">
          {/* Brand Identity */}
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex items-center justify-center w-8 h-8 sm:w-9 sm:h-9 rounded-lg bg-indigo-600 text-white shadow-xs shrink-0">
              <BookOpen className="w-4 h-4 sm:w-5 sm:h-5" aria-hidden="true" />
            </div>
            <div className="min-w-0 flex flex-col">
              <div className="flex items-center gap-2">
                <span className="text-base sm:text-lg font-bold text-slate-900 tracking-tight leading-none">
                  VidyaAI
                </span>
                <span className="hidden sm:inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-semibold bg-indigo-50 text-indigo-700 border border-indigo-200/70">
                  <Sparkles className="w-2.5 h-2.5" />
                  Study Assistant
                </span>
              </div>
              <p className="text-[11px] sm:text-xs text-slate-500 truncate leading-tight mt-0.5">
                Your academic knowledge assistant
              </p>
            </div>
          </div>

          {/* Desktop / Tablet Section Navigation */}
          <nav aria-label="Primary" className="hidden md:flex items-center gap-1 bg-slate-100/90 p-1 rounded-lg border border-slate-200/80">
            <button
              type="button"
              onClick={() => onTabChange('ask')}
              aria-current={activeTab === 'ask' || activeTab === 'sessions' ? 'page' : undefined}
              className={cn(
                'flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-all duration-150 cursor-pointer',
                activeTab === 'ask' || activeTab === 'sessions'
                  ? 'bg-white text-indigo-700 shadow-2xs font-semibold'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-slate-200/60'
              )}
            >
              <MessageSquare className="w-3.5 h-3.5" />
              <span>Study Sessions & Ask</span>
            </button>
            <button
              type="button"
              onClick={() => onTabChange('documents')}
              aria-current={activeTab === 'documents' ? 'page' : undefined}
              className={cn(
                'flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-all duration-150 cursor-pointer',
                activeTab === 'documents'
                  ? 'bg-white text-indigo-700 shadow-2xs font-semibold'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-slate-200/60'
              )}
            >
              <FileText className="w-3.5 h-3.5" />
              <span>Document Library</span>
            </button>
          </nav>

          {/* Mobile Menu Toggle Button */}
          <div className="flex md:hidden items-center">
            <button
              type="button"
              onClick={onToggleMobileMenu}
              aria-expanded={isMobileMenuOpen}
              aria-controls="mobile-navigation"
              aria-label={isMobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
              className="p-2 rounded-lg text-slate-600 hover:text-slate-900 hover:bg-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 cursor-pointer"
            >
              {isMobileMenuOpen ? (
                <X className="w-5 h-5" aria-hidden="true" />
              ) : (
                <Menu className="w-5 h-5" aria-hidden="true" />
              )}
            </button>
          </div>
        </div>
      </div>
    </header>
  )
}
