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
    <header className="shrink-0 sticky top-0 z-30 w-full bg-white/95 backdrop-blur-xs border-b border-[#f1edfa] shadow-2xs">
      <div className="w-full px-3.5 sm:px-5 lg:px-6">
        <div className="flex items-center justify-between h-12 sm:h-14 gap-3">
          {/* Brand Identity */}
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex items-center justify-center w-8 h-8 rounded-xl bg-[#7c3aed] text-white shadow-xs shrink-0">
              <BookOpen className="w-4 h-4" aria-hidden="true" />
            </div>
            <div className="min-w-0 flex items-center gap-2">
              <span className="text-base sm:text-lg font-bold text-slate-900 tracking-tight leading-none">
                VidyaAI
              </span>
              <span className="hidden sm:inline-flex items-center gap-1 px-1.5 py-0.5 rounded-md text-[10px] font-semibold bg-[#f3effe] text-purple-700 border border-[#e9d5ff]">
                <Sparkles className="w-2.5 h-2.5 text-purple-600" />
                Study Assistant
              </span>
            </div>
          </div>

          {/* Desktop / Tablet Section Navigation */}
          <nav aria-label="Primary" className="hidden md:flex items-center gap-1 bg-[#f3effe] p-1 rounded-xl border border-[#ede8fc]">
            <button
              type="button"
              onClick={() => onTabChange('ask')}
              aria-current={activeTab === 'ask' || activeTab === 'sessions' ? 'page' : undefined}
              className={cn(
                'flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all duration-150 cursor-pointer',
                activeTab === 'ask' || activeTab === 'sessions'
                  ? 'bg-white text-purple-700 shadow-2xs font-semibold'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-[#ede8fc]/60'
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
                'flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all duration-150 cursor-pointer',
                activeTab === 'documents'
                  ? 'bg-white text-purple-700 shadow-2xs font-semibold'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-[#ede8fc]/60'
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
              className="p-1.5 rounded-lg text-slate-600 hover:text-slate-900 hover:bg-[#f3effe] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-purple-500 cursor-pointer"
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

