import React, { useState } from 'react'
import { AppHeader, type ActiveTab } from './AppHeader'
import { MobileNavigation } from './MobileNavigation'
import { cn } from '../../lib/utils'

export interface AppShellProps {
  documentWorkspace: React.ReactNode
  questionWorkspace: React.ReactNode
  conversationSidebar?: React.ReactNode
}

export const AppShell: React.FC<AppShellProps> = ({
  documentWorkspace,
  questionWorkspace,
  conversationSidebar,
}) => {
  const [activeTab, setActiveTab] = useState<ActiveTab>('ask')
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false)

  return (
    <div className="h-screen h-[100dvh] flex flex-col bg-slate-50 text-slate-900 w-full overflow-hidden">
      {/* Primary Application Header */}
      <AppHeader
        activeTab={activeTab}
        onTabChange={setActiveTab}
        isMobileMenuOpen={isMobileMenuOpen}
        onToggleMobileMenu={() => setIsMobileMenuOpen((prev) => !prev)}
      />

      {/* Mobile Drawer Navigation */}
      <MobileNavigation
        isOpen={isMobileMenuOpen}
        onClose={() => setIsMobileMenuOpen(false)}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
      />

      {/* Main Responsive Workspace */}
      <main className="flex-1 min-h-0 w-full max-w-7xl mx-auto px-3 sm:px-6 lg:px-8 py-3 sm:py-4 flex flex-col overflow-hidden">
        {/* Mobile View Switcher Tabs (visible on mobile only, < 768px) */}
        <div className="flex md:hidden mb-2.5 p-1 bg-slate-200/70 rounded-xl border border-slate-200 shrink-0">
          <button
            type="button"
            onClick={() => setActiveTab('sessions')}
            className={cn(
              'flex-1 py-2 text-xs font-semibold rounded-lg transition-all duration-150 cursor-pointer',
              activeTab === 'sessions'
                ? 'bg-white text-indigo-700 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            )}
          >
            Sessions
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('ask')}
            className={cn(
              'flex-1 py-2 text-xs font-semibold rounded-lg transition-all duration-150 cursor-pointer',
              activeTab === 'ask'
                ? 'bg-white text-indigo-700 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            )}
          >
            Chat
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('documents')}
            className={cn(
              'flex-1 py-2 text-xs font-semibold rounded-lg transition-all duration-150 cursor-pointer',
              activeTab === 'documents'
                ? 'bg-white text-indigo-700 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            )}
          >
            Documents
          </button>
        </div>

        {/* Workspace Display Area */}
        <div className="w-full flex-1 min-h-0 flex flex-col overflow-hidden">
          {/* Mobile Single-Pane Display (< 768px) */}
          <div className="block md:hidden flex-1 min-h-0 h-full">
            {activeTab === 'sessions' ? (
              <div className="w-full h-full min-h-0">{conversationSidebar}</div>
            ) : activeTab === 'documents' ? (
              <div className="w-full h-full min-h-0">{documentWorkspace}</div>
            ) : (
              <div className="w-full h-full min-h-0">{questionWorkspace}</div>
            )}
          </div>

          {/* Tablet & Desktop Dual-Pane Grid (>= 768px) */}
          <div className="hidden md:grid md:grid-cols-12 gap-5 lg:gap-6 items-stretch h-full min-h-0">
            <section
              aria-label={
                activeTab === 'documents'
                  ? 'Document Management Library'
                  : 'Study Sessions Sidebar'
              }
              className="md:col-span-5 lg:col-span-4 h-full min-h-0 flex flex-col overflow-hidden"
            >
              {activeTab === 'documents' ? documentWorkspace : conversationSidebar}
            </section>
            <section
              aria-label="Academic Question and Answer Workspace"
              className="md:col-span-7 lg:col-span-8 h-full min-h-0 flex flex-col overflow-hidden"
            >
              {questionWorkspace}
            </section>
          </div>
        </div>
      </main>

      {/* Minimal Academic Footer */}
      <footer className="shrink-0 w-full border-t border-slate-200/80 bg-white/80 py-2 sm:py-2.5 px-4 sm:px-6">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-1 text-center sm:text-left text-xs text-slate-500">
          <p>
            VidyaAI — AI Academic Knowledge Assistant • Study & Research Platform
          </p>
          <p className="text-[11px] text-slate-400">
            Powered by FastAPI, PyMuPDF, ChromaDB & Google Gemini
          </p>
        </div>
      </footer>
    </div>
  )
}
