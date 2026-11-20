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
    <div className="h-screen h-[100dvh] flex flex-col bg-[var(--canvas,#faf8ff)] text-[var(--text-main,#0f172a)] w-full overflow-hidden">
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
      <main className="flex-1 min-h-0 w-full flex flex-col overflow-hidden">
        {/* Mobile View Switcher Tabs (visible on mobile only, < 768px) */}
        <div className="flex md:hidden p-2.5 pb-0 shrink-0">
          <div className="flex w-full p-1 bg-[#f3effe] rounded-xl border border-[#ede8fc]">
            <button
              type="button"
              onClick={() => setActiveTab('sessions')}
              className={cn(
                'flex-1 py-1.5 text-xs font-semibold rounded-lg transition-all duration-150 cursor-pointer',
                activeTab === 'sessions'
                  ? 'bg-white text-purple-700 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              )}
            >
              Sessions
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('ask')}
              className={cn(
                'flex-1 py-1.5 text-xs font-semibold rounded-lg transition-all duration-150 cursor-pointer',
                activeTab === 'ask'
                  ? 'bg-white text-purple-700 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              )}
            >
              Chat
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('documents')}
              className={cn(
                'flex-1 py-1.5 text-xs font-semibold rounded-lg transition-all duration-150 cursor-pointer',
                activeTab === 'documents'
                  ? 'bg-white text-purple-700 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              )}
            >
              Documents
            </button>
          </div>
        </div>

        {/* Workspace Display Area */}
        <div className="w-full flex-1 min-h-0 flex flex-col overflow-hidden">
          {/* Mobile Single-Pane Display (< 768px) */}
          <div className="block md:hidden flex-1 min-h-0 h-full p-2 pt-2">
            {activeTab === 'sessions' ? (
              <div className="w-full h-full min-h-0">{conversationSidebar}</div>
            ) : activeTab === 'documents' ? (
              <div className="w-full h-full min-h-0">{documentWorkspace}</div>
            ) : (
              <div className="w-full h-full min-h-0">{questionWorkspace}</div>
            )}
          </div>

          {/* Tablet & Desktop Full-Width Flex Workspace (>= 768px) */}
          <div className="hidden md:flex flex-row items-stretch w-full h-full min-h-0 overflow-hidden">
            <section
              aria-label={
                activeTab === 'documents'
                  ? 'Document Management Library'
                  : 'Study Sessions Sidebar'
              }
              className="w-64 md:w-68 lg:w-72 xl:w-80 shrink-0 h-full min-h-0 flex flex-col overflow-hidden border-r border-[#f1edfa] bg-[#f8f6fc]"
            >
              {activeTab === 'documents' ? documentWorkspace : conversationSidebar}
            </section>
            <section
              aria-label="Academic Question and Answer Workspace"
              className="flex-1 min-w-0 h-full flex flex-col overflow-hidden bg-white"
            >
              {questionWorkspace}
            </section>
          </div>
        </div>
      </main>

      {/* Minimal Academic Footer */}
      <footer className="shrink-0 w-full border-t border-[#f1edfa] bg-white py-1.5 px-4">
        <div className="w-full flex flex-col sm:flex-row items-center justify-between gap-1 text-center sm:text-left text-xs text-slate-500">
          <p className="text-[11px] text-slate-500">
            VidyaAI — AI Academic Knowledge Assistant • Study & Research Platform
          </p>
          <p className="text-[10px] text-slate-400">
            Powered by FastAPI, PyMuPDF, ChromaDB & Google Gemini
          </p>
        </div>
      </footer>
    </div>
  )
}

