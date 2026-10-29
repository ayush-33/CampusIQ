import React, { useState } from 'react'
import { AppHeader, type ActiveTab } from './AppHeader'
import { MobileNavigation } from './MobileNavigation'
import { cn } from '../../lib/utils'

export interface AppShellProps {
  documentWorkspace: React.ReactNode
  questionWorkspace: React.ReactNode
}

export const AppShell: React.FC<AppShellProps> = ({
  documentWorkspace,
  questionWorkspace,
}) => {
  const [activeTab, setActiveTab] = useState<ActiveTab>('documents')
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false)

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900 w-full overflow-x-hidden">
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
      <main className="flex-1 w-full max-w-7xl mx-auto px-3 sm:px-6 lg:px-8 py-4 sm:py-6">
        {/* Mobile View Switcher Tabs (visible on mobile only, < 768px) */}
        <div className="flex md:hidden mb-4 p-1 bg-slate-200/70 rounded-xl border border-slate-200">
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
            Document Library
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
            Ask CampusIQ
          </button>
        </div>

        {/* Desktop Layout: Side-by-Side 2-Column Grid (lg+) */}
        {/* Tablet Layout: 2-Column or Stacked */}
        {/* Mobile Layout: Responsive Active Tab */}
        <div className="w-full">
          {/* Mobile Single-Pane Display (< 768px) */}
          <div className="block md:hidden">
            {activeTab === 'documents' ? (
              <div className="w-full min-w-0">{documentWorkspace}</div>
            ) : (
              <div className="w-full min-w-0">{questionWorkspace}</div>
            )}
          </div>

          {/* Tablet & Desktop Dual-Pane Grid (>= 768px) */}
          <div className="hidden md:grid md:grid-cols-12 gap-5 lg:gap-6 items-start">
            <section
              aria-label="Document Management Library"
              className="md:col-span-5 lg:col-span-4 min-w-0"
            >
              {documentWorkspace}
            </section>
            <section
              aria-label="Academic Question and Answer Workspace"
              className="md:col-span-7 lg:col-span-8 min-w-0"
            >
              {questionWorkspace}
            </section>
          </div>
        </div>
      </main>

      {/* Minimal Academic Footer */}
      <footer className="w-full border-t border-slate-200/80 bg-white/80 py-3 sm:py-4 px-4 sm:px-6">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2 text-center sm:text-left text-xs text-slate-500">
          <p>
            CampusIQ — AI Academic Knowledge Assistant • Final Year Project
          </p>
          <p className="text-[11px] text-slate-400">
            Powered by FastAPI, PyMuPDF, ChromaDB & Google Gemini
          </p>
        </div>
      </footer>
    </div>
  )
}
