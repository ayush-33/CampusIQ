import React from 'react'
import { AppShell } from './components/layout/AppShell'
import { DocumentLibrary } from './components/documents/DocumentLibrary'
import { QuestionWorkspace } from './components/qa/QuestionWorkspace'
import { ConversationSidebar } from './components/conversations/ConversationSidebar'
import { ConversationProvider } from './context/ConversationContext'

export const App: React.FC = () => {
  return (
    <ConversationProvider>
      <AppShell
        conversationSidebar={<ConversationSidebar />}
        documentWorkspace={<DocumentLibrary />}
        questionWorkspace={<QuestionWorkspace />}
      />
    </ConversationProvider>
  )
}

export default App
