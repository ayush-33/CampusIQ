import React from 'react'
import { AppShell } from './components/layout/AppShell'
import { DocumentLibrary } from './components/documents/DocumentLibrary'
import { QuestionWorkspace } from './components/qa/QuestionWorkspace'

export const App: React.FC = () => {
  return (
    <AppShell
      documentWorkspace={<DocumentLibrary />}
      questionWorkspace={<QuestionWorkspace />}
    />
  )
}


export default App
