import { createContext, useContext } from 'react'
import type { ActiveTab } from '../components/layout/AppHeader'

export interface WorkspaceHeaderContextValue {
  isInsideAppShell: boolean
  headerPortalTarget: HTMLDivElement | null
  activeAppTab?: ActiveTab
  onSelectAppTab?: (tab: ActiveTab) => void
}

const WorkspaceHeaderContext = createContext<WorkspaceHeaderContextValue>({
  isInsideAppShell: false,
  headerPortalTarget: null,
})

export const WorkspaceHeaderProvider = WorkspaceHeaderContext.Provider

export function useWorkspaceHeader(): WorkspaceHeaderContextValue {
  return useContext(WorkspaceHeaderContext)
}
