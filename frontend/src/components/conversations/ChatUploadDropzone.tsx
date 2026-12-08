import React from 'react'
import { FileUp } from 'lucide-react'

export interface ChatUploadDropzoneOverlayProps {
  isDragOver: boolean
}

export const ChatUploadDropzoneOverlay: React.FC<ChatUploadDropzoneOverlayProps> = ({
  isDragOver,
}) => {
  if (!isDragOver) return null

  return (
    <div
      data-testid="chat-drag-overlay"
      className="absolute inset-0 z-30 flex flex-col items-center justify-center bg-purple-600/10 backdrop-blur-2xs border-2 border-dashed border-purple-500 rounded-2xl pointer-events-none p-6 animate-in fade-in zoom-in-95 duration-150"
    >
      <div className="w-16 h-16 rounded-2xl bg-white shadow-md border border-purple-200 flex items-center justify-center text-purple-600 mb-3 animate-bounce">
        <FileUp className="w-8 h-8" />
      </div>
      <p className="text-base font-bold text-purple-950">
        Drop academic PDF(s) to attach
      </p>
      <p className="text-xs text-purple-700/80 mt-1 max-w-sm text-center">
        Files will be uploaded, extracted, indexed with ChromaDB, and linked to this study session.
      </p>
    </div>
  )
}

