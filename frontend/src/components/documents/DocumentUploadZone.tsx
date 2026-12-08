import React, { useState, useRef } from 'react'
import { Upload, FileUp, AlertCircle } from 'lucide-react'
import { Button } from '../common/Button'
import { cn } from '../../lib/utils'

const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024 // 10 MiB

export interface DocumentUploadZoneProps {
  onUpload: (file: File) => Promise<void>
  isUploading: boolean
}

export const DocumentUploadZone: React.FC<DocumentUploadZoneProps> = ({
  onUpload,
  isUploading,
}) => {
  const [isDragOver, setIsDragOver] = useState(false)
  const [validationError, setValidationError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const validateAndUpload = async (file: File) => {
    setValidationError(null)

    // Validate PDF type
    const isPdf =
      file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf')
    if (!isPdf) {
      setValidationError('Only PDF documents are supported (.pdf).')
      return
    }

    // Validate size limit (10 MiB)
    if (file.size > MAX_FILE_SIZE_BYTES) {
      setValidationError(
        `File size (${(file.size / (1024 * 1024)).toFixed(1)} MiB) exceeds the 10 MiB limit.`
      )
      return
    }

    try {
      await onUpload(file)
    } finally {
      // Clear file input so the same file can be selected again if needed
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) {
      validateAndUpload(file)
    }
  }

  const handleDragEnter = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    e.stopPropagation()
    setIsDragOver(true)
  }

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    e.stopPropagation()
    if (!isDragOver) setIsDragOver(true)
  }

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    e.stopPropagation()
    // Check if leaving to outside the dropzone
    if (!e.currentTarget.contains(e.relatedTarget as Node)) {
      setIsDragOver(false)
    }
  }

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    e.stopPropagation()
    setIsDragOver(false)

    if (isUploading) return

    const file = e.dataTransfer.files?.[0]
    if (file) {
      validateAndUpload(file)
    }
  }

  return (
    <div className="w-full">
      <div
        onDragEnter={handleDragEnter}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={cn(
          'relative border-2 border-dashed rounded-xl p-4 sm:p-5 text-center transition-all duration-150',
          'flex flex-col items-center justify-center min-h-[140px]',
          isDragOver
            ? 'border-purple-500 bg-[#f3effe]/70 ring-4 ring-purple-500/10'
            : 'border-purple-200/70 hover:border-purple-300 bg-[#faf8ff] hover:bg-[#f3effe]/50',
          isUploading && 'opacity-60 pointer-events-none'
        )}
      >
        <input
          ref={fileInputRef}
          type="file"
          id="academic-pdf-upload"
          accept="application/pdf,.pdf"
          aria-label="Upload Academic PDF Document"
          onChange={handleFileChange}
          disabled={isUploading}
          className="sr-only"
        />

        <div className="w-10 h-10 rounded-xl bg-white border border-[#f1edfa] flex items-center justify-center text-purple-600 mb-2.5 shadow-2xs">
          {isUploading ? (
            <Upload className="w-5 h-5 animate-bounce" />
          ) : (
            <FileUp className="w-5 h-5" />
          )}
        </div>

        <p className="text-xs sm:text-sm font-medium text-slate-800">
          <label
            htmlFor="academic-pdf-upload"
            className="text-purple-600 hover:text-purple-700 underline font-semibold cursor-pointer focus:outline-none focus:ring-2 focus:ring-purple-500 focus:ring-offset-1 rounded-sm"
          >
            Click to upload
          </label>{' '}
          or drag and drop
        </p>

        <p className="text-[11px] text-slate-500 mt-1">
          PDF format only • Maximum 10 MiB
        </p>

        <div className="mt-3">
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
            isLoading={isUploading}
            leftIcon={<Upload className="w-3.5 h-3.5" />}
          >
            {isUploading ? 'Uploading PDF...' : 'Select PDF File'}
          </Button>
        </div>
      </div>

      {validationError && (
        <div
          role="alert"
          className="mt-2.5 p-2.5 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-xs flex items-center gap-2 animate-in fade-in"
        >
          <AlertCircle className="w-4 h-4 shrink-0 text-rose-500" />
          <span className="flex-1">{validationError}</span>
          <button
            type="button"
            onClick={() => setValidationError(null)}
            className="text-rose-500 hover:text-rose-700 font-bold ml-1 px-1 cursor-pointer"
            aria-label="Dismiss validation error"
          >
            ×
          </button>
        </div>
      )}
    </div>
  )
}
