import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor, fireEvent } from '@testing-library/react'
import { DocumentLibrary } from './DocumentLibrary'
import * as documentService from '../../services/documentService'
import { ApiError } from '../../services/apiClient'
import type { DocumentMetadata, DocumentListResponse } from '../../types/document'

const mockDoc1: DocumentMetadata = {
  id: 'doc-1',
  filename: 'Machine_Learning_Syllabus.pdf',
  content_type: 'application/pdf',
  size_bytes: 1048576, // 1 MB
  uploaded_at: '2026-10-27T12:00:00Z',
}

const mockDoc2: DocumentMetadata = {
  id: 'doc-2',
  filename: 'Lecture_01_Introduction.pdf',
  content_type: 'application/pdf',
  size_bytes: 2097152, // 2 MB
  uploaded_at: '2026-10-27T13:00:00Z',
}

describe('DocumentLibrary UI', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it('renders initial loading state and then empty library state', async () => {
    const listSpy = vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [],
      total: 0,
    })

    render(<DocumentLibrary />)

    // Verify initial loading state appears
    expect(screen.getByText(/loading document library/i)).toBeInTheDocument()

    // Wait for empty state
    await waitFor(() => {
      expect(screen.getByText(/no documents in library/i)).toBeInTheDocument()
    })

    expect(screen.getByText(/upload course syllabi/i)).toBeInTheDocument()
    expect(listSpy).toHaveBeenCalledTimes(1)
  })

  it('displays error alert with retry button when list request fails', async () => {
    vi.spyOn(documentService, 'listDocuments').mockRejectedValue(
      new ApiError('Failed to fetch documents', 500)
    )

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText(/failed to fetch documents/i)).toBeInTheDocument()
    })

    const retryBtn = screen.getByRole('button', { name: /retry loading/i })
    expect(retryBtn).toBeInTheDocument()
  })

  it('renders list of uploaded documents with formatted size and date', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [mockDoc1, mockDoc2],
      total: 2,
    })

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText('Machine_Learning_Syllabus.pdf')).toBeInTheDocument()
      expect(screen.getByText('Lecture_01_Introduction.pdf')).toBeInTheDocument()
    })

    // Check formatted sizes
    expect(screen.getByText('1 MB')).toBeInTheDocument()
    expect(screen.getByText('2 MB')).toBeInTheDocument()

    // Check actions are visible
    const processButtons = screen.getAllByRole('button', { name: /^process$/i })
    expect(processButtons.length).toBe(2)
  })

  it('client-side validation rejects non-PDF files', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [],
      total: 0,
    })
    const uploadSpy = vi.spyOn(documentService, 'uploadDocument')

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText(/no documents in library/i)).toBeInTheDocument()
    })

    const fileInput = screen.getByLabelText(/upload academic pdf document/i)
    const txtFile = new File(['hello'], 'test.txt', { type: 'text/plain' })

    fireEvent.change(fileInput, { target: { files: [txtFile] } })

    await waitFor(() => {
      expect(screen.getByText(/only pdf documents are supported/i)).toBeInTheDocument()
    })

    expect(uploadSpy).not.toHaveBeenCalled()
  })

  it('client-side validation rejects files exceeding 10 MiB limit', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [],
      total: 0,
    })
    const uploadSpy = vi.spyOn(documentService, 'uploadDocument')

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText(/no documents in library/i)).toBeInTheDocument()
    })

    const fileInput = screen.getByLabelText(/upload academic pdf document/i)
    // 11 MiB file
    const largeFile = new File([new ArrayBuffer(11 * 1024 * 1024)], 'large.pdf', {
      type: 'application/pdf',
    })

    fireEvent.change(fileInput, { target: { files: [largeFile] } })

    await waitFor(() => {
      expect(screen.getByText(/exceeds the 10 mib limit/i)).toBeInTheDocument()
    })

    expect(uploadSpy).not.toHaveBeenCalled()
  })

  it('handles document processing flow and updates session badge', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [mockDoc1],
      total: 1,
    })
    const processSpy = vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Document processed successfully',
      document_id: 'doc-1',
      document_name: 'Machine_Learning_Syllabus.pdf',
      total_pages: 4,
      total_chunks: 10,
      total_characters: 6500,
    })

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText('Machine_Learning_Syllabus.pdf')).toBeInTheDocument()
    })

    const processBtn = screen.getByRole('button', { name: /^process$/i })
    fireEvent.click(processBtn)

    await waitFor(() => {
      expect(processSpy).toHaveBeenCalledWith('doc-1')
      expect(screen.getByText(/processed \(10 chunks\)/i)).toBeInTheDocument()
    })
  })

  it('handles document indexing flow and updates session badge', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [mockDoc1],
      total: 1,
    })
    const indexSpy = vi.spyOn(documentService, 'indexDocument').mockResolvedValue({
      message: 'Document indexed successfully',
      document_id: 'doc-1',
      document_name: 'Machine_Learning_Syllabus.pdf',
      chunks_indexed: 10,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campus_iq_chunks',
    })

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText('Machine_Learning_Syllabus.pdf')).toBeInTheDocument()
    })

    const indexBtn = screen.getByRole('button', { name: /^index$/i })
    fireEvent.click(indexBtn)

    await waitFor(() => {
      expect(indexSpy).toHaveBeenCalledWith('doc-1')
      expect(screen.getByText(/indexed in chromadb/i)).toBeInTheDocument()
    })
  })

  it('shows friendly error when indexing is attempted before processing', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [mockDoc1],
      total: 1,
    })
    vi.spyOn(documentService, 'indexDocument').mockRejectedValue(
      new ApiError(
        'Document has not been processed yet. Process the document before indexing.',
        400
      )
    )

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText('Machine_Learning_Syllabus.pdf')).toBeInTheDocument()
    })

    const indexBtn = screen.getByRole('button', { name: /^index$/i })
    fireEvent.click(indexBtn)

    await waitFor(() => {
      expect(
        screen.getByText(/this document must be processed before indexing/i)
      ).toBeInTheDocument()
    })
  })

  it('handles deletion flow with accessible confirmation dialog', async () => {
    let currentDocs: DocumentMetadata[] = [mockDoc1]
    vi.spyOn(documentService, 'listDocuments').mockImplementation(async () => ({
      documents: [...currentDocs],
      total: currentDocs.length,
    } as DocumentListResponse))

    const deleteSpy = vi.spyOn(documentService, 'deleteDocument').mockImplementation(async (id: string) => {
      currentDocs = currentDocs.filter((d) => d.id !== id)
      return { message: 'Document deleted successfully', document_id: id }
    })

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText('Machine_Learning_Syllabus.pdf')).toBeInTheDocument()
    })

    // Click delete icon button
    const deleteBtn = screen.getByRole('button', {
      name: /delete machine_learning_syllabus\.pdf/i,
    })
    fireEvent.click(deleteBtn)

    // Modal should be open
    expect(screen.getByRole('alertdialog')).toBeInTheDocument()
    expect(screen.getByText(/delete academic document\?/i)).toBeInTheDocument()

    // Click Confirm "Delete Document" inside dialog
    const confirmBtn = screen.getByRole('button', { name: /^delete document$/i })
    fireEvent.click(confirmBtn)

    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith('doc-1')
      expect(screen.getByText(/no documents in library/i)).toBeInTheDocument()
    })
  })
})
