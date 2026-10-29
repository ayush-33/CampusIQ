import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor, fireEvent } from '@testing-library/react'
import { QuestionWorkspace } from './QuestionWorkspace'
import * as qaService from '../../services/qaService'
import * as documentService from '../../services/documentService'
import { ApiError } from '../../services/apiClient'
import type { AskResponse } from '../../types/answer'
import type { SearchResponse } from '../../types/retrieval'

const mockDocs = [
  {
    id: 'doc-ai-101',
    filename: 'AI_Course_Notes.pdf',
    content_type: 'application/pdf',
    size_bytes: 2048,
    uploaded_at: '2026-10-27T12:00:00Z',
  },
]

describe('QuestionWorkspace UI', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: mockDocs,
      total: 1,
    })
  })

  it('renders initial Ask CampusIQ view with empty state cards and document options', async () => {
    render(<QuestionWorkspace />)

    expect(screen.getByText('Ask CampusIQ')).toBeInTheDocument()
    expect(screen.getByText(/Grounded academic answers synthesized with Gemini/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ask AI/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Search Passages/i })).toBeInTheDocument()

    // Verify document scope dropdown populated
    await waitFor(() => {
      expect(screen.getByText('AI_Course_Notes.pdf')).toBeInTheDocument()
    })

    // Check placeholder
    expect(
      screen.getByPlaceholderText(/Ask an academic question\.\.\./i)
    ).toBeInTheDocument()
  })

  it('switches between Ask AI and Semantic Search modes', async () => {
    render(<QuestionWorkspace />)

    const searchTab = screen.getByRole('button', { name: /Search Passages/i })
    fireEvent.click(searchTab)

    expect(screen.getByText('Semantic Passage Search')).toBeInTheDocument()
    expect(
      screen.getByText(/Direct vector passage retrieval/i)
    ).toBeInTheDocument()
    expect(
      screen.getByPlaceholderText(/Enter keywords or passage query\.\.\./i)
    ).toBeInTheDocument()

    // Switch back to Ask
    const askTab = screen.getByRole('button', { name: /Ask AI/i })
    fireEvent.click(askTab)

    expect(screen.getByText('Ask CampusIQ')).toBeInTheDocument()
  })

  it('validates empty questions before submitting', async () => {
    render(<QuestionWorkspace />)

    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    fireEvent.click(submitBtn)

    expect(screen.getByText('Please enter a question.')).toBeInTheDocument()
  })

  it('handles successful Ask Question with answer and validated citations', async () => {
    const mockAnswer: AskResponse = {
      question: 'What is deep learning?',
      answer: 'Deep learning uses layered neural networks to learn representations [S1].',
      citations: [
        {
          source_id: 'S1',
          document_id: 'doc-ai-101',
          document_name: 'AI_Course_Notes.pdf',
          page_number: 4,
          chunk_id: 'chk_nn_01',
          excerpt: 'Deep learning is based on artificial neural network architectures.',
        },
      ],
      retrieved_chunks_count: 2,
      insufficient_evidence: false,
    }
    const askSpy = vi.spyOn(qaService, 'askQuestion').mockResolvedValue(mockAnswer)

    render(<QuestionWorkspace />)

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'What is deep learning?' } })

    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    fireEvent.click(submitBtn)

    await waitFor(() => {
      expect(askSpy).toHaveBeenCalledWith({
        question: 'What is deep learning?',
        top_k: 5,
        document_id: null,
      })
    })

    // Verify answer text and citations
    await waitFor(() => {
      expect(
        screen.getByText(/Deep learning uses layered neural networks/i)
      ).toBeInTheDocument()
      expect(screen.getByText(/Validated Source Citations \(1\)/i)).toBeInTheDocument()
      expect(screen.getByText('[S1]')).toBeInTheDocument()
      expect(screen.getByText('Page 4')).toBeInTheDocument()
      expect(screen.getByText(/"Deep learning is based on artificial neural network architectures\."/i)).toBeInTheDocument()
      expect(screen.getByText('2 chunks analyzed')).toBeInTheDocument()
    })

    // Verify input cleared only after successful response
    expect(input).toHaveValue('')
    // Verify answered question remains visible in the answer card
    expect(screen.getByText(/“What is deep learning\?”/i)).toBeInTheDocument()
  })

  it('submits question with Enter key and clears input after success', async () => {
    const mockAnswer: AskResponse = {
      question: 'Explain transformers architecture',
      answer: 'Transformers use self-attention mechanisms [S1].',
      citations: [
        {
          source_id: 'S1',
          document_id: 'doc-ai-101',
          document_name: 'AI_Course_Notes.pdf',
          page_number: 8,
          chunk_id: 'chk_trans_01',
          excerpt: 'Transformers rely entirely on self-attention.',
        },
      ],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
    }
    const askSpy = vi.spyOn(qaService, 'askQuestion').mockResolvedValue(mockAnswer)

    render(<QuestionWorkspace />)

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Explain transformers architecture' } })

    // Submit using Enter key on form input
    const form = input.closest('form')!
    fireEvent.submit(form)

    await waitFor(() => {
      expect(askSpy).toHaveBeenCalledWith({
        question: 'Explain transformers architecture',
        top_k: 5,
        document_id: null,
      })
    })

    await waitFor(() => {
      expect(screen.getByText(/Transformers use self-attention mechanisms/i)).toBeInTheDocument()
    })

    // Input should be cleared after success
    expect(input).toHaveValue('')
    expect(screen.getByText(/“Explain transformers architecture”/i)).toBeInTheDocument()
  })

  it('preserves the submitted question in the input when the request fails', async () => {
    vi.spyOn(qaService, 'askQuestion').mockRejectedValue(
      new ApiError('Gemini answer generation service is not properly configured.', 503)
    )

    render(<QuestionWorkspace />)

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'What is gradient descent?' } })

    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    fireEvent.click(submitBtn)

    await waitFor(() => {
      expect(
        screen.getByText('Gemini answer generation service is not properly configured.')
      ).toBeInTheDocument()
      expect(screen.getByRole('button', { name: /Try Again/i })).toBeInTheDocument()
    })

    // Critical Part A requirement: Question MUST be preserved on failure so the user can retry
    expect(input).toHaveValue('What is gradient descent?')
  })

  it('rejects whitespace-only question and does not submit request', async () => {
    const askSpy = vi.spyOn(qaService, 'askQuestion')

    render(<QuestionWorkspace />)

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: '    ' } })

    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    fireEvent.click(submitBtn)

    expect(screen.getByText('Please enter a question.')).toBeInTheDocument()
    expect(askSpy).not.toHaveBeenCalled()
  })

  it('disables input and button during loading to prevent duplicate requests', async () => {
    let resolveAsk: (value: AskResponse) => void = () => {}
    const askPromise = new Promise<AskResponse>((resolve) => {
      resolveAsk = resolve
    })
    const askSpy = vi.spyOn(qaService, 'askQuestion').mockReturnValue(askPromise)

    render(<QuestionWorkspace />)

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Slow query running...' } })

    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    fireEvent.click(submitBtn)

    // During loading: input and button are disabled
    expect(input).toBeDisabled()
    expect(submitBtn).toBeDisabled()

    // Repeated clicks while loading should be ignored
    fireEvent.click(submitBtn)
    expect(askSpy).toHaveBeenCalledTimes(1)

    // Complete the request
    resolveAsk({
      question: 'Slow query running...',
      answer: 'Done!',
      citations: [],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
    })

    await waitFor(() => {
      expect(input).not.toBeDisabled()
    })
    expect(input).toHaveValue('')
  })

  it('displays warning banner when insufficient_evidence is true', async () => {
    const mockInsufficientAnswer: AskResponse = {
      question: 'What is quantum teleportation?',
      answer: 'I cannot answer this question based on the provided course notes.',
      citations: [],
      retrieved_chunks_count: 3,
      insufficient_evidence: true,
    }
    vi.spyOn(qaService, 'askQuestion').mockResolvedValue(mockInsufficientAnswer)

    render(<QuestionWorkspace />)

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'What is quantum teleportation?' } })

    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    fireEvent.click(submitBtn)

    await waitFor(() => {
      expect(
        screen.getByText(/Insufficient Evidence in Indexed Materials/i)
      ).toBeInTheDocument()
      expect(
        screen.getByText(/I cannot answer this question based on the provided course notes\./i)
      ).toBeInTheDocument()
    })
  })

  it('handles successful semantic search and displays ranked passages with similarity scores', async () => {
    const mockSearchRes: SearchResponse = {
      query: 'backpropagation',
      results_count: 1,
      results: [
        {
          chunk_id: 'chk_bp_01',
          document_id: 'doc-ai-101',
          document_name: 'AI_Course_Notes.pdf',
          page_number: 12,
          chunk_index: 3,
          text: 'Backpropagation computes the gradient of the loss function with respect to weights.',
          distance: 0.12,
          similarity: 0.88,
        },
      ],
    }
    const searchSpy = vi.spyOn(qaService, 'searchDocuments').mockResolvedValue(mockSearchRes)

    render(<QuestionWorkspace />)

    // Switch to search mode
    fireEvent.click(screen.getByRole('button', { name: /Search Passages/i }))

    const input = screen.getByLabelText(/Search academic passages/i)
    fireEvent.change(input, { target: { value: 'backpropagation' } })

    const submitBtn = screen.getByRole('button', { name: /Submit search/i })
    fireEvent.click(submitBtn)

    await waitFor(() => {
      expect(searchSpy).toHaveBeenCalledWith({
        query: 'backpropagation',
        top_k: 5,
        document_id: null,
      })
    })

    // Verify search result display
    await waitFor(() => {
      expect(screen.getByText(/Retrieved Passages \(1\)/i)).toBeInTheDocument()
      expect(screen.getByText('88.0%')).toBeInTheDocument()
      expect(screen.getByText('Page 12')).toBeInTheDocument()
      expect(
        screen.getByText(/Backpropagation computes the gradient/i)
      ).toBeInTheDocument()
    })
  })

  it('applies selected document filter to search request', async () => {
    const mockSearchRes: SearchResponse = {
      query: 'neural networks',
      results_count: 0,
      results: [],
    }
    const searchSpy = vi.spyOn(qaService, 'searchDocuments').mockResolvedValue(mockSearchRes)

    render(<QuestionWorkspace />)

    // Switch to search mode
    fireEvent.click(screen.getByRole('button', { name: /Search Passages/i }))

    // Wait for documents to load and select document
    await waitFor(() => {
      expect(screen.getByText('AI_Course_Notes.pdf')).toBeInTheDocument()
    })
    const select = screen.getByRole('combobox')
    fireEvent.change(select, { target: { value: 'doc-ai-101' } })

    const input = screen.getByLabelText(/Search academic passages/i)
    fireEvent.change(input, { target: { value: 'neural networks' } })

    fireEvent.click(screen.getByRole('button', { name: /Submit search/i }))

    await waitFor(() => {
      expect(searchSpy).toHaveBeenCalledWith({
        query: 'neural networks',
        top_k: 5,
        document_id: 'doc-ai-101',
      })
    })

    // Empty results message
    await waitFor(() => {
      expect(screen.getByText('No matching passages found')).toBeInTheDocument()
    })
  })
})
