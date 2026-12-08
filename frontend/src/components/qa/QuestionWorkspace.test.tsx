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
    localStorage.clear()
    vi.restoreAllMocks()
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: mockDocs,
      total: 1,
    })
  })

  it('renders initial Ask VidyaAI view with empty state cards and document options', async () => {
    render(<QuestionWorkspace />)

    expect(screen.getByRole('button', { name: /Ask AI/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ask AI/i })).toHaveAttribute('aria-pressed', 'true')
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

    expect(screen.getByRole('button', { name: /Search Passages/i })).toHaveAttribute('aria-pressed', 'true')
    expect(
      screen.getByText(/Direct vector passage retrieval/i)
    ).toBeInTheDocument()
    expect(
      screen.getByPlaceholderText(/Enter keywords or passage query\.\.\./i)
    ).toBeInTheDocument()

    // Switch back to Ask
    const askTab = screen.getByRole('button', { name: /Ask AI/i })
    fireEvent.click(askTab)

    expect(screen.getByRole('button', { name: /Ask AI/i })).toHaveAttribute('aria-pressed', 'true')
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
        answer_mode: 'document_plus_explanation',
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
        answer_mode: 'document_plus_explanation',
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

  it('supports selecting multiple documents and sends document_ids in askQuestion', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [
        {
          id: 'doc-1',
          filename: 'Algorithms.pdf',
          content_type: 'application/pdf',
          size_bytes: 1024,
          uploaded_at: '2026-10-27T12:00:00Z',
        },
        {
          id: 'doc-2',
          filename: 'Operating_Systems.pdf',
          content_type: 'application/pdf',
          size_bytes: 2048,
          uploaded_at: '2026-10-27T12:00:00Z',
        },
      ],
      total: 2,
    })
    const mockAnswer: AskResponse = {
      question: 'Compare algorithms',
      answer: 'Algorithms manage efficiency [S1], and OS schedules tasks [S2].',
      citations: [],
      retrieved_chunks_count: 2,
      insufficient_evidence: false,
    }
    const askSpy = vi.spyOn(qaService, 'askQuestion').mockResolvedValue(mockAnswer)

    render(<QuestionWorkspace />)

    // Wait for documents to load
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Multi/i })).toBeInTheDocument()
    })

    // Open multi-select panel
    fireEvent.click(screen.getByRole('button', { name: /Multi/i }))

    // Both checkboxes should be visible
    const checkboxes = screen.getAllByRole('checkbox')
    expect(checkboxes.length).toBe(2)

    // Check both documents
    fireEvent.click(checkboxes[0])
    fireEvent.click(checkboxes[1])

    // Close panel
    fireEvent.click(screen.getByRole('button', { name: /Done/i }))

    // Verify selected document pills are rendered
    expect(screen.getAllByText('Algorithms.pdf').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText('Operating_Systems.pdf').length).toBeGreaterThanOrEqual(1)

    // Submit question
    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Compare algorithms' } })
    fireEvent.click(screen.getByRole('button', { name: /Submit question/i }))

    await waitFor(() => {
      expect(askSpy).toHaveBeenCalledWith({
        question: 'Compare algorithms',
        top_k: 5,
        document_id: null,
        document_ids: ['doc-1', 'doc-2'],
        answer_mode: 'document_plus_explanation',
      })
    })
  })

  it('supports selecting multiple documents and sends document_ids in searchDocuments', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [
        {
          id: 'doc-1',
          filename: 'Algorithms.pdf',
          content_type: 'application/pdf',
          size_bytes: 1024,
          uploaded_at: '2026-10-27T12:00:00Z',
        },
        {
          id: 'doc-2',
          filename: 'Operating_Systems.pdf',
          content_type: 'application/pdf',
          size_bytes: 2048,
          uploaded_at: '2026-10-27T12:00:00Z',
        },
      ],
      total: 2,
    })
    const mockSearchRes: SearchResponse = {
      query: 'processes',
      results_count: 0,
      results: [],
    }
    const searchSpy = vi.spyOn(qaService, 'searchDocuments').mockResolvedValue(mockSearchRes)

    render(<QuestionWorkspace />)

    // Switch to search mode
    fireEvent.click(screen.getByRole('button', { name: /Search Passages/i }))

    // Wait for documents to load
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Multi/i })).toBeInTheDocument()
    })

    // Open multi-select panel
    fireEvent.click(screen.getByRole('button', { name: /Multi/i }))

    // Check both documents
    const checkboxes = screen.getAllByRole('checkbox')
    fireEvent.click(checkboxes[0])
    fireEvent.click(checkboxes[1])

    // Close panel
    fireEvent.click(screen.getByRole('button', { name: /Done/i }))

    // Submit search
    const input = screen.getByLabelText(/Search academic passages/i)
    fireEvent.change(input, { target: { value: 'processes' } })
    fireEvent.click(screen.getByRole('button', { name: /Submit search/i }))

    await waitFor(() => {
      expect(searchSpy).toHaveBeenCalledWith({
        query: 'processes',
        top_k: 5,
        document_id: null,
        document_ids: ['doc-1', 'doc-2'],
      })
    })
  })

  it('communicates empty selection means All Documents and provides clear empty state when no documents exist', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [],
      total: 0,
    })

    render(<QuestionWorkspace />)

    await waitFor(() => {
      expect(screen.getAllByText(/All Documents \(0\)/i).length).toBeGreaterThanOrEqual(1)
      expect(screen.getByText(/No indexed documents in library/i)).toBeInTheDocument()
    })
  })

  it('displays answer mode selector with default Doc + AI Explanation mode', () => {
    render(<QuestionWorkspace />)

    expect(screen.getByText('Answer Mode:')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Doc \+ AI Explanation/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Strict Document/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /General Tutor/i })).toBeInTheDocument()

    // Default mode is pressed
    expect(screen.getByRole('button', { name: /Doc \+ AI Explanation/i })).toHaveAttribute(
      'aria-pressed',
      'true'
    )
  })

  it('switches between answer modes and sends selected mode in askQuestion', async () => {
    const mockAnswer: AskResponse = {
      question: 'Explain Dijkstra',
      answer: 'Dijkstra computes shortest paths.',
      citations: [],
      retrieved_chunks_count: 0,
      insufficient_evidence: false,
      answer_mode: 'general_tutor',
    }
    const askSpy = vi.spyOn(qaService, 'askQuestion').mockResolvedValue(mockAnswer)

    render(<QuestionWorkspace />)

    // Switch to General Tutor
    const tutorBtn = screen.getByRole('button', { name: /General Tutor/i })
    fireEvent.click(tutorBtn)
    expect(tutorBtn).toHaveAttribute('aria-pressed', 'true')

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Explain Dijkstra' } })
    fireEvent.click(screen.getByRole('button', { name: /Submit question/i }))

    await waitFor(() => {
      expect(askSpy).toHaveBeenCalledWith({
        question: 'Explain Dijkstra',
        top_k: 5,
        document_id: null,
        answer_mode: 'general_tutor',
      })
    })
  })

  it('renders separated sections for Document Evidence and Additional AI Explanation', async () => {
    const structuredAnswer: AskResponse = {
      question: 'What is a binary tree?',
      answer:
        '### Document Evidence\nA binary tree is a hierarchical data structure [S1].\n\n### Additional AI Explanation\nThink of a family tree where each parent has at most two children.',
      citations: [
        {
          source_id: 'S1',
          document_id: 'doc-ai-101',
          document_name: 'AI_Course_Notes.pdf',
          page_number: 2,
          chunk_id: 'c1',
          excerpt: 'Binary trees have at most two children per node.',
        },
      ],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      answer_mode: 'document_plus_explanation',
    }
    vi.spyOn(qaService, 'askQuestion').mockResolvedValue(structuredAnswer)

    render(<QuestionWorkspace />)

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'What is a binary tree?' } })
    fireEvent.click(screen.getByRole('button', { name: /Submit question/i }))

    await waitFor(() => {
      expect(screen.getByText('Document Evidence')).toBeInTheDocument()
      expect(screen.getByText('Additional AI Explanation')).toBeInTheDocument()
      expect(screen.getByText(/A binary tree is a hierarchical data structure/i)).toBeInTheDocument()
      expect(screen.getByText(/Think of a family tree where each parent has at most two children/i)).toBeInTheDocument()
    })
  })
})
