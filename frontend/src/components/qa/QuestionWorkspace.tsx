import React, { useState, useEffect } from 'react'
import {
  MessageSquare,
  Sparkles,
  Search,
  Send,
  ShieldCheck,
  Bookmark,
  AlertCircle,
  AlertTriangle,
  RotateCw,
  Sliders,
  Filter,
} from 'lucide-react'
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from '../common/Card'
import { Button } from '../common/Button'
import { Badge } from '../common/Badge'
import { Spinner } from '../common/Spinner'
import { CitationsList } from './CitationsList'
import { SearchResultsList } from './SearchResultsList'
import {
  askQuestion,
  searchDocuments,
  listDocuments,
  ApiError,
} from '../../services'
import type { AskResponse } from '../../types/answer'
import type { SearchResponse } from '../../types/retrieval'
import type { DocumentMetadata } from '../../types/document'
import { cn } from '../../lib/utils'

export type QAMode = 'ask' | 'search'

export const QuestionWorkspace: React.FC = () => {
  const [mode, setMode] = useState<QAMode>('ask')

  // Available documents for scope filtering
  const [documents, setDocuments] = useState<DocumentMetadata[]>([])
  const [selectedDocId, setSelectedDocId] = useState<string>('')

  // Ask CampusIQ State
  const [askQuery, setAskQuery] = useState('')
  const [askTopK, setAskTopK] = useState(5)
  const [isAsking, setIsAsking] = useState(false)
  const [askResponse, setAskResponse] = useState<AskResponse | null>(null)
  const [askError, setAskError] = useState<string | null>(null)

  // Semantic Search State
  const [searchQuery, setSearchQuery] = useState('')
  const [searchTopK, setSearchTopK] = useState(5)
  const [isSearching, setIsSearching] = useState(false)
  const [searchResponse, setSearchResponse] = useState<SearchResponse | null>(null)
  const [searchError, setSearchError] = useState<string | null>(null)

  // Client validation error for input
  const [inputValidationError, setInputValidationError] = useState<string | null>(null)

  // Load available documents for the filter dropdown
  useEffect(() => {
    let ignore = false
    listDocuments()
      .then((res) => {
        if (!ignore && res.documents) {
          setDocuments(res.documents)
        }
      })
      .catch(() => {
        // Non-blocking: filter will simply show "All Documents"
      })
    return () => {
      ignore = true
    }
  }, [])

  // Handle Ask Submission
  const handleAsk = async (e?: React.FormEvent) => {
    if (e) e.preventDefault()
    setInputValidationError(null)

    const trimmed = askQuery.trim()
    if (!trimmed) {
      setInputValidationError('Please enter a question.')
      return
    }

    if (trimmed.length > 1000) {
      setInputValidationError('Question cannot exceed 1000 characters.')
      return
    }

    const submittedQuestion = trimmed
    setIsAsking(true)
    setAskError(null)

    try {
      const response = await askQuestion({
        question: submittedQuestion,
        top_k: askTopK,
        document_id: selectedDocId || null,
      })
      setAskResponse(response)
      // Reset question input only after successful answer generation
      setAskQuery((current) => (current.trim() === submittedQuestion ? '' : current))
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Unable to generate answer. Please verify backend and Gemini API connection.'
      setAskError(message)
    } finally {
      setIsAsking(false)
    }
  }

  // Handle Search Submission
  const handleSearch = async (e?: React.FormEvent) => {
    if (e) e.preventDefault()
    setInputValidationError(null)

    const trimmed = searchQuery.trim()
    if (!trimmed) {
      setInputValidationError('Please enter a search query.')
      return
    }

    if (trimmed.length > 1000) {
      setInputValidationError('Query cannot exceed 1000 characters.')
      return
    }

    const submittedQuery = trimmed
    setIsSearching(true)
    setSearchError(null)

    try {
      const response = await searchDocuments({
        query: submittedQuery,
        top_k: searchTopK,
        document_id: selectedDocId || null,
      })
      setSearchResponse(response)
      // Reset search query only after successful retrieval
      setSearchQuery((current) => (current.trim() === submittedQuery ? '' : current))
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Unable to execute semantic search. Please verify backend vector store connection.'
      setSearchError(message)
    } finally {
      setIsSearching(false)
    }
  }

  const isCurrentBusy = mode === 'ask' ? isAsking : isSearching

  return (
    <Card className="flex flex-col h-full min-w-0 overflow-x-hidden">
      {/* Workspace Header */}
      <CardHeader className="flex-wrap gap-y-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="p-2 rounded-lg bg-indigo-50 text-indigo-600 shrink-0">
            {mode === 'ask' ? (
              <MessageSquare className="w-4 h-4" />
            ) : (
              <Search className="w-4 h-4" />
            )}
          </div>
          <div className="min-w-0">
            <CardTitle>
              {mode === 'ask' ? 'Ask CampusIQ' : 'Semantic Passage Search'}
            </CardTitle>
            <CardDescription className="truncate">
              {mode === 'ask'
                ? 'Grounded academic answers synthesized with Gemini and citations'
                : 'Direct ChromaDB vector retrieval across indexed course chunks'}
            </CardDescription>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <Badge
            variant="indigo"
            size="sm"
            icon={mode === 'ask' ? <Sparkles className="w-3 h-3" /> : <Search className="w-3 h-3" />}
          >
            {mode === 'ask' ? 'Gemini Grounded Q&A' : 'ChromaDB Vector Store'}
          </Badge>
        </div>
      </CardHeader>

      <CardContent className="flex-1 flex flex-col justify-between p-3.5 sm:p-5 gap-4 min-w-0">
        {/* Controls Bar: Mode Switcher, Document Scope Filter, Top-K Slider */}
        <div className="flex flex-col gap-3 p-3 rounded-xl bg-slate-50 border border-slate-200/80 text-xs">
          {/* Top Row: Mode Toggle + Document Selector */}
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-2.5">
            {/* Segmented Mode Switcher */}
            <div className="flex p-0.5 bg-slate-200/80 rounded-lg shrink-0">
              <button
                type="button"
                onClick={() => {
                  setMode('ask')
                  setInputValidationError(null)
                }}
                className={cn(
                  'px-3 py-1.5 text-xs font-semibold rounded-md transition-all cursor-pointer flex items-center justify-center gap-1.5',
                  mode === 'ask'
                    ? 'bg-white text-indigo-700 shadow-2xs'
                    : 'text-slate-600 hover:text-slate-900'
                )}
                aria-pressed={mode === 'ask'}
              >
                <Sparkles className="w-3 h-3 text-indigo-600" />
                <span>Ask AI</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  setMode('search')
                  setInputValidationError(null)
                }}
                className={cn(
                  'px-3 py-1.5 text-xs font-semibold rounded-md transition-all cursor-pointer flex items-center justify-center gap-1.5',
                  mode === 'search'
                    ? 'bg-white text-indigo-700 shadow-2xs'
                    : 'text-slate-600 hover:text-slate-900'
                )}
                aria-pressed={mode === 'search'}
              >
                <Search className="w-3 h-3 text-indigo-600" />
                <span>Search Passages</span>
              </button>
            </div>

            {/* Document Filter Dropdown */}
            <div className="flex items-center gap-1.5 min-w-0 flex-1 sm:max-w-xs">
              <Filter className="w-3.5 h-3.5 text-slate-400 shrink-0" />
              <label htmlFor="document-scope-select" className="sr-only">
                Filter by Document
              </label>
              <select
                id="document-scope-select"
                value={selectedDocId}
                onChange={(e) => setSelectedDocId(e.target.value)}
                onFocus={() => {
                  listDocuments()
                    .then((res) => {
                      if (res.documents) setDocuments(res.documents)
                    })
                    .catch(() => {})
                }}
                disabled={isCurrentBusy}
                className="w-full bg-white border border-slate-300 rounded-lg px-2.5 py-1 text-xs text-slate-700 truncate focus:outline-none focus:ring-1 focus:ring-indigo-500 cursor-pointer disabled:opacity-50"
              >
                <option value="">All Documents ({documents.length})</option>
                {documents.map((doc) => (
                  <option key={doc.id} value={doc.id}>
                    {doc.filename}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Bottom Row: Top-K Configuration */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-200/60">
            <div className="flex items-center gap-2">
              <Sliders className="w-3.5 h-3.5 text-slate-400 shrink-0" />
              <span className="text-slate-600 font-medium">
                {mode === 'ask' ? 'Context Chunks (top_k):' : 'Max Passages (top_k):'}
              </span>
            </div>

            <div className="flex items-center gap-2">
              <input
                type="range"
                min="1"
                max={mode === 'ask' ? '10' : '50'}
                value={mode === 'ask' ? askTopK : searchTopK}
                onChange={(e) => {
                  const val = Number(e.target.value)
                  if (mode === 'ask') setAskTopK(val)
                  else setSearchTopK(val)
                }}
                disabled={isCurrentBusy}
                aria-label="Top-K range slider"
                className="w-24 sm:w-32 accent-indigo-600 cursor-pointer disabled:opacity-50"
              />
              <span className="font-mono font-bold text-slate-800 w-5 text-right">
                {mode === 'ask' ? askTopK : searchTopK}
              </span>
            </div>
          </div>
        </div>

        {/* Content Presentation Area */}
        <div className="flex-1 min-w-0 overflow-y-auto">
          {/* ASK MODE ACTIVE */}
          {mode === 'ask' && (
            <div className="space-y-4 min-w-0">
              {/* Ask Loading State */}
              {isAsking && (
                <div className="py-10 flex flex-col items-center justify-center text-center space-y-3">
                  <Spinner size="lg" className="text-indigo-600" />
                  <div>
                    <p className="text-sm font-semibold text-slate-800">
                      Synthesizing Grounded Answer
                    </p>
                    <p className="text-xs text-slate-500 mt-1 max-w-sm">
                      Retrieving top passages from vector store and validating source citations with Gemini...
                    </p>
                  </div>
                </div>
              )}

              {/* Ask Error State */}
              {!isAsking && askError && (
                <div
                  role="alert"
                  className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex flex-col items-center text-center gap-2 animate-in fade-in"
                >
                  <AlertCircle className="w-5 h-5 text-rose-600" />
                  <p className="font-semibold text-sm">Failed to Generate Answer</p>
                  <p className="text-rose-700 leading-relaxed max-w-md">{askError}</p>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => handleAsk()}
                    leftIcon={<RotateCw className="w-3.5 h-3.5" />}
                    className="mt-1 bg-white hover:bg-slate-50"
                  >
                    Try Again
                  </Button>
                </div>
              )}

              {/* Ask Initial Empty Presentation */}
              {!isAsking && !askError && !askResponse && (
                <div className="flex flex-col items-center justify-center text-center py-6">
                  <div className="w-12 h-12 rounded-2xl bg-indigo-50 flex items-center justify-center text-indigo-600 mb-3 border border-indigo-100">
                    <Sparkles className="w-6 h-6" />
                  </div>

                  <h4 className="text-sm font-semibold text-slate-800 tracking-tight">
                    Academic Question & Answer
                  </h4>
                  <p className="text-xs text-slate-500 max-w-md mt-1 leading-relaxed">
                    Ask questions across your uploaded syllabi, lecture notes, or textbooks. Answers are strictly grounded in indexed passages with verified academic citations.
                  </p>

                  <div className="w-full max-w-lg mt-5 grid grid-cols-1 sm:grid-cols-2 gap-2 text-left">
                    <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/70 flex items-start gap-2.5">
                      <ShieldCheck className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
                      <div>
                        <p className="text-xs font-medium text-slate-800">Strictly Grounded</p>
                        <p className="text-[11px] text-slate-500 mt-0.5 leading-normal">
                          Guarded against hallucinations with insufficient-evidence fallbacks.
                        </p>
                      </div>
                    </div>

                    <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/70 flex items-start gap-2.5">
                      <Bookmark className="w-4 h-4 text-indigo-600 shrink-0 mt-0.5" />
                      <div>
                        <p className="text-xs font-medium text-slate-800">Verified Citations</p>
                        <p className="text-[11px] text-slate-500 mt-0.5 leading-normal">
                          Exact page numbers, document names, and verifiable text excerpts.
                        </p>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Ask Response Display */}
              {!isAsking && !askError && askResponse && (
                <div className="p-4 sm:p-5 rounded-2xl border border-slate-200 bg-white shadow-2xs space-y-3.5 min-w-0 animate-in fade-in">
                  {/* Insufficient Evidence Warning Banner */}
                  {askResponse.insufficient_evidence && (
                    <div
                      role="alert"
                      className="p-3 rounded-xl bg-amber-50 border border-amber-200 text-amber-800 text-xs flex items-start gap-2.5 leading-relaxed"
                    >
                      <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                      <div>
                        <span className="font-semibold block mb-0.5">
                          Insufficient Evidence in Indexed Materials
                        </span>
                        <span>
                          The retrieved document passages did not contain sufficient verified evidence to answer this question authoritatively. Try indexing more materials or broadening your question.
                        </span>
                      </div>
                    </div>
                  )}

                  {/* Header: Original Question & Analyzed Count */}
                  <div className="flex flex-col gap-1 pb-2.5 border-b border-slate-100">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-800">
                        Answer
                      </span>
                      <Badge variant="neutral" size="sm">
                        {askResponse.retrieved_chunks_count} chunks analyzed
                      </Badge>
                    </div>
                    {askResponse.question && (
                      <p className="text-xs text-slate-600 font-medium italic">
                        &ldquo;{askResponse.question}&rdquo;
                      </p>
                    )}
                  </div>

                  {/* Answer Text Body */}
                  <div className="text-xs sm:text-sm text-slate-800 leading-relaxed font-sans whitespace-pre-wrap break-words">
                    {askResponse.answer}
                  </div>

                  {/* Citations List */}
                  <CitationsList citations={askResponse.citations} />
                </div>
              )}
            </div>
          )}

          {/* SEARCH MODE ACTIVE */}
          {mode === 'search' && (
            <div className="space-y-4 min-w-0">
              {/* Search Loading State */}
              {isSearching && (
                <div className="py-10 flex flex-col items-center justify-center text-center space-y-3">
                  <Spinner size="lg" className="text-indigo-600" />
                  <div>
                    <p className="text-sm font-semibold text-slate-800">
                      Searching Academic Vector Store
                    </p>
                    <p className="text-xs text-slate-500 mt-1 max-w-sm">
                      Generating query embedding and querying ChromaDB for top-{searchTopK} similar passages...
                    </p>
                  </div>
                </div>
              )}

              {/* Search Error State */}
              {!isSearching && searchError && (
                <div
                  role="alert"
                  className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex flex-col items-center text-center gap-2 animate-in fade-in"
                >
                  <AlertCircle className="w-5 h-5 text-rose-600" />
                  <p className="font-semibold text-sm">Semantic Search Failed</p>
                  <p className="text-rose-700 leading-relaxed max-w-md">{searchError}</p>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => handleSearch()}
                    leftIcon={<RotateCw className="w-3.5 h-3.5" />}
                    className="mt-1 bg-white hover:bg-slate-50"
                  >
                    Retry Search
                  </Button>
                </div>
              )}

              {/* Search Initial Empty State */}
              {!isSearching && !searchError && !searchResponse && (
                <div className="flex flex-col items-center justify-center text-center py-8">
                  <div className="w-12 h-12 rounded-2xl bg-indigo-50 flex items-center justify-center text-indigo-600 mb-3 border border-indigo-100">
                    <Search className="w-6 h-6" />
                  </div>
                  <h4 className="text-sm font-semibold text-slate-800 tracking-tight">
                    Direct Vector Passage Retrieval
                  </h4>
                  <p className="text-xs text-slate-500 max-w-sm mt-1 leading-relaxed">
                    Retrieve ranked text passages directly from ChromaDB with cosine similarity scores and page numbers without sending queries to an LLM.
                  </p>
                </div>
              )}

              {/* Search Results Display */}
              {!isSearching && !searchError && searchResponse && (
                <SearchResultsList response={searchResponse} />
              )}
            </div>
          )}
        </div>

        {/* Input Bar Form */}
        <div className="pt-3 border-t border-slate-100">
          {inputValidationError && (
            <p className="text-xs text-rose-600 font-medium mb-1.5 animate-in fade-in">
              {inputValidationError}
            </p>
          )}

          <form
            onSubmit={mode === 'ask' ? handleAsk : handleSearch}
            className="relative flex items-center rounded-xl border border-slate-300 bg-white focus-within:border-indigo-500 focus-within:ring-2 focus-within:ring-indigo-500/20 transition-all p-1.5 shadow-2xs"
          >
            <input
              id="question-workspace-input"
              type="text"
              value={mode === 'ask' ? askQuery : searchQuery}
              onChange={(e) => {
                setInputValidationError(null)
                if (mode === 'ask') setAskQuery(e.target.value)
                else setSearchQuery(e.target.value)
              }}
              disabled={isCurrentBusy}
              placeholder={
                mode === 'ask'
                  ? 'Ask an academic question... (e.g. "What are the core concepts in Chapter 1?")'
                  : 'Enter keywords or passage query... (e.g. "gradient descent optimization")'
              }
              aria-label={mode === 'ask' ? 'Ask academic question' : 'Search academic passages'}
              maxLength={1000}
              className="w-full bg-transparent px-2.5 py-1.5 text-xs sm:text-sm text-slate-800 placeholder:text-slate-400 focus:outline-none disabled:cursor-not-allowed"
            />

            <Button
              type="submit"
              variant="primary"
              size="sm"
              disabled={isCurrentBusy}
              isLoading={isCurrentBusy}
              aria-label={mode === 'ask' ? 'Submit question' : 'Submit search'}
              className="shrink-0"
            >
              {mode === 'ask' ? (
                <Send className="w-3.5 h-3.5" />
              ) : (
                <Search className="w-3.5 h-3.5" />
              )}
            </Button>
          </form>

          <div className="flex items-center justify-between text-[11px] text-slate-400 mt-1.5 px-1">
            <span>
              {mode === 'ask'
                ? 'Answers strictly grounded in indexed materials'
                : 'Direct semantic vector search (cosine similarity)'}
            </span>
            <span className="font-mono">
              {(mode === 'ask' ? askQuery : searchQuery).length}/1000
            </span>
          </div>
        </div>
      </CardContent>

      <CardFooter className="text-xs text-slate-500 flex flex-wrap items-center justify-between gap-2">
        <span className="truncate">
          Scope:{' '}
          <span className="font-medium text-slate-700">
            {selectedDocId
              ? documents.find((d) => d.id === selectedDocId)?.filename || 'Selected Document'
              : `All Documents (${documents.length})`}
          </span>
        </span>
        <div className="flex items-center gap-2 text-slate-400 text-[11px]">
          <span>Grounded RAG</span>
          <span>•</span>
          <span>PyMuPDF</span>
          <span>•</span>
          <span>ChromaDB</span>
        </div>
      </CardFooter>
    </Card>
  )
}
