import React from 'react'
import { FileText, Layers, Percent } from 'lucide-react'
import { Badge } from '../common/Badge'
import type { SearchResponse } from '../../types/retrieval'

export interface SearchResultsListProps {
  response: SearchResponse
}

export const SearchResultsList: React.FC<SearchResultsListProps> = ({ response }) => {
  const { results, results_count, query } = response

  if (results_count === 0 || results.length === 0) {
    return (
      <div className="p-6 text-center rounded-xl border border-dashed border-slate-200 bg-slate-50/50">
        <p className="text-xs sm:text-sm font-medium text-slate-700">
          No matching passages found
        </p>
        <p className="text-xs text-slate-500 max-w-sm mx-auto mt-1 leading-relaxed">
          No passages met the semantic similarity threshold for "{query}". Make sure your documents have been processed and indexed into ChromaDB.
        </p>
      </div>
    )
  }

  return (
    <div className="space-y-3 min-w-0">
      <div className="flex items-center justify-between gap-2 text-xs text-slate-500">
        <span className="font-semibold text-slate-700">
          Retrieved Passages ({results_count})
        </span>
        <span className="truncate max-w-[200px]" title={query}>
          for <span className="text-slate-800 italic">"{query}"</span>
        </span>
      </div>

      <div className="flex flex-col gap-2.5">
        {results.map((item, idx) => {
          const matchPercent = (item.similarity * 100).toFixed(1)

          return (
            <div
              key={`${item.chunk_id}-${idx}`}
              className="p-3.5 sm:p-4 rounded-xl border border-slate-200/90 bg-white hover:border-slate-300 transition-colors shadow-2xs space-y-2"
            >
              {/* Header: Rank, Document name, Page, Similarity */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0 flex-1">
                  <span className="w-5 h-5 rounded-md bg-slate-100 text-slate-600 font-mono text-[11px] font-bold flex items-center justify-center shrink-0">
                    #{idx + 1}
                  </span>
                  <div
                    title={item.document_name}
                    className="flex items-center gap-1.5 min-w-0 font-medium text-slate-900 text-xs truncate"
                  >
                    <FileText className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                    <span className="truncate">{item.document_name}</span>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                  <Badge variant="neutral" size="sm">
                    Page {item.page_number}
                  </Badge>

                  <Badge
                    variant={item.similarity >= 0.7 ? 'success' : 'default'}
                    size="sm"
                    icon={<Percent className="w-2.5 h-2.5" />}
                  >
                    {matchPercent}%
                  </Badge>

                  <span
                    className="text-[10px] text-slate-400 font-mono"
                    title={`ChromaDB cosine distance: ${item.distance.toFixed(4)}`}
                  >
                    dist: {item.distance.toFixed(3)}
                  </span>
                </div>
              </div>

              {/* Chunk passage text */}
              <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200/60 text-xs text-slate-700 leading-relaxed font-sans break-words whitespace-pre-wrap">
                {item.text}
              </div>

              {/* Chunk Provenance Footer */}
              <div className="flex items-center gap-2 text-[10px] text-slate-400">
                <span className="inline-flex items-center gap-1">
                  <Layers className="w-2.5 h-2.5" /> Chunk #{item.chunk_index}
                </span>
                <span>•</span>
                <span className="font-mono truncate" title={item.chunk_id}>
                  ID: {item.chunk_id.slice(0, 12)}...
                </span>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
