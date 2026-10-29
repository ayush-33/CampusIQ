import React from 'react'
import { Bookmark, FileText, CheckCircle2 } from 'lucide-react'
import { Badge } from '../common/Badge'
import type { CitationItem } from '../../types/answer'

export interface CitationsListProps {
  citations: CitationItem[]
}

export const CitationsList: React.FC<CitationsListProps> = ({ citations }) => {
  if (!citations || citations.length === 0) {
    return null
  }

  return (
    <div className="mt-4 pt-3.5 border-t border-slate-100 min-w-0">
      <div className="flex items-center gap-2 mb-2.5">
        <Bookmark className="w-3.5 h-3.5 text-indigo-600" />
        <h5 className="text-xs font-semibold text-slate-800 tracking-tight">
          Validated Source Citations ({citations.length})
        </h5>
      </div>

      <div className="flex flex-col gap-2">
        {citations.map((citation, idx) => (
          <div
            key={`${citation.chunk_id}-${citation.source_id || idx}`}
            className="p-3 rounded-xl bg-slate-50/80 border border-slate-200/80 text-xs text-slate-700 space-y-1.5 transition-colors hover:border-slate-300"
          >
            {/* Header: Source tag, document name, page badge */}
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <div className="flex items-center gap-2 min-w-0 flex-1">
                <Badge
                  variant="indigo"
                  size="sm"
                  className="font-mono font-semibold shrink-0"
                >
                  [{citation.source_id}]
                </Badge>
                <span
                  title={citation.document_name}
                  className="font-medium text-slate-900 truncate flex items-center gap-1 min-w-0 text-xs"
                >
                  <FileText className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                  <span className="truncate">{citation.document_name}</span>
                </span>
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                <Badge variant="neutral" size="sm">
                  Page {citation.page_number}
                </Badge>
                <span
                  title="Source verified against trusted backend vector store"
                  className="inline-flex items-center text-emerald-600"
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                </span>
              </div>
            </div>

            {/* Quoted excerpt */}
            <blockquote className="border-l-2 border-indigo-300 pl-2.5 py-0.5 text-slate-600 italic text-[11px] sm:text-xs leading-relaxed break-words">
              "{citation.excerpt}"
            </blockquote>
          </div>
        ))}
      </div>
    </div>
  )
}
