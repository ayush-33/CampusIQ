import React, { useState } from 'react'
import { Bookmark, FileText, CheckCircle2, ChevronDown } from 'lucide-react'
import { Badge } from '../common/Badge'
import { cn } from '../../lib/utils'
import type { CitationItem } from '../../types/answer'

export interface CitationsListProps {
  citations: CitationItem[]
}

export const CitationsList: React.FC<CitationsListProps> = ({ citations }) => {
  const [expandedIndex, setExpandedIndex] = useState<Record<number, boolean>>({})

  if (!citations || citations.length === 0) {
    return null
  }

  const toggleExpand = (idx: number) => {
    setExpandedIndex((prev) => {
      const current = prev[idx] ?? true
      return {
        ...prev,
        [idx]: !current,
      }
    })
  }

  return (
    <div className="mt-3.5 pt-3 border-t border-[#f1edfa] min-w-0">
      <div className="flex items-center gap-1.5 mb-2">
        <Bookmark className="w-3.5 h-3.5 text-purple-600" />
        <h5 className="text-xs font-semibold text-slate-800 tracking-tight">
          Validated Source Citations ({citations.length})
        </h5>
      </div>

      <div className="flex flex-col gap-1.5">
        {citations.map((citation, idx) => {
          const isExpanded = expandedIndex[idx] ?? true
          const hasExcerpt = Boolean(citation.excerpt && citation.excerpt.trim())

          return (
            <div
              key={`${citation.chunk_id}-${citation.source_id || idx}`}
              className="rounded-xl border border-[#f1edfa] bg-[#faf8ff] text-xs transition-colors hover:border-[#ede8fc] overflow-hidden"
            >
              {/* Header / Trigger row */}
              <button
                type="button"
                onClick={() => toggleExpand(idx)}
                aria-expanded={isExpanded}
                aria-label={
                  isExpanded
                    ? `Collapse excerpt for ${citation.document_name}`
                    : `Expand excerpt for ${citation.document_name}`
                }
                className="w-full flex items-center justify-between p-2 sm:px-3 text-left cursor-pointer hover:bg-[#f3effe]/50 transition-colors gap-2"
              >
                <div className="flex items-center gap-2 min-w-0 flex-1">
                  <Badge
                    variant="purple"
                    size="sm"
                    className="font-mono font-semibold shrink-0"
                  >
                    [{citation.source_id}]
                  </Badge>
                  <span
                    title={citation.document_name}
                    className="font-medium text-slate-800 truncate flex items-center gap-1.5 min-w-0 text-xs"
                  >
                    <FileText className="w-3.5 h-3.5 text-purple-500/70 shrink-0" />
                    <span className="truncate">{citation.document_name}</span>
                  </span>
                </div>

                <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
                  <Badge variant="neutral" size="sm">
                    Page {citation.page_number}
                  </Badge>
                  <span
                    title="Source verified against trusted backend vector store"
                    className="inline-flex items-center text-emerald-600"
                  >
                    <CheckCircle2 className="w-3.5 h-3.5" />
                  </span>
                  {hasExcerpt && (
                    <ChevronDown
                      className={cn(
                        'w-3.5 h-3.5 text-slate-400 transition-transform duration-200',
                        !isExpanded && 'transform -rotate-90'
                      )}
                      aria-hidden="true"
                    />
                  )}
                </div>
              </button>

              {/* Expandable Excerpt */}
              {isExpanded && hasExcerpt && (
                <div className="px-3 pb-2.5 pt-0.5 border-t border-[#f1edfa] bg-white">
                  <blockquote className="border-l-2 border-purple-400 pl-2.5 py-1 text-slate-600 italic text-[11px] sm:text-xs leading-relaxed break-words mt-1.5">
                    "{citation.excerpt}"
                  </blockquote>
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

