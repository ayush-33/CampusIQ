import React from 'react'
import { MessageSquare, Sparkles, Send, ShieldCheck, Bookmark, ArrowUpRight } from 'lucide-react'
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from '../common/Card'
import { Button } from '../common/Button'
import { Badge } from '../common/Badge'

export const QuestionWorkspacePlaceholder: React.FC = () => {
  return (
    <Card className="flex flex-col h-full border-0 rounded-none shadow-none bg-white">
      <CardHeader className="py-2.5 px-3.5 sm:py-3 sm:px-5 border-b border-[#f1edfa] flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="p-2 rounded-lg bg-[#f3effe] text-purple-600 shrink-0">
            <MessageSquare className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <CardTitle>Ask VidyaAI</CardTitle>
            <CardDescription>Grounded academic answers with citations</CardDescription>
          </div>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <Badge variant="purple" size="sm" icon={<Sparkles className="w-3 h-3" />}>
            Gemini 3.8 Flash
          </Badge>
        </div>
      </CardHeader>

      <CardContent className="flex-1 flex flex-col justify-between py-6 px-4 sm:px-6">
        {/* Empty State Presentation */}
        <div className="flex-1 flex flex-col items-center justify-center text-center py-6">
          <div className="w-14 h-14 rounded-2xl bg-[#f3effe] flex items-center justify-center text-purple-600 mb-4 border border-purple-200/60">
            <Sparkles className="w-6 h-6" />
          </div>

          <h4 className="text-base font-semibold text-slate-800 tracking-tight">
            Academic Q&A Workspace
          </h4>
          <p className="text-xs sm:text-sm text-slate-500 max-w-md mt-1.5 leading-relaxed">
            Ask complex conceptual questions, compare lecture notes, or synthesize textbook passages. Answers are strictly grounded in your indexed documents with verified citations.
          </p>

          {/* Academic Features Pill Grid */}
          <div className="w-full max-w-lg mt-6 grid grid-cols-1 sm:grid-cols-2 gap-2 text-left">
            <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/70 flex items-start gap-2.5">
              <ShieldCheck className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
              <div>
                <p className="text-xs font-medium text-slate-800">Strictly Grounded Answers</p>
                <p className="text-[11px] text-slate-500 mt-0.5 leading-normal">
                  Guarded against hallucinations with insufficient-evidence fallbacks.
                </p>
              </div>
            </div>

            <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/70 flex items-start gap-2.5">
              <Bookmark className="w-4 h-4 text-purple-600 shrink-0 mt-0.5" />
              <div>
                <p className="text-xs font-medium text-slate-800">Verified Citations</p>
                <p className="text-[11px] text-slate-500 mt-0.5 leading-normal">
                  Exact page numbers, document names, and verifiable text excerpts.
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Input Bar Placeholder */}
        <div className="mt-4 pt-4 border-t border-[#f1edfa]">
          <label htmlFor="question-input" className="sr-only">
            Ask an academic question
          </label>
          <div className="relative flex items-center rounded-xl border border-purple-200/80 bg-[#faf8ff] focus-within:bg-white focus-within:border-purple-500 focus-within:ring-2 focus-within:ring-purple-500/20 transition-all p-1.5 shadow-2xs">
            <input
              id="question-input"
              type="text"
              disabled
              placeholder="Ask an academic question... (Connecting to POST /api/ask in Checkpoint 4)"
              className="w-full bg-transparent px-3 py-2 text-xs sm:text-sm text-slate-700 placeholder:text-slate-400 focus:outline-none disabled:cursor-not-allowed"
            />
            <Button
              variant="primary"
              size="sm"
              disabled
              className="shrink-0"
              aria-label="Submit question"
            >
              <Send className="w-3.5 h-3.5" />
            </Button>
          </div>
          <p className="text-[11px] text-slate-400 mt-2 text-center sm:text-left">
            Interactive query and citation inspection will be wired up in Checkpoint 4.
          </p>
        </div>
      </CardContent>

      <CardFooter className="text-xs text-slate-500">
        <span className="truncate">RAG generation service ready</span>
        <span className="flex items-center gap-1 text-slate-400">
          Checkpoint 4 <ArrowUpRight className="w-3 h-3" />
        </span>
      </CardFooter>
    </Card>
  )
}
