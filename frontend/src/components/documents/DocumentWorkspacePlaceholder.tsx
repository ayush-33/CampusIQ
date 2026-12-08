import React from 'react'
import { FileText, Upload, Database, Layers, ArrowUpRight } from 'lucide-react'
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from '../common/Card'
import { Button } from '../common/Button'
import { Badge } from '../common/Badge'

export const DocumentWorkspacePlaceholder: React.FC = () => {
  return (
    <Card className="flex flex-col h-full border-0 rounded-none shadow-none bg-white">
      <CardHeader className="py-2.5 px-3.5 sm:py-3 sm:px-5 border-b border-[#f1edfa] flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="p-2 rounded-lg bg-[#f3effe] text-purple-600 shrink-0">
            <FileText className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <CardTitle>Document Library</CardTitle>
            <CardDescription>Manage academic PDFs and vector indexes</CardDescription>
          </div>
        </div>
        <Badge variant="purple" size="sm">
          Phase 8 • Shell
        </Badge>
      </CardHeader>

      <CardContent className="flex-1 flex flex-col justify-center items-center text-center py-8 px-4 sm:px-6">
        <div className="w-14 h-14 rounded-2xl bg-slate-100 flex items-center justify-center text-slate-400 mb-4 border border-slate-200/80">
          <Upload className="w-6 h-6 text-slate-500" />
        </div>

        <h4 className="text-base font-semibold text-slate-800 tracking-tight">
          No Documents in Library
        </h4>
        <p className="text-xs sm:text-sm text-slate-500 max-w-sm mt-1.5 leading-relaxed">
          Upload course syllabi, lecture notes, textbook chapters, or research papers. Document upload, PyMuPDF extraction, and ChromaDB vector indexing will connect in Checkpoint 3.
        </p>

        {/* Informational Pipeline Architecture Card */}
        <div className="w-full max-w-md mt-6 p-3.5 rounded-lg bg-slate-50 border border-slate-200/70 text-left">
          <span className="text-[11px] font-semibold text-slate-700 uppercase tracking-wider block mb-2">
            Backend Pipeline Ready
          </span>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs text-slate-600">
            <div className="flex items-center gap-2 p-2 rounded-md bg-white border border-slate-200/60">
              <Layers className="w-3.5 h-3.5 text-purple-600 shrink-0" />
              <span className="truncate">Page-Aware Chunking</span>
            </div>
            <div className="flex items-center gap-2 p-2 rounded-md bg-white border border-slate-200/60">
              <Database className="w-3.5 h-3.5 text-purple-600 shrink-0" />
              <span className="truncate">ChromaDB Storage</span>
            </div>
          </div>
        </div>

        <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
          <Button
            variant="primary"
            size="md"
            leftIcon={<Upload className="w-4 h-4" />}
            disabled
            title="Upload integration connecting in Checkpoint 3"
          >
            Upload PDF Document
          </Button>
        </div>
      </CardContent>

      <CardFooter className="text-xs text-slate-500">
        <span className="truncate">0 documents loaded</span>
        <span className="flex items-center gap-1 text-slate-400">
          Checkpoint 3 <ArrowUpRight className="w-3 h-3" />
        </span>
      </CardFooter>
    </Card>
  )
}
