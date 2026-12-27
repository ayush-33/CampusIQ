import React from 'react'

type TableAlign = 'left' | 'center' | 'right'

/**
 * Renders inline Markdown tokens (bold, italic, inline code, math, links, and source citations)
 * safely as React elements without dangerouslySetInnerHTML.
 */
function renderInlineTokens(text: string, keyPrefix: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = []
  // Order matters: code spans, inline math ($...$ or \(...\)), links, bold, italic, citation chips [S1]
  const tokenRegex =
    /(`[^`\n]+`|\$(?!\s)[^$\n]+?(?<!\s)\$|\\\([^\n]+?\\\)|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\)|\*\*[^*\n]+?\*\*|__[^_\n]+?__|(?<!\*)\*(?!\s)[^*\n]+?(?<!\s)\*(?!\*)|\[S\d+(?:\s*,\s*S\d+)*\])/g

  let lastIndex = 0
  let match: RegExpExecArray | null
  let tokenIdx = 0

  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index))
    }

    const token = match[0]
    const k = `${keyPrefix}-${tokenIdx++}`

    if (token.startsWith('`') && token.endsWith('`')) {
      nodes.push(
        <code
          key={k}
          className="px-1.5 py-0.5 mx-0.5 rounded-md bg-[#f5f2fc] text-purple-900 border border-[#ebe4fa] font-mono text-[0.86em] break-words"
        >
          {token.slice(1, -1)}
        </code>
      )
    } else if (
      (token.startsWith('$') && token.endsWith('$')) ||
      (token.startsWith('\\(') && token.endsWith('\\)'))
    ) {
      const expr = token.startsWith('$') ? token.slice(1, -1) : token.slice(2, -2)
      nodes.push(
        <span
          key={k}
          className="inline-block px-1 py-0.2 rounded bg-[#faf8ff] text-slate-900 font-serif italic text-[0.96em] border border-[#efeafd]"
        >
          {expr}
        </span>
      )
    } else if (token.startsWith('[') && token.includes('](') && token.endsWith(')')) {
      const sep = token.indexOf('](')
      const label = token.slice(1, sep)
      const url = token.slice(sep + 2, -1)
      nodes.push(
        <a
          key={k}
          href={url}
          target="_blank"
          rel="noopener noreferrer"
          className="text-purple-700 underline decoration-purple-300 underline-offset-2 hover:text-purple-900 font-medium"
        >
          {label}
        </a>
      )
    } else if (
      (token.startsWith('**') && token.endsWith('**')) ||
      (token.startsWith('__') && token.endsWith('__'))
    ) {
      nodes.push(
        <strong key={k} className="font-semibold text-slate-900">
          {renderInlineTokens(token.slice(2, -2), `${k}-b`)}
        </strong>
      )
    } else if (token.startsWith('*') && token.endsWith('*')) {
      nodes.push(
        <em key={k} className="italic text-slate-800">
          {renderInlineTokens(token.slice(1, -1), `${k}-i`)}
        </em>
      )
    } else if (/^\[S\d+(?:\s*,\s*S\d+)*\]$/.test(token)) {
      const inner = token.slice(1, -1)
      nodes.push(
        <sup
          key={k}
          title={`Source ${token}`}
          className="inline-flex items-center px-1 py-0.5 mx-0.5 rounded bg-[#f3effe] text-purple-800 border border-[#e5d8fc] font-mono text-[10px] font-semibold leading-none align-super"
        >
          {inner}
        </sup>
      )
    } else {
      nodes.push(token)
    }

    lastIndex = match.index + token.length
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex))
  }

  return nodes
}

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '')
  return trimmed.split('|').map((cell) => cell.trim())
}

function isTableSeparatorRow(line: string): boolean {
  const trimmed = line.trim()
  if (!trimmed.includes('|') || !trimmed.includes('-')) return false
  const cells = splitTableRow(trimmed)
  return cells.length > 0 && cells.every((c) => /^:?-{2,}:?$/.test(c))
}

function parseTableAlignments(line: string): TableAlign[] {
  return splitTableRow(line).map((cell) => {
    if (cell.startsWith(':') && cell.endsWith(':')) return 'center'
    if (cell.endsWith(':')) return 'right'
    return 'left'
  })
}

function isHeadingLine(line: string): boolean {
  return /^#{1,4}\s+/.test(line.trim())
}

function isBulletLine(line: string): boolean {
  return /^\s*[-*+]\s+/.test(line)
}

function isOrderedLine(line: string): boolean {
  return /^\s*\d+\.\s+/.test(line)
}

function isBlockquoteLine(line: string): boolean {
  return /^\s*>\s?/.test(line)
}

function isHrLine(line: string): boolean {
  return /^\s*(?:---+|___+|\*\*\*+)\s*$/.test(line)
}

/**
 * Renders structured academic Markdown (headings, paragraphs, lists, tables,
 * code blocks, blockquotes, math expressions, and citation chips).
 */
export const MarkdownContent: React.FC<{ content: string; className?: string }> = ({
  content,
  className,
}) => {
  if (!content) return null

  const lines = content.replace(/\r\n/g, '\n').split('\n')
  const blocks: React.ReactNode[] = []
  let i = 0
  let blockKey = 0

  while (i < lines.length) {
    const line = lines[i]
    const trimmed = line.trim()

    // Skip blank lines
    if (!trimmed) {
      i += 1
      continue
    }

    // 1. Fenced code block (supports unclosed fences for streaming)
    if (trimmed.startsWith('```')) {
      const lang = trimmed.slice(3).trim()
      const codeLines: string[] = []
      i += 1
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i])
        i += 1
      }
      if (i < lines.length && lines[i].trim().startsWith('```')) {
        i += 1
      }
      blocks.push(
        <div
          key={`code-${blockKey++}`}
          className="my-2.5 rounded-lg border border-slate-200 bg-slate-950 text-slate-100 overflow-hidden"
        >
          {lang && (
            <div className="px-3 py-1 bg-slate-900 border-b border-slate-800 text-[11px] font-mono text-slate-400">
              {lang}
            </div>
          )}
          <pre className="p-3 text-xs sm:text-[13px] leading-relaxed overflow-x-auto font-mono">
            <code>{codeLines.join('\n')}</code>
          </pre>
        </div>
      )
      continue
    }

    // 2. Display math block ($$...$$ or \[...\])
    if (trimmed.startsWith('$$') || trimmed.startsWith('\\[')) {
      const isDollar = trimmed.startsWith('$$')
      const endDelim = isDollar ? '$$' : '\\]'
      const startLen = 2
      const restOfFirstLine = trimmed.slice(startLen)

      if (restOfFirstLine.endsWith(endDelim) && restOfFirstLine.length > endDelim.length) {
        const expr = restOfFirstLine.slice(0, -endDelim.length).trim()
        blocks.push(
          <div
            key={`math-${blockKey++}`}
            className="my-2.5 px-3.5 py-2.5 rounded-lg bg-[#faf8ff] border border-[#ebe4fa] overflow-x-auto font-serif italic text-sm sm:text-[15px] text-slate-900"
          >
            {expr}
          </div>
        )
        i += 1
        continue
      }

      const mathLines: string[] = []
      if (restOfFirstLine.trim()) mathLines.push(restOfFirstLine.trim())
      i += 1
      while (i < lines.length && !lines[i].trim().endsWith(endDelim)) {
        mathLines.push(lines[i])
        i += 1
      }
      if (i < lines.length) {
        const lastLine = lines[i].trim()
        const withoutEnd = lastLine.slice(0, -endDelim.length).trim()
        if (withoutEnd) mathLines.push(withoutEnd)
        i += 1
      }
      blocks.push(
        <div
          key={`math-${blockKey++}`}
          className="my-2.5 px-3.5 py-2.5 rounded-lg bg-[#faf8ff] border border-[#ebe4fa] overflow-x-auto font-serif italic text-sm sm:text-[15px] text-slate-900 whitespace-pre-wrap"
        >
          {mathLines.join('\n')}
        </div>
      )
      continue
    }

    // 3. Horizontal rule
    if (isHrLine(line)) {
      blocks.push(<hr key={`hr-${blockKey++}`} className="my-3 border-[#ede8f6]" />)
      i += 1
      continue
    }

    // 4. Headings (# to ####)
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/)
    if (headingMatch) {
      const level = headingMatch[1].length
      const headingText = headingMatch[2]
      const k = `h-${blockKey++}`
      const headingClasses: Record<number, string> = {
        1: 'text-base sm:text-lg font-bold text-slate-900 mt-3.5 mb-1.5 tracking-tight',
        2: 'text-[15px] sm:text-base font-bold text-slate-900 mt-3 mb-1.5 tracking-tight',
        3: 'text-sm sm:text-[15px] font-semibold text-slate-900 mt-2.5 mb-1 tracking-tight',
        4: 'text-xs sm:text-sm font-semibold text-purple-900 mt-2 mb-1',
      }
      blocks.push(
        <div key={k} role="heading" aria-level={level} className={headingClasses[level]}>
          {renderInlineTokens(headingText, k)}
        </div>
      )
      i += 1
      continue
    }

    // 5. Markdown Table (header + separator + rows)
    if (trimmed.includes('|') && i + 1 < lines.length && isTableSeparatorRow(lines[i + 1])) {
      const headers = splitTableRow(lines[i])
      const aligns = parseTableAlignments(lines[i + 1])
      i += 2
      const rows: string[][] = []
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
        rows.push(splitTableRow(lines[i]))
        i += 1
      }
      const k = `tbl-${blockKey++}`
      blocks.push(
        <div
          key={k}
          className="my-2.5 w-full overflow-x-auto rounded-lg border border-[#ebe4fa] bg-white"
        >
          <table className="w-full border-collapse text-left text-xs sm:text-[13px]">
            <thead className="bg-[#f8f6fc] border-b border-[#ebe4fa]">
              <tr>
                {headers.map((header, hIdx) => (
                  <th
                    key={`${k}-th-${hIdx}`}
                    style={{ textAlign: aligns[hIdx] || 'left' }}
                    className="px-3 py-2 font-semibold text-slate-900 whitespace-nowrap"
                  >
                    {renderInlineTokens(header, `${k}-h-${hIdx}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[#f1edfa]">
              {rows.map((row, rIdx) => (
                <tr key={`${k}-r-${rIdx}`} className="hover:bg-[#faf8ff]/60">
                  {headers.map((_, cIdx) => (
                    <td
                      key={`${k}-c-${rIdx}-${cIdx}`}
                      style={{ textAlign: aligns[cIdx] || 'left' }}
                      className="px-3 py-2 text-slate-700 align-top"
                    >
                      {renderInlineTokens(row[cIdx] || '', `${k}-d-${rIdx}-${cIdx}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )
      continue
    }

    // 6. Blockquote
    if (isBlockquoteLine(line)) {
      const quoteLines: string[] = []
      while (i < lines.length && isBlockquoteLine(lines[i])) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ''))
        i += 1
      }
      const k = `bq-${blockKey++}`
      blocks.push(
        <blockquote
          key={k}
          className="my-2.5 border-l-2 border-purple-400 bg-[#faf8ff] pl-3.5 pr-3 py-2 rounded-r-lg text-[13px] sm:text-sm text-slate-700 leading-relaxed space-y-1"
        >
          {quoteLines.map((ql, qIdx) => (
            <p key={`${k}-${qIdx}`}>{renderInlineTokens(ql, `${k}-${qIdx}`)}</p>
          ))}
        </blockquote>
      )
      continue
    }

    // 7. Unordered List
    if (isBulletLine(line)) {
      const items: { indent: number; text: string }[] = []
      while (i < lines.length && isBulletLine(lines[i])) {
        const match = lines[i].match(/^(\s*)[-*+]\s+(.*)$/)
        if (match) {
          items.push({ indent: match[1].length, text: match[2] })
        }
        i += 1
      }
      const k = `ul-${blockKey++}`
      blocks.push(
        <ul key={k} className="my-2 pl-5 space-y-1.5 list-disc marker:text-purple-500">
          {items.map((item, idx) => (
            <li
              key={`${k}-${idx}`}
              style={item.indent >= 2 ? { marginLeft: '1rem' } : undefined}
              className="text-[13.5px] sm:text-[14.5px] text-slate-800 leading-[1.65]"
            >
              {renderInlineTokens(item.text, `${k}-${idx}`)}
            </li>
          ))}
        </ul>
      )
      continue
    }

    // 8. Ordered List
    if (isOrderedLine(line)) {
      const items: { indent: number; text: string }[] = []
      while (i < lines.length && isOrderedLine(lines[i])) {
        const match = lines[i].match(/^(\s*)\d+\.\s+(.*)$/)
        if (match) {
          items.push({ indent: match[1].length, text: match[2] })
        }
        i += 1
      }
      const k = `ol-${blockKey++}`
      blocks.push(
        <ol key={k} className="my-2 pl-5 space-y-1.5 list-decimal marker:text-purple-700 marker:font-semibold">
          {items.map((item, idx) => (
            <li
              key={`${k}-${idx}`}
              style={item.indent >= 2 ? { marginLeft: '1rem' } : undefined}
              className="text-[13.5px] sm:text-[14.5px] text-slate-800 leading-[1.65]"
            >
              {renderInlineTokens(item.text, `${k}-${idx}`)}
            </li>
          ))}
        </ol>
      )
      continue
    }

    // 9. Paragraph (collect contiguous plain text lines until blank line or block start)
    const paraLines: string[] = []
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith('```') &&
      !lines[i].trim().startsWith('$$') &&
      !lines[i].trim().startsWith('\\[') &&
      !isHeadingLine(lines[i]) &&
      !isBulletLine(lines[i]) &&
      !isOrderedLine(lines[i]) &&
      !isBlockquoteLine(lines[i]) &&
      !isHrLine(lines[i]) &&
      !(lines[i].includes('|') && i + 1 < lines.length && isTableSeparatorRow(lines[i + 1]))
    ) {
      paraLines.push(lines[i])
      i += 1
    }

    const k = `p-${blockKey++}`
    blocks.push(
      <p
        key={k}
        className="text-[13.5px] sm:text-[14.5px] text-slate-800 leading-[1.68] break-words whitespace-pre-wrap"
      >
        {renderInlineTokens(paraLines.join('\n'), k)}
      </p>
    )
  }

  return <div className={className ? `space-y-2 ${className}` : 'space-y-2'}>{blocks}</div>
}
