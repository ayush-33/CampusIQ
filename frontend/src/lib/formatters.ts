/**
 * Formatting utilities for file sizes, dates, and numbers.
 */

/**
 * Formats a file size in bytes to a human-readable string (B, KB, MB, GB, TB).
 *
 * @param bytes - The size in bytes.
 * @param decimals - Number of decimal places to preserve (default: 2).
 * @returns Formatted size string (e.g., "1 MB", "500 KB").
 */
export function formatBytes(bytes: number, decimals = 2): string {
  if (!bytes || bytes <= 0) return '0 B'

  const k = 1024
  const dm = decimals < 0 ? 0 : decimals
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB', 'PB']

  const i = Math.floor(Math.log(bytes) / Math.log(k))
  const formatted = parseFloat((bytes / Math.pow(k, i)).toFixed(dm))

  return `${formatted} ${sizes[i]}`
}

/**
 * Formats a date string, timestamp, or Date object into a readable date.
 *
 * @param dateInput - ISO string, timestamp number, or Date instance.
 * @returns Formatted date string (e.g., "Oct 27, 2026").
 */
export function formatDate(dateInput: string | number | Date | null | undefined): string {
  if (!dateInput) return '-'

  const date = typeof dateInput === 'string' || typeof dateInput === 'number'
    ? new Date(dateInput)
    : dateInput

  if (isNaN(date.getTime())) {
    return String(dateInput)
  }

  return new Intl.DateTimeFormat('en-US', {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  }).format(date)
}

