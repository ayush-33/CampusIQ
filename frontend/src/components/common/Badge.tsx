import React from 'react'
import { cn } from '../../lib/utils'

export type BadgeVariant =
  | 'default'
  | 'indigo'
  | 'purple'
  | 'lavender'
  | 'success'
  | 'warning'
  | 'neutral'
  | 'destructive'
export type BadgeSize = 'sm' | 'md'

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: BadgeVariant
  size?: BadgeSize
  icon?: React.ReactNode
}

const variantClasses: Record<BadgeVariant, string> = {
  default: 'bg-slate-100/90 text-slate-700 border-slate-200/80',
  indigo: 'bg-[#f3effe] text-[#6d28d9] border-purple-200/70',
  purple: 'bg-[#7c3aed] text-white border-transparent shadow-2xs',
  lavender: 'bg-[#f3effe] text-[#6d28d9] border-purple-200/70',
  success: 'bg-emerald-50 text-emerald-700 border-emerald-200/80',
  warning: 'bg-amber-50 text-amber-800 border-amber-200/80',
  neutral: 'bg-slate-50 text-slate-600 border-slate-200/80',
  destructive: 'bg-rose-50 text-rose-700 border-rose-200/80',
}

const sizeClasses: Record<BadgeSize, string> = {
  sm: 'px-2.5 py-0.5 text-[11px] font-medium leading-none',
  md: 'px-3 py-1 text-xs font-medium leading-normal',
}

export const Badge: React.FC<BadgeProps> = ({
  variant = 'default',
  size = 'sm',
  icon,
  className,
  children,
  ...props
}) => {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 font-medium rounded-full border',
        'tracking-tight select-none',
        variantClasses[variant],
        sizeClasses[size],
        className
      )}
      {...props}
    >
      {icon && <span className="shrink-0 inline-flex items-center text-current">{icon}</span>}
      <span>{children}</span>
    </span>
  )
}
