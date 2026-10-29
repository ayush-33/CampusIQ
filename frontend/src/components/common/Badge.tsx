import React from 'react'
import { cn } from '../../lib/utils'

export type BadgeVariant = 'default' | 'indigo' | 'success' | 'warning' | 'neutral' | 'destructive'
export type BadgeSize = 'sm' | 'md'

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: BadgeVariant
  size?: BadgeSize
  icon?: React.ReactNode
}

const variantClasses: Record<BadgeVariant, string> = {
  default: 'bg-slate-100 text-slate-700 border-slate-200/80',
  indigo: 'bg-indigo-50 text-indigo-700 border-indigo-200/80',
  success: 'bg-emerald-50 text-emerald-700 border-emerald-200/80',
  warning: 'bg-amber-50 text-amber-700 border-amber-200/80',
  neutral: 'bg-slate-50 text-slate-600 border-slate-200',
  destructive: 'bg-rose-50 text-rose-700 border-rose-200/80',
}

const sizeClasses: Record<BadgeSize, string> = {
  sm: 'px-2 py-0.5 text-xs',
  md: 'px-2.5 py-1 text-xs',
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
