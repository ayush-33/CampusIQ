import React from 'react'
import { cn } from '../../lib/utils'
import { Spinner } from './Spinner'

export type ButtonVariant = 'primary' | 'secondary' | 'outline' | 'ghost' | 'destructive' | 'lavender'
export type ButtonSize = 'sm' | 'md' | 'lg'

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant
  size?: ButtonSize
  isLoading?: boolean
  leftIcon?: React.ReactNode
  rightIcon?: React.ReactNode
}

const variantClasses: Record<ButtonVariant, string> = {
  primary:
    'bg-[#7c3aed] text-white hover:bg-[#6d28d9] active:bg-[#5b21b6] shadow-xs border border-transparent focus-visible:ring-[#7c3aed]',
  secondary:
    'bg-[#f3effe] text-[#6d28d9] hover:bg-[#ede8fc] active:bg-[#ddd6fe] border border-purple-200/70 focus-visible:ring-[#7c3aed]',
  lavender:
    'bg-[#f3effe] text-[#6d28d9] hover:bg-[#ede8fc] active:bg-[#ddd6fe] border border-purple-200/70 focus-visible:ring-[#7c3aed]',
  outline:
    'bg-white text-slate-700 hover:bg-[#faf8ff] hover:text-[#6d28d9] hover:border-purple-300 active:bg-[#f3effe] border border-slate-300 shadow-2xs focus-visible:ring-[#7c3aed]',
  ghost:
    'bg-transparent text-slate-600 hover:bg-[#f3effe] hover:text-[#6d28d9] active:bg-[#ede8fc] border border-transparent focus-visible:ring-[#7c3aed]',
  destructive:
    'bg-rose-600 text-white hover:bg-rose-700 active:bg-rose-800 shadow-xs border border-transparent focus-visible:ring-rose-500',
}

const sizeClasses: Record<ButtonSize, string> = {
  sm: 'px-3 py-1.5 text-xs font-medium rounded-lg gap-1.5 min-h-[32px]',
  md: 'px-4 py-2 text-sm font-medium rounded-xl gap-2 min-h-[40px]',
  lg: 'px-5 py-2.5 text-base font-medium rounded-xl gap-2.5 min-h-[44px]',
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  (
    {
      variant = 'primary',
      size = 'md',
      isLoading = false,
      leftIcon,
      rightIcon,
      className,
      disabled,
      children,
      ...props
    },
    ref
  ) => {
    const isDisabled = disabled || isLoading

    return (
      <button
        ref={ref}
        disabled={isDisabled}
        className={cn(
          'inline-flex items-center justify-center transition-colors duration-150',
          'cursor-pointer select-none font-sans',
          'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-offset-1',
          'disabled:opacity-50 disabled:cursor-not-allowed disabled:pointer-events-none',
          variantClasses[variant],
          sizeClasses[size],
          className
        )}
        {...props}
      >
        {isLoading ? (
          <Spinner size={size === 'sm' ? 'xs' : 'sm'} className="shrink-0" />
        ) : (
          leftIcon && <span className="shrink-0 inline-flex items-center">{leftIcon}</span>
        )}
        <span className="truncate">{children}</span>
        {!isLoading && rightIcon && (
          <span className="shrink-0 inline-flex items-center">{rightIcon}</span>
        )}
      </button>
    )
  }
)

Button.displayName = 'Button'
