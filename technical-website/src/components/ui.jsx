import { useState } from 'react'
import { ChevronDownIcon } from './Icons'

export function Button({ children, onClick, disabled, variant = 'primary', className = '', type = 'button' }) {
  const styles = {
    primary: 'bg-[#244C3B] hover:bg-[#1B3A2D] text-[#F7F4EC] border border-[#244C3B] disabled:bg-[#D9D0BA] disabled:border-[#D9D0BA] disabled:text-[#5A625B]',
    accent: 'bg-[#BD684B] hover:bg-[#9E5238] text-[#F7F4EC] border border-[#BD684B] disabled:bg-[#D9D0BA] disabled:border-[#D9D0BA] disabled:text-[#5A625B]',
    danger: 'bg-[#A8382B] hover:bg-[#8B2C21] text-[#F7F4EC] border border-[#A8382B] disabled:bg-[#D9D0BA] disabled:border-[#D9D0BA] disabled:text-[#5A625B]',
    secondary: 'bg-[#E9DFC9] hover:bg-[#DDD0B3] text-[#292F2A] border border-[#C2B69A] disabled:opacity-50',
    ghost: 'bg-transparent hover:bg-[#E9DFC9]/70 text-[#292F2A] border border-[#C2B69A] disabled:opacity-50',
    dark: 'bg-[#292F2A] hover:bg-[#1D221E] text-[#F7F4EC] border border-[#292F2A] disabled:opacity-50',
  }
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={`inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md text-sm font-medium transition-colors cursor-pointer disabled:cursor-not-allowed ${styles[variant]} ${className}`}
    >
      {children}
    </button>
  )
}

export function Spinner({ className = '' }) {
  return (
    <span
      aria-label="Loading"
      className={`inline-block w-4 h-4 border-2 border-[#C2B69A] border-t-[#244C3B] rounded-full animate-spin ${className}`}
    />
  )
}

export function Tag({ children, tone = 'neutral', className = '' }) {
  const tones = {
    neutral: 'bg-[#E9DFC9] text-[#292F2A] border-[#C2B69A]',
    forest: 'bg-[#244C3B]/10 text-[#244C3B] border-[#244C3B]/25',
    brass: 'bg-[#B69A59]/15 text-[#6D5623] border-[#B69A59]/40',
    terracotta: 'bg-[#BD684B]/12 text-[#8C432B] border-[#BD684B]/35',
    success: 'bg-[#E6F2EC] text-[#1E6B4B] border-[#1E6B4B]/25',
    warning: 'bg-[#FBF3E2] text-[#8A5612] border-[#B69A59]/45',
    danger: 'bg-[#FBEAE7] text-[#A8382B] border-[#A8382B]/30',
    dark: 'bg-[#292F2A] text-[#F7F4EC] border-[#292F2A]',
  }
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded text-xs font-medium border ${tones[tone]} ${className}`}>
      {children}
    </span>
  )
}

export function DisclosurePanel({ title, subtitle = 'Technical explanation & implementation details', defaultOpen = false, children }) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div className="border border-[#C2B69A] rounded-md bg-[#F7F4EC]">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="w-full flex items-center justify-between gap-4 px-4 py-3 text-left hover:bg-[#E9DFC9]/50 transition-colors cursor-pointer"
      >
        <div>
          <div className="text-sm font-semibold text-[#292F2A]">{title}</div>
          {subtitle && <div className="text-xs text-[#5A625B] mt-0.5">{subtitle}</div>}
        </div>
        <ChevronDownIcon className={`w-4 h-4 text-[#5A625B] shrink-0 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>
      {open && <div className="px-4 pb-4 pt-2 border-t border-[#D9D0BA] text-sm text-[#292F2A] space-y-3">{children}</div>}
    </div>
  )
}
