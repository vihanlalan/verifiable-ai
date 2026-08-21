export function Card({ title, subtitle, children, className = '' }) {
  return (
    <div className={`rounded-xl border border-slate-800 bg-[#111726] p-5 ${className}`}>
      {title && <h3 className="text-sm font-semibold text-slate-200">{title}</h3>}
      {subtitle && <p className="text-xs text-slate-500 mt-0.5 mb-3">{subtitle}</p>}
      {children}
    </div>
  )
}

export function Button({ children, onClick, disabled, variant = 'primary', className = '' }) {
  const styles = {
    primary: 'bg-indigo-500 hover:bg-indigo-400 text-white disabled:bg-slate-700',
    danger: 'bg-rose-600 hover:bg-rose-500 text-white disabled:bg-slate-700',
    ghost: 'bg-slate-800 hover:bg-slate-700 text-slate-200 disabled:bg-slate-800/50 disabled:text-slate-500',
  }
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className={`px-4 py-2 rounded-lg text-sm font-medium transition-colors disabled:cursor-not-allowed ${styles[variant]} ${className}`}
    >
      {children}
    </button>
  )
}

export function Badge({ children, tone = 'neutral' }) {
  const styles = {
    neutral: 'bg-slate-800 text-slate-300',
    success: 'bg-emerald-500/15 text-emerald-400',
    danger: 'bg-rose-500/15 text-rose-400',
    warning: 'bg-amber-500/15 text-amber-400',
    info: 'bg-indigo-500/15 text-indigo-300',
  }
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-md text-xs font-medium ${styles[tone]}`}>
      {children}
    </span>
  )
}

export function Stat({ label, value, tone = 'neutral' }) {
  const toneColor = {
    neutral: 'text-slate-100',
    success: 'text-emerald-400',
    danger: 'text-rose-400',
  }
  return (
    <div>
      <div className="text-xs text-slate-500">{label}</div>
      <div className={`text-xl font-semibold mono ${toneColor[tone]}`}>{value}</div>
    </div>
  )
}

export function Spinner() {
  return (
    <span className="inline-block w-4 h-4 border-2 border-slate-500 border-t-indigo-400 rounded-full animate-spin" />
  )
}

export function Field({ label, children }) {
  return (
    <label className="block">
      <span className="block text-xs text-slate-400 mb-1">{label}</span>
      {children}
    </label>
  )
}

export const selectClass =
  'w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:ring-2 focus:ring-indigo-500'
export const inputClass = selectClass
