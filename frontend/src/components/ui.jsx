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

export function Spinner() {
  return (
    <span className="inline-block w-4 h-4 border-2 border-slate-500 border-t-indigo-400 rounded-full animate-spin" />
  )
}
