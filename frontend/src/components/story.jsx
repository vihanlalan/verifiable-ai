import { useState } from 'react'
import { Link } from 'react-router-dom'

// ---------------------------------------------------------------------------
// Plain-English-first building blocks. Every technical name appears as a
// small muted subtitle under a plain title, never the other way round.
// ---------------------------------------------------------------------------

export function PageHeader({ step, title, tech, children }) {
  return (
    <header className="space-y-2">
      {step && (
        <div className="text-xs font-medium uppercase tracking-wider text-indigo-300">{step}</div>
      )}
      <h1 className="text-3xl font-semibold text-slate-50 tracking-tight">{title}</h1>
      {tech && <div className="text-xs text-slate-500 mono">Technical name: {tech}</div>}
      {children && <p className="text-slate-300 text-base max-w-3xl leading-relaxed pt-1">{children}</p>}
    </header>
  )
}

export function Section({ title, tech, children, className = '' }) {
  return (
    <section className={`space-y-3 ${className}`}>
      <div>
        <h2 className="text-lg font-semibold text-slate-100">{title}</h2>
        {tech && <div className="text-[11px] text-slate-500 mono mt-0.5">{tech}</div>}
      </div>
      {children}
    </section>
  )
}

export function Analogy({ title = 'In everyday terms', children }) {
  return (
    <div className="rounded-xl border border-indigo-500/30 bg-indigo-500/[0.06] p-5">
      <div className="text-xs font-semibold uppercase tracking-wider text-indigo-300 mb-2">{title}</div>
      <div className="text-slate-200 leading-relaxed">{children}</div>
    </div>
  )
}

export function Callout({ tone = 'info', title, children }) {
  const tones = {
    info: 'border-sky-500/30 bg-sky-500/[0.06] text-sky-300',
    warning: 'border-amber-500/30 bg-amber-500/[0.06] text-amber-300',
    success: 'border-emerald-500/30 bg-emerald-500/[0.06] text-emerald-300',
    danger: 'border-rose-500/30 bg-rose-500/[0.06] text-rose-300',
  }
  return (
    <div className={`rounded-xl border p-4 ${tones[tone]}`}>
      {title && <div className="text-sm font-semibold mb-1">{title}</div>}
      <div className="text-sm text-slate-300 leading-relaxed">{children}</div>
    </div>
  )
}

/** "What goes wrong without this?" vs "How FedVerify fixes it" toggle. */
export function BreakFix({ broken, fixed }) {
  const [mode, setMode] = useState('broken')
  const tab = (key, label, active) =>
    `px-4 py-2 text-sm rounded-lg transition-colors ${
      mode === key ? active : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
    }`
  return (
    <div className="rounded-xl border border-slate-800 bg-[#111726] p-5 space-y-4">
      <div className="flex flex-wrap gap-2">
        <button className={tab('broken', '', 'bg-rose-500/15 text-rose-300')} onClick={() => setMode('broken')}>
          What goes wrong without this?
        </button>
        <button className={tab('fixed', '', 'bg-emerald-500/15 text-emerald-300')} onClick={() => setMode('fixed')}>
          How FedVerify fixes it
        </button>
      </div>
      <div className="text-slate-200 leading-relaxed">{mode === 'broken' ? broken : fixed}</div>
    </div>
  )
}

export function NextStep({ to, label, children }) {
  return (
    <Link
      to={to}
      className="group flex items-center justify-between rounded-xl border border-slate-800 bg-[#111726] px-5 py-4 hover:border-indigo-500/50 transition-colors"
    >
      <div>
        <div className="text-xs text-slate-500">Next</div>
        <div className="text-slate-100 font-medium">{label}</div>
        {children && <div className="text-sm text-slate-400 mt-0.5">{children}</div>}
      </div>
      <span className="text-indigo-300 text-xl group-hover:translate-x-1 transition-transform">→</span>
    </Link>
  )
}

export function Verdict({ ok, okText = 'ACCEPTED', badText = 'REJECTED' }) {
  if (ok === null || ok === undefined) return <span className="text-slate-500">—</span>
  return ok ? (
    <span className="inline-flex items-center gap-1.5 rounded-md bg-emerald-500/15 px-2.5 py-1 text-sm font-semibold text-emerald-300">
      ✓ {okText}
    </span>
  ) : (
    <span className="inline-flex items-center gap-1.5 rounded-md bg-rose-500/15 px-2.5 py-1 text-sm font-semibold text-rose-300">
      ✕ {badText}
    </span>
  )
}

export function ErrorBox({ error }) {
  if (!error) return null
  return (
    <div className="rounded-xl border border-rose-800 bg-rose-950/30 p-4">
      <div className="text-sm font-semibold text-rose-300 mb-1">Something went wrong</div>
      <div className="text-xs text-slate-400 mb-2">
        Is the backend running? <span className="mono">python -m uvicorn backend.main:app --port 8000</span>
      </div>
      <pre className="text-xs text-rose-400 whitespace-pre-wrap max-h-48 overflow-auto">{String(error)}</pre>
    </div>
  )
}
