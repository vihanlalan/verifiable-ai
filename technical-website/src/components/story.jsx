import { useState } from 'react'
import { Link } from 'react-router-dom'
import { AlertIcon, ArrowRightIcon, CheckIcon, CrossIcon } from './Icons'

export function PageHeader({ eyebrow, title, tech, children, action }) {
  return (
    <header className="pb-8 border-b border-[#D9D0BA]">
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6">
        <div className="space-y-3 max-w-3xl">
          {eyebrow && (
            <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.08em] text-[#244C3B]">
              <span className="inline-block w-5 h-px bg-[#B69A59]" />
              {eyebrow}
            </div>
          )}
          <h1 className="text-3xl sm:text-4xl font-bold text-[#292F2A] leading-[1.15]">{title}</h1>
          {children && <p className="text-base sm:text-lg text-[#5A625B] leading-relaxed">{children}</p>}
          {tech && (
            <div className="pt-1 text-xs text-[#5A625B] mono">
              System scope: <span className="text-[#292F2A]">{tech}</span>
            </div>
          )}
        </div>
        {action && <div className="shrink-0">{action}</div>}
      </div>
    </header>
  )
}

export function Section({ title, subtitle, tech, children, className = '' }) {
  return (
    <section className={`space-y-5 ${className}`}>
      <div className="space-y-1">
        <h2 className="text-xl sm:text-2xl font-semibold text-[#292F2A]">{title}</h2>
        {subtitle && <p className="text-sm sm:text-base text-[#5A625B] max-w-3xl leading-relaxed">{subtitle}</p>}
        {tech && <div className="text-xs text-[#5A625B] mono pt-0.5">{tech}</div>}
      </div>
      {children}
    </section>
  )
}

export function Analogy({ title = 'Everyday analogy', children }) {
  return (
    <div className="border-l-4 border-[#B69A59] bg-[#EFE8D6] px-5 py-4 rounded-r-md">
      <div className="text-xs font-semibold uppercase tracking-[0.08em] text-[#6D5623] mb-1.5">{title}</div>
      <div className="text-sm sm:text-base text-[#292F2A] leading-relaxed">{children}</div>
    </div>
  )
}

export function Callout({ tone = 'info', title, children }) {
  const tones = {
    info: 'border-[#244C3B]/30 bg-[#E6F2EC]/60 text-[#244C3B]',
    warning: 'border-[#B69A59]/60 bg-[#FBF3E2] text-[#784A0E]',
    success: 'border-[#1E6B4B]/35 bg-[#E6F2EC] text-[#1E6B4B]',
    danger: 'border-[#A8382B]/35 bg-[#FBEAE7] text-[#A8382B]',
  }
  return (
    <div className={`border rounded-md p-4 ${tones[tone]}`}>
      {title && <div className="text-sm font-semibold mb-1">{title}</div>}
      <div className="text-sm text-[#292F2A] leading-relaxed">{children}</div>
    </div>
  )
}

export function BreakFix({ broken, fixed, brokenLabel = 'What goes wrong without this', fixedLabel = 'How FedVerify fixes it' }) {
  const [mode, setMode] = useState('broken')
  return (
    <div className="border border-[#C2B69A] rounded-md bg-[#F7F4EC] overflow-hidden">
      <div className="flex flex-wrap border-b border-[#D9D0BA] bg-[#EFE8D6]/70 px-3 pt-2.5 gap-1">
        <button
          type="button"
          onClick={() => setMode('broken')}
          className={`px-4 py-2 text-sm font-medium rounded-t-md border-b-2 transition-colors cursor-pointer ${
            mode === 'broken'
              ? 'border-[#A8382B] bg-[#F7F4EC] text-[#A8382B]'
              : 'border-transparent text-[#5A625B] hover:text-[#292F2A]'
          }`}
        >
          {brokenLabel}
        </button>
        <button
          type="button"
          onClick={() => setMode('fixed')}
          className={`px-4 py-2 text-sm font-medium rounded-t-md border-b-2 transition-colors cursor-pointer ${
            mode === 'fixed'
              ? 'border-[#244C3B] bg-[#F7F4EC] text-[#244C3B]'
              : 'border-transparent text-[#5A625B] hover:text-[#292F2A]'
          }`}
        >
          {fixedLabel}
        </button>
      </div>
      <div className="p-5 text-sm sm:text-base text-[#292F2A] leading-relaxed">{mode === 'broken' ? broken : fixed}</div>
    </div>
  )
}

export function NextStep({ to, label, children }) {
  return (
    <Link
      to={to}
      className="group flex items-center justify-between gap-4 border border-[#C2B69A] bg-[#EFE8D6]/60 hover:bg-[#E9DFC9] hover:border-[#244C3B] rounded-md px-5 py-4 transition-colors"
    >
      <div>
        <div className="text-xs font-semibold uppercase tracking-[0.06em] text-[#5A625B]">Continue</div>
        <div className="text-base font-semibold text-[#292F2A] mt-0.5">{label}</div>
        {children && <div className="text-sm text-[#5A625B] mt-0.5">{children}</div>}
      </div>
      <ArrowRightIcon className="w-5 h-5 text-[#244C3B] shrink-0 group-hover:translate-x-1 transition-transform" />
    </Link>
  )
}

export function Verdict({ ok, okText = 'ACCEPTED', badText = 'REJECTED' }) {
  if (ok === null || ok === undefined) return <span className="text-[#5A625B]">—</span>
  return ok ? (
    <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-semibold bg-[#E6F2EC] text-[#1E6B4B] border border-[#1E6B4B]/25">
      <CheckIcon className="w-3.5 h-3.5" />
      {okText}
    </span>
  ) : (
    <span className="inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-semibold bg-[#FBEAE7] text-[#A8382B] border border-[#A8382B]/25">
      <CrossIcon className="w-3.5 h-3.5" />
      {badText}
    </span>
  )
}

export function ErrorBox({ error }) {
  if (!error) return null
  const msg = String(error)
  const isCircuitMissing = msg.includes('503') && msg.includes('Groth16 circuit artifacts')
  const isNetwork = msg.includes('Failed to fetch') || msg.includes('NetworkError') || msg.includes('502') || msg.includes('504')

  if (isCircuitMissing) {
    return (
      <div className="border border-[#B69A59] bg-[#FBF3E2] rounded-md p-4 space-y-2">
        <div className="flex items-center gap-2 text-sm font-semibold text-[#784A0E]">
          <AlertIcon className="w-4 h-4 shrink-0" />
          Groth16 circuit artifacts are not built in this checkout
        </div>
        <p className="text-sm text-[#292F2A] leading-relaxed">
          The backend is running normally, but the optional <span className="mono text-xs">circom</span> / <span className="mono text-xs">snarkjs</span> build
          artifacts (<span className="mono text-xs">fedverify/security/circuits/build/</span>) have not been compiled yet. You can run the fast{' '}
          <strong>Tensor-SumCheck</strong> check, <strong>Peer Filter</strong>, <strong>EVM contract/Merkle checks</strong>, and{' '}
          <strong>Safety Inspector</strong> live right away, or follow{' '}
          <span className="mono text-xs">fedverify/security/circuits/README.md</span> to build the Groth16 circuit.
        </p>
      </div>
    )
  }

  return (
    <div className="border border-[#A8382B]/40 bg-[#FBEAE7] rounded-md p-4 space-y-2">
      <div className="flex items-center gap-2 text-sm font-semibold text-[#A8382B]">
        <AlertIcon className="w-4 h-4 shrink-0" />
        {isNetwork ? 'Unable to reach the backend API' : 'Request returned an error'}
      </div>
      {isNetwork && (
        <div className="text-xs text-[#292F2A]">
          Start the FastAPI backend from the project root:{' '}
          <code className="mono bg-[#F7F4EC] px-1.5 py-0.5 rounded border border-[#D9D0BA]">
            python -m uvicorn backend.main:app --port 8000
          </code>
        </div>
      )}
      <pre className="text-xs mono text-[#8B2C21] whitespace-pre-wrap max-h-44 overflow-auto">{msg}</pre>
    </div>
  )
}
