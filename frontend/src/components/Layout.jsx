import { NavLink, Outlet } from 'react-router-dom'

const NAV = [
  { to: '/', label: 'Overview', icon: '◆' },
  { to: '/snark', label: 'SNARK Proofs', icon: '🔒' },
  { to: '/chain', label: 'On-Chain', icon: '⛓' },
  { to: '/fl', label: 'FL Defense Lab', icon: '🛡' },
  { to: '/pipeline', label: 'Full Pipeline', icon: '🧬' },
  { to: '/audit', label: 'Contract Audit', icon: '🔍' },
  { to: '/results', label: 'Benchmarks', icon: '📊' },
]

export default function Layout() {
  return (
    <div className="flex min-h-screen bg-[#0b0f17] text-slate-100">
      <aside className="w-64 shrink-0 border-r border-slate-800 bg-[#0d1220] flex flex-col">
        <div className="px-5 py-6 border-b border-slate-800">
          <div className="text-lg font-semibold tracking-tight">FedVerify</div>
          <div className="text-xs text-slate-500 mt-0.5">Verifiable AI Console</div>
        </div>
        <nav className="flex-1 py-4 px-3 space-y-1">
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === '/'}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm transition-colors ${
                  isActive
                    ? 'bg-indigo-500/15 text-indigo-300 font-medium'
                    : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
                }`
              }
            >
              <span className="text-base leading-none">{item.icon}</span>
              {item.label}
            </NavLink>
          ))}
        </nav>
        <div className="px-5 py-4 border-t border-slate-800 text-[11px] text-slate-600 leading-relaxed">
          Real Groth16 proofs, real EVM transactions, real FL training.
          Nothing on this console is simulated.
        </div>
      </aside>
      <main className="flex-1 overflow-y-auto">
        <div className="max-w-6xl mx-auto px-8 py-8">
          <Outlet />
        </div>
      </main>
    </div>
  )
}
