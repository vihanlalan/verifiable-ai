import { Suspense } from 'react'
import { NavLink, Outlet } from 'react-router-dom'

const STORY = [
  { to: '/', n: 1, label: 'The Big Picture', sub: 'How it all fits together' },
  { to: '/receipt-check', n: 2, label: 'Receipt Check', sub: 'Tier 1 · Was the homework real?' },
  { to: '/peer-filter', n: 3, label: 'Peer Filter', sub: 'Tier 2 · Is anyone sabotaging?' },
  { to: '/blockchain-judge', n: 4, label: 'Blockchain Judge', sub: 'Tier 3 · Public record & penalties' },
  { to: '/safety-audit', n: 5, label: 'Safety Inspector', sub: 'Are the locks still there?' },
]


const linkClass = ({ isActive }) =>
  `flex items-start gap-3 px-3 py-2.5 rounded-lg transition-colors ${
    isActive ? 'bg-indigo-500/15 text-indigo-200' : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
  }`

export default function Layout() {
  return (
    <div className="flex min-h-screen bg-[#0b0f17] text-slate-100">
      <aside className="w-72 shrink-0 border-r border-slate-800 bg-[#0d1220] flex flex-col sticky top-0 self-start h-screen">
        <div className="px-5 py-6 border-b border-slate-800">
          <div className="text-lg font-semibold tracking-tight">🛡️ FedVerify 2.0</div>
          <div className="text-xs text-slate-500 mt-0.5">Training one AI together, without trusting each other</div>
        </div>

        <nav className="flex-1 overflow-y-auto py-4 px-3 space-y-1">
          <div className="px-3 pb-2 text-[10px] font-semibold uppercase tracking-wider text-slate-600">The story</div>
          {STORY.map((item) => (
            <NavLink key={item.to} to={item.to} end={item.to === '/'} className={linkClass}>
              {({ isActive }) => (
                <>
                  <span
                    className={`mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-semibold ${
                      isActive ? 'bg-indigo-500 text-white' : 'bg-slate-800 text-slate-400'
                    }`}
                  >
                    {item.n}
                  </span>
                  <span>
                    <span className="block text-sm font-medium">{item.label}</span>
                    <span className="block text-[11px] text-slate-500">{item.sub}</span>
                  </span>
                </>
              )}
            </NavLink>
          ))}

          <div className="px-3 pt-5 pb-2 text-[10px] font-semibold uppercase tracking-wider text-slate-600">Evidence</div>
          <NavLink to="/benchmarks" className={linkClass}>
            <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center text-sm">📊</span>
            <span>
              <span className="block text-sm font-medium">All Measured Data</span>
              <span className="block text-[11px] text-slate-500">175-run benchmark, costs, limits</span>
            </span>
          </NavLink>
        </nav>

        <div className="px-5 py-4 border-t border-slate-800 text-[11px] text-slate-600 leading-relaxed">
          Live buttons run the real code: real proofs, real EVM transactions, real training.
          Tables marked “measured” come from the saved experiment results.
        </div>
      </aside>
      <main className="flex-1 min-w-0">
        <div className="max-w-6xl mx-auto px-8 py-10">
          <Suspense fallback={<div className="text-sm text-slate-500">Loading…</div>}>
            <Outlet />
          </Suspense>
        </div>
      </main>
    </div>
  )
}
