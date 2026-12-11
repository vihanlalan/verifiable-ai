import { Suspense, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { MenuIcon, CrossIcon, ShieldMark } from './Icons'

const PRIMARY_NAV = [
  { to: '/', label: 'Home' },
  { to: '/problem', label: 'Why It Matters' },
  { to: '/solutions', label: 'Solutions' },
  { to: '/demos', label: 'Interactive Demos' },
  { to: '/how-it-works', label: 'How It Works' },
  { to: '/architecture', label: 'Architecture' },
  { to: '/benchmarks', label: 'Benchmarks' },
]

const DEMO_TABS = [
  { to: '/demos', label: 'Overview', exact: true },
  { to: '/demos/pipeline', label: '5-Round Pipeline' },
  { to: '/receipt-check', label: 'Tier 1 · Receipt Check' },
  { to: '/peer-filter', label: 'Tier 2 · Peer Filter' },
  { to: '/blockchain-judge', label: 'Tier 3 · Blockchain Judge' },
  { to: '/safety-audit', label: 'Safety Inspector' },
]

const DEMO_PATHS = new Set([
  '/demos',
  '/demos/pipeline',
  '/receipt-check',
  '/peer-filter',
  '/blockchain-judge',
  '/safety-audit',
])

export default function Layout() {
  const [mobileOpen, setMobileOpen] = useState(false)
  const { pathname } = useLocation()
  const inDemos = DEMO_PATHS.has(pathname) || pathname.startsWith('/demos')

  const navItemClass = ({ isActive }) =>
    `px-3 py-1.5 rounded-md text-sm font-medium transition-colors whitespace-nowrap ${
      isActive
        ? 'bg-[#244C3B] text-[#F7F4EC]'
        : 'text-[#292F2A] hover:bg-[#E9DFC9]/80'
    }`

  return (
    <div className="min-h-screen flex flex-col bg-[#F7F4EC] text-[#292F2A]">
      <header className="sticky top-0 z-30 border-b border-[#D9D0BA] bg-[#F7F4EC]/95 backdrop-blur-sm">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          <Link to="/" className="flex items-center gap-2.5 shrink-0" onClick={() => setMobileOpen(false)}>
            <ShieldMark className="w-8 h-8" />
            <div>
              <div className="text-base font-bold tracking-tight text-[#292F2A] leading-none">FedVerify 2.0</div>
              <div className="text-[11px] text-[#5A625B] leading-tight mt-0.5">Verifiable Federated AI</div>
            </div>
          </Link>

          <nav className="hidden lg:flex items-center gap-1" aria-label="Primary navigation">
            {PRIMARY_NAV.map((item) => {
              const activeOverride = item.to === '/demos' && inDemos
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.to === '/'}
                  className={({ isActive }) =>
                    navItemClass({ isActive: activeOverride || isActive })
                  }
                >
                  {item.label}
                </NavLink>
              )
            })}
          </nav>

          <div className="hidden lg:flex items-center gap-3 shrink-0">
            <Link
              to="/demos/pipeline"
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md text-sm font-medium bg-[#BD684B] hover:bg-[#9E5238] text-[#F7F4EC] transition-colors"
            >
              Launch Live Demos
            </Link>
          </div>

          <button
            type="button"
            onClick={() => setMobileOpen((v) => !v)}
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={mobileOpen}
            className="lg:hidden p-2 rounded-md border border-[#C2B69A] text-[#292F2A] hover:bg-[#E9DFC9]"
          >
            {mobileOpen ? <CrossIcon className="w-5 h-5" /> : <MenuIcon className="w-5 h-5" />}
          </button>
        </div>

        {mobileOpen && (
          <nav className="lg:hidden border-t border-[#D9D0BA] bg-[#EFE8D6] px-4 py-3 space-y-1" aria-label="Mobile navigation">
            {PRIMARY_NAV.map((item) => {
              const activeOverride = item.to === '/demos' && inDemos
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.to === '/'}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) =>
                    `block px-3 py-2 rounded-md text-sm font-medium ${
                      activeOverride || isActive ? 'bg-[#244C3B] text-[#F7F4EC]' : 'text-[#292F2A] hover:bg-[#E9DFC9]'
                    }`
                  }
                >
                  {item.label}
                </NavLink>
              )
            })}
          </nav>
        )}

        {inDemos && (
          <div className="border-t border-[#D9D0BA] bg-[#EFE8D6]">
            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-2 flex items-center gap-1.5 overflow-x-auto">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[#5A625B] mr-2 shrink-0">
                Interactive Labs:
              </span>
              {DEMO_TABS.map((t) => (
                <NavLink
                  key={t.to}
                  to={t.to}
                  end={t.exact}
                  className={({ isActive }) =>
                    `px-3 py-1 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                      isActive
                        ? 'bg-[#292F2A] text-[#F7F4EC]'
                        : 'text-[#292F2A] hover:bg-[#E9DFC9] border border-transparent hover:border-[#C2B69A]'
                    }`
                  }
                >
                  {t.label}
                </NavLink>
              ))}
            </div>
          </div>
        )}
      </header>

      <main className="flex-1">
        <Suspense
          fallback={
            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-16 text-sm text-[#5A625B]">
              Loading view…
            </div>
          }
        >
          <Outlet />
        </Suspense>
      </main>

      <footer className="border-t border-[#D9D0BA] bg-[#292F2A] text-[#E9DFC9]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 grid md:grid-cols-3 gap-8 text-sm">
          <div className="space-y-2">
            <div className="flex items-center gap-2 font-semibold text-[#F7F4EC]">
              <ShieldMark className="w-6 h-6" />
              <span>FedVerify 2.0</span>
            </div>
            <p className="text-xs text-[#C2B69A] leading-relaxed">
              Three-tier verification for federated learning: Tensor-SumCheck + Groth16 math receipts, DW-SVD median/MAD peer filtering,
              on-chain EVM enforcement with BMLP lineage, and bytecode gate-dominance auditing.
            </p>
          </div>

          <div className="space-y-2">
            <div className="text-xs font-semibold uppercase tracking-wider text-[#B69A59]">Explore</div>
            <div className="grid grid-cols-2 gap-1.5 text-xs">
              {PRIMARY_NAV.map((item) => (
                <Link key={item.to} to={item.to} className="text-[#E9DFC9] hover:text-[#F7F4EC] underline-offset-2 hover:underline">
                  {item.label}
                </Link>
              ))}
            </div>
          </div>

          <div className="space-y-2 text-xs text-[#C2B69A] leading-relaxed">
            <div className="text-xs font-semibold uppercase tracking-wider text-[#B69A59]">Transparency</div>
            <p>
              Interactive labs execute real FastAPI endpoints, PyTorch training, in-process <span className="mono">py-evm</span> transactions,
              and <span className="mono">solc</span> bytecode analysis. Measured benchmarks load directly from <span className="mono">results/*.json</span>{' '}
              and <span className="mono">checkpoints/full_pipeline/</span>.
            </p>
          </div>
        </div>
      </footer>
    </div>
  )
}
