import { lazy, Suspense } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'

const Home = lazy(() => import('./pages/Home'))
const Problem = lazy(() => import('./pages/Problem'))
const Solutions = lazy(() => import('./pages/Solutions'))
const DemosHub = lazy(() => import('./pages/DemosHub'))
const PipelineDemo = lazy(() => import('./pages/PipelineDemo'))
const ReceiptCheck = lazy(() => import('./pages/ReceiptCheck'))
const PeerFilter = lazy(() => import('./pages/PeerFilter'))
const BlockchainJudge = lazy(() => import('./pages/BlockchainJudge'))
const SafetyAudit = lazy(() => import('./pages/SafetyAudit'))
const HowItWorks = lazy(() => import('./pages/HowItWorks'))
const Architecture = lazy(() => import('./pages/Architecture'))
const Benchmarks = lazy(() => import('./pages/Benchmarks'))

export default function App() {
  return (
    <BrowserRouter>
      <Suspense fallback={null}>
        <Routes>
          <Route element={<Layout />}>
            <Route path="/" element={<Home />} />
            <Route path="/problem" element={<Problem />} />
            <Route path="/solutions" element={<Solutions />} />
            <Route path="/demos" element={<DemosHub />} />
            <Route path="/demos/pipeline" element={<PipelineDemo />} />
            <Route path="/receipt-check" element={<ReceiptCheck />} />
            <Route path="/peer-filter" element={<PeerFilter />} />
            <Route path="/blockchain-judge" element={<BlockchainJudge />} />
            <Route path="/safety-audit" element={<SafetyAudit />} />
            <Route path="/how-it-works" element={<HowItWorks />} />
            <Route path="/architecture" element={<Architecture />} />
            <Route path="/benchmarks" element={<Benchmarks />} />

            {/* Legacy aliases preserved for compatibility */}
            <Route path="/snark" element={<Navigate to="/receipt-check" replace />} />
            <Route path="/chain" element={<Navigate to="/blockchain-judge" replace />} />
            <Route path="/fl" element={<Navigate to="/peer-filter" replace />} />
            <Route path="/pipeline" element={<Navigate to="/demos/pipeline" replace />} />
            <Route path="/audit" element={<Navigate to="/safety-audit" replace />} />
            <Route path="/results" element={<Navigate to="/benchmarks" replace />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </Suspense>
    </BrowserRouter>
  )
}
