import { lazy, Suspense } from 'react'
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import Layout from './components/Layout'

// Guided story (non-technical audience)
const BigPicture = lazy(() => import('./pages/BigPicture'))
const ReceiptCheck = lazy(() => import('./pages/ReceiptCheck'))
const PeerFilter = lazy(() => import('./pages/PeerFilter'))
const BlockchainJudge = lazy(() => import('./pages/BlockchainJudge'))
const SafetyAudit = lazy(() => import('./pages/SafetyAudit'))
const Benchmarks = lazy(() => import('./pages/Benchmarks'))


export default function App() {
  return (
    <BrowserRouter>
      <Suspense fallback={null}>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<BigPicture />} />
          <Route path="/receipt-check" element={<ReceiptCheck />} />
          <Route path="/peer-filter" element={<PeerFilter />} />
          <Route path="/blockchain-judge" element={<BlockchainJudge />} />
          <Route path="/safety-audit" element={<SafetyAudit />} />
          <Route path="/benchmarks" element={<Benchmarks />} />

          {/* URLs from the earlier developer console */}
          <Route path="/snark" element={<Navigate to="/receipt-check" replace />} />
          <Route path="/chain" element={<Navigate to="/blockchain-judge" replace />} />
          <Route path="/fl" element={<Navigate to="/peer-filter" replace />} />
          <Route path="/pipeline" element={<Navigate to="/" replace />} />
          <Route path="/audit" element={<Navigate to="/safety-audit" replace />} />
          <Route path="/results" element={<Navigate to="/benchmarks" replace />} />
        </Route>
      </Routes>
      </Suspense>
    </BrowserRouter>
  )
}
