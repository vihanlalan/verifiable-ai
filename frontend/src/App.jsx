import { BrowserRouter, Routes, Route } from 'react-router-dom'
import Layout from './components/Layout'
import Overview from './pages/Overview'
import SnarkDemo from './pages/SnarkDemo'
import OnChain from './pages/OnChain'
import FlPlayground from './pages/FlPlayground'
import Pipeline from './pages/Pipeline'
import Audit from './pages/Audit'
import Results from './pages/Results'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<Overview />} />
          <Route path="/snark" element={<SnarkDemo />} />
          <Route path="/chain" element={<OnChain />} />
          <Route path="/fl" element={<FlPlayground />} />
          <Route path="/pipeline" element={<Pipeline />} />
          <Route path="/audit" element={<Audit />} />
          <Route path="/results" element={<Results />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
