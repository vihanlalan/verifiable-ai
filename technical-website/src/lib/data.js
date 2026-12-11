import { useEffect, useState } from 'react'
import { api } from '../api'

// ---------------------------------------------------------------------------
// Measured results (results/*.json + run_telemetry.json), fetched once.
// ---------------------------------------------------------------------------

let _summaryPromise = null

export function usePaperSummary() {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => {
    if (!_summaryPromise) {
      _summaryPromise = api.paperSummary().catch((e) => {
        _summaryPromise = null
        throw e
      })
    }
    let alive = true
    _summaryPromise.then((d) => alive && setData(d)).catch((e) => alive && setError(e))
    return () => {
      alive = false
    }
  }, [])
  return { data, error }
}

export const DEFENSE_LABELS = {
  standard_svd: 'Standard SVD',
  dw_svd: 'DW-SVD (ours)',
  krum: 'Krum',
  trimmed_mean: 'Trimmed Mean',
  bulyan: 'Bulyan',
  cos_defense: 'CosDefense',
  fltrust: 'FLTrust',
}

export const ATTACK_LABELS = {
  targeted_label_flip: 'Label flip (3→7)',
  gradient_boosting: '50× loud boost',
  targeted_backdoor: 'Sneaky backdoor',
  adaptive_norm_backdoor: 'Size-disguised backdoor',
}

export function findRow(baseline, defense, attack) {
  return baseline?.results?.find((r) => r.defense === defense && r.attack === attack)
}

export const pct = (v, digits = 1) => (v === null || v === undefined ? 'n/a' : `${(v * 100).toFixed(digits)}%`)
export const secs = (v) =>
  v === null || v === undefined ? '—' : v < 0.01 ? `${(v * 1000).toFixed(1)} ms` : `${v.toFixed(v < 1 ? 3 : 2)} s`
