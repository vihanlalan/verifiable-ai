const BASE = '/api'

async function req(method, path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`${method} ${path} -> ${res.status}: ${text}`)
  }
  return res.json()
}

export const api = {
  health: () => req('GET', '/health'),

  // SNARK
  prove: (body) => req('POST', '/snark/prove', body),
  snarkCompare: (body) => req('POST', '/snark/compare', body),

  // Chain
  chainStatus: () => req('GET', '/chain/status'),
  deploy: () => req('POST', '/chain/deploy'),
  registerClient: (body) => req('POST', '/chain/register-client', body),
  submitUpdate: (body) => req('POST', '/chain/submit-update', body),
  submitUpdateWithProof: (body) => req('POST', '/chain/submit-update-with-proof', body),
  sampledGroth16: (body) => req('POST', '/chain/sampled-groth16', body),
  commitModel: (body) => req('POST', '/chain/commit-model', body),
  slashClient: (body) => req('POST', '/chain/slash-client', body),
  gasReport: () => req('GET', '/chain/gas-report'),
  verifyParam: (body) => req('POST', '/chain/verify-param', body),

  // FL
  flRun: (body) => req('POST', '/fl/run', body),
  flJob: (id) => req('GET', `/fl/jobs/${id}`),

  // Full pipeline
  pipelineRun: (body) => req('POST', '/pipeline/run', body),
  pipelineJob: (id) => req('GET', `/pipeline/jobs/${id}`),

  // Results
  paperSummary: () => req('GET', '/results/paper-summary'),

  // Audit
  runMutationTests: () => req('POST', '/audit/run-mutation-tests'),
}
