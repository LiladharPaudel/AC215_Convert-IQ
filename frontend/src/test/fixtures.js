/** A realistic /api/predict response (CNN backend, 8-category taxonomy) shared by the tests. */
export function makeCycle(index, overrides = {}) {
  return {
    index, rms: [1504.1, 1494.5, 1504.5], unbalance: 0.0044, distortion: 0.0001,
    label: 'Healthy / Normal Operation', confidence: 0.99, healthy: true, fault_id: 0, ...overrides,
  }
}

export function makeResult(overrides = {}) {
  const cycles = Array.from({ length: 10 }, (_, i) =>
    i >= 6 ? makeCycle(i, { label: 'Grid Phase Disconnection', healthy: false, fault_id: 15, rms: [1504.1, 1494.5, 25.1], unbalance: 0.49 }) : makeCycle(i))
  return {
    episode: { filename: 'episode_grid_phase_disconnection.json', n_cycles: 10, samples_per_phase: 20, phases: 3, sample_rate_hz: 1000, source: 'file' },
    verdict: {
      label: 'Grid Phase Disconnection', healthy: false, confidence: 0.96, first_fault_cycle: 6,
      alternatives: [{ label: 'Grid Disturbance', probability: 0.03 }, { label: 'AC Grid Short Circuit', probability: 0.01 }],
    },
    cycles,
    waveform: Array.from({ length: 10 }, () => Array.from({ length: 60 }, (_, k) => Math.sin(k / 3) * 2000)),
    in_distribution: true,
    ood: { method: 'energy', threshold: -10.154, flagged_fraction: 0.1, flagged: false, episode_min_fraction: 0.5 },
    inference_ms: 84.0,
    model_version: 'cnn-k5-a040-T1.14-582389c0',
    model_backend: 'cnn',
    taxonomy: 'product-8',
    ...overrides,
  }
}

export const healthyResult = () => makeResult({
  verdict: { label: 'Healthy / Normal Operation', healthy: true, confidence: 0.99, first_fault_cycle: null, alternatives: [] },
  cycles: Array.from({ length: 10 }, (_, i) => makeCycle(i)),
})

export const modelCard = { version: 'cnn-k5-a040-T1.14-582389c0', kind: '1-D CNN (calibrated)', input_shape: [20, 3], classes: Array.from({ length: 8 }, (_, i) => `c${i}`), backend: 'cnn' }

/** Minimal fetch mock: route by URL substring. */
export function mockFetch(routes) {
  return vi.fn(async (url, init) => {
    for (const [match, value] of Object.entries(routes)) {
      if (String(url).includes(match)) {
        const v = typeof value === 'function' ? value(init) : value
        if (v instanceof Error) throw v
        const { status = 200, body = v } = v && v.__status ? { status: v.__status, body: v.body } : {}
        return { ok: status < 400, status, statusText: status === 422 ? 'Unprocessable Entity' : 'OK', json: async () => body }
      }
    }
    throw new Error(`unmocked fetch: ${url}`)
  })
}
