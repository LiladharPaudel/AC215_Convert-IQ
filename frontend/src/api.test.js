import { describe, it, expect, vi, beforeEach } from 'vitest'
import { getHealth, predictFile, explainVerdict } from './api.js'
import { makeResult } from './test/fixtures.js'

describe('api.js', () => {
  beforeEach(() => vi.unstubAllGlobals())

  it('returns parsed JSON on a 2xx response', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, json: async () => ({ status: 'ok', model_backend: 'cnn' }) })))
    await expect(getHealth()).resolves.toEqual({ status: 'ok', model_backend: 'cnn' })
    expect(fetch).toHaveBeenCalledWith('/api/health')
  })

  it('surfaces the API detail message on an error response', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => ({ ok: false, statusText: 'Unprocessable Entity', json: async () => ({ detail: 'Expected 60 values per record, found 59' }) })))
    await expect(predictFile(new File(['x'], 'bad.json'))).rejects.toThrow('Expected 60 values per record, found 59')
  })

  it('falls back to statusText when the error body is not JSON', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => ({ ok: false, statusText: 'Bad Gateway', json: async () => { throw new Error('nope') } })))
    await expect(getHealth()).rejects.toThrow('Bad Gateway')
  })

  it('posts the file as multipart form data to /api/predict', async () => {
    const f = vi.fn(async () => ({ ok: true, json: async () => ({}) }))
    vi.stubGlobal('fetch', f)
    await predictFile(new File(['{}'], 'ep.json', { type: 'application/json' }))
    const [url, init] = f.mock.calls[0]
    expect(url).toBe('/api/predict'); expect(init.method).toBe('POST')
    expect(init.body).toBeInstanceOf(FormData); expect(init.body.get('file').name).toBe('ep.json')
  })

  it('builds the explain request from the result: means over cycles, 4-decimal rounding', async () => {
    const f = vi.fn(async () => ({ ok: true, json: async () => ({ answer: 'ok', passages: [] }) }))
    vi.stubGlobal('fetch', f)
    const r = makeResult()
    await explainVerdict(r, 'What should I inspect first?')
    const body = JSON.parse(f.mock.calls[0][1].body)
    expect(body.verdict.label).toBe('Grid Phase Disconnection')
    expect(body.question).toBe('What should I inspect first?')
    const expectedUnb = Number((r.cycles.reduce((s, c) => s + c.unbalance, 0) / r.cycles.length).toFixed(4))
    expect(body.mean_unbalance).toBe(expectedUnb)
    expect(body.in_distribution).toBe(true)
  })
})
