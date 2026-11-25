import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import AssistantPanel from './AssistantPanel.jsx'
import { makeResult, mockFetch } from '../test/fixtures.js'

describe('AssistantPanel', () => {
  it('hides itself with an instruction when the knowledge base is not available', async () => {
    vi.stubGlobal('fetch', mockFetch({ '/api/rag/status': { available: false, chunks: 0 } }))
    render(<AssistantPanel result={makeResult()} />)
    await waitFor(() => expect(screen.getByText(/knowledge base is not loaded/)).toBeInTheDocument())
  })

  it('treats a failed status call as unavailable', async () => {
    vi.stubGlobal('fetch', mockFetch({ '/api/rag/status': new Error('network') }))
    render(<AssistantPanel result={makeResult()} />)
    await waitFor(() => expect(screen.getByText(/knowledge base is not loaded/)).toBeInTheDocument())
  })

  it('shows the passage count and an Explain button when available, then renders a cited answer', async () => {
    vi.stubGlobal('fetch', mockFetch({
      '/api/rag/status': { available: true, chunks: 21 },
      '/api/rag/explain': { answer: 'Phase C lost [primer.txt].\n\nInspect the fuse first.', passages: [{ source: 'primer.txt', chunk_index: 3, distance: 0.23, text: '…' }], model: 'gemini-2.5-flash', latency_ms: 4000 },
    }))
    render(<AssistantPanel result={makeResult()} />)
    await waitFor(() => expect(screen.getByText('21 passages indexed')).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: 'Explain this verdict' }))
    await waitFor(() => expect(screen.getByText(/Inspect the fuse first/)).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: /Show 1 sources/ }))
    expect(screen.getByText('primer.txt')).toBeInTheDocument()
  })

  it('shows an error turn when the explain call fails', async () => {
    vi.stubGlobal('fetch', mockFetch({
      '/api/rag/status': { available: true, chunks: 21 },
      '/api/rag/explain': { __status: 502, body: { detail: 'The assistant could not answer' } },
    }))
    render(<AssistantPanel result={makeResult()} />)
    await waitFor(() => screen.getByRole('button', { name: 'Explain this verdict' }))
    fireEvent.click(screen.getByRole('button', { name: 'Explain this verdict' }))
    await waitFor(() => expect(screen.getByText(/could not answer/)).toBeInTheDocument())
  })
})
