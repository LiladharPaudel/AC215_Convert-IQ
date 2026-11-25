import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import App from './App.jsx'
import { makeResult, modelCard, mockFetch } from './test/fixtures.js'

vi.mock('./components/WaveformScope.jsx', () => ({ default: () => <canvas data-testid="scope" /> }))
vi.mock('./components/AssistantPanel.jsx', () => ({ default: () => <div data-testid="assistant-stub" /> }))

const health = { status: 'ok', model_version: 'cnn-k5-a040-T1.14-582389c0', model_backend: 'cnn' }

describe('App', () => {
  it('shows the API status from /api/health and the upload screen by default', async () => {
    vi.stubGlobal('fetch', mockFetch({ '/api/health': health, '/api/model': modelCard }))
    render(<App />)
    await waitFor(() => expect(screen.getByText(/API online/)).toBeInTheDocument())
    expect(document.querySelector('.status')).toHaveTextContent(/cnn-k5-a040/)
    expect(screen.getByText('Drop a recorded episode here')).toBeInTheDocument()
    expect(screen.queryByTestId('backend-notice')).not.toBeInTheDocument()
  })

  it('shows the fallback notice when health reports the rules backend', async () => {
    vi.stubGlobal('fetch', mockFetch({ '/api/health': { ...health, model_backend: 'rules', model_version: 'rules-v0' }, '/api/model': modelCard }))
    render(<App />)
    await waitFor(() => expect(screen.getByTestId('backend-notice')).toBeInTheDocument())
  })

  it('marks the API offline when health fails', async () => {
    vi.stubGlobal('fetch', mockFetch({ '/api/health': new Error('down'), '/api/model': new Error('down') }))
    render(<App />)
    await waitFor(() => expect(screen.getByText('API offline')).toBeInTheDocument())
  })

  it('runs a diagnosis end to end: upload → results → history → back', async () => {
    vi.stubGlobal('fetch', mockFetch({ '/api/health': health, '/api/model': modelCard, '/api/predict': makeResult() }))
    render(<App />)
    await waitFor(() => screen.getByText(/API online/))
    const file = new File(['[]'], 'ep.json', { type: 'application/json' })
    fireEvent.change(screen.getByLabelText('Choose an episode file'), { target: { files: [file] } })
    await waitFor(() => expect(screen.getByRole('heading', { level: 2, name: 'Grid Phase Disconnection' })).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: 'History' }))
    expect(screen.getByText('episode_grid_phase_disconnection.json')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Open' }))
    expect(screen.getByRole('heading', { level: 2, name: 'Grid Phase Disconnection' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Upload another' }))
    expect(screen.getByText('Drop a recorded episode here')).toBeInTheDocument()
  })

  it('shows the API error message when a prediction is rejected', async () => {
    vi.stubGlobal('fetch', mockFetch({ '/api/health': health, '/api/model': modelCard, '/api/predict': { __status: 422, body: { detail: 'Expected 60 values per record, found 59' } } }))
    render(<App />)
    await waitFor(() => screen.getByText(/API online/))
    fireEvent.change(screen.getByLabelText('Choose an episode file'), { target: { files: [new File(['x'], 'bad.json')] } })
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('Expected 60 values per record, found 59'))
  })
})
