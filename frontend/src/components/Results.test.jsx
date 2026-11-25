import { render, screen, fireEvent, act } from '@testing-library/react'
import Results from './Results.jsx'
import { makeResult } from '../test/fixtures.js'

vi.mock('./AssistantPanel.jsx', () => ({ default: () => <div data-testid="assistant-stub" /> }))

describe('Results', () => {
  beforeEach(() => { vi.useFakeTimers() })
  afterEach(() => { vi.useRealTimers() })

  it('renders the file header, metrics for the current cycle and one timeline bar per cycle', () => {
    render(<Results result={makeResult()} onReset={() => {}} />)
    expect(screen.getByText('episode_grid_phase_disconnection.json')).toBeInTheDocument()
    expect(screen.getByText(/10 cycles/)).toBeInTheDocument()
    expect(screen.getByText('RMS phase A').nextSibling).toHaveTextContent('1504')
    const bars = screen.getAllByTitle(/^Cycle \d+:/)
    expect(bars).toHaveLength(10)
    expect(bars.filter((b) => b.className.includes('fault'))).toHaveLength(4)   // cycles 7-10 are faults
  })

  it('marks fault cycles from the healthy flag, not the label text', () => {
    const r = makeResult()
    r.cycles[0].healthy = false   // label still says healthy; flag wins
    render(<Results result={r} onReset={() => {}} />)
    expect(screen.getByTitle(/^Cycle 1:/).className).toContain('fault')
  })

  it('advances the replay on a timer and stops when a bar is clicked', () => {
    render(<Results result={makeResult()} onReset={() => {}} />)
    expect(screen.getByText(/cycle 1 \/ 10/)).toBeInTheDocument()
    act(() => { vi.advanceTimersByTime(850) })
    expect(screen.getByText(/cycle 3 \/ 10/)).toBeInTheDocument()
    fireEvent.click(screen.getByTitle(/^Cycle 8:/))
    expect(screen.getByText(/cycle 8 \/ 10/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Play' })).toBeInTheDocument()   // paused
  })

  it('shows the fallback notice when the result came from the rules backend', () => {
    render(<Results result={makeResult({ model_backend: 'rules', model_version: 'rules-v0' })} onReset={() => {}} />)
    expect(screen.getByTestId('backend-notice')).toHaveTextContent(/threshold rules/)
  })

  it('calls onReset from "Upload another"', () => {
    const onReset = vi.fn()
    render(<Results result={makeResult()} onReset={onReset} />)
    fireEvent.click(screen.getByRole('button', { name: 'Upload another' }))
    expect(onReset).toHaveBeenCalled()
  })
})
