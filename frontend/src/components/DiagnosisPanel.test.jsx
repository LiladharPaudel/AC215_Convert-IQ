import { render, screen, fireEvent } from '@testing-library/react'
import DiagnosisPanel from './DiagnosisPanel.jsx'
import { makeResult, healthyResult } from '../test/fixtures.js'

describe('DiagnosisPanel', () => {
  it('shows a fault verdict with confidence, first fault cycle and alternatives', () => {
    render(<DiagnosisPanel result={makeResult()} onReset={() => {}} />)
    expect(screen.getByText('Fault detected')).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 2, name: 'Grid Phase Disconnection' })).toBeInTheDocument()
    expect(screen.getByText('96%')).toBeInTheDocument()
    expect(screen.getByText(/First seen at cycle/)).toHaveTextContent('7')   // 0-based 6 → shown as 7
    expect(screen.getByText('Grid Disturbance')).toBeInTheDocument()
    expect(screen.getByText(/High confidence/)).toBeInTheDocument()
  })

  it('shows a healthy verdict without a first-fault line and with a moderate-confidence hint', () => {
    const r = healthyResult(); r.verdict.confidence = 0.75
    render(<DiagnosisPanel result={r} onReset={() => {}} />)
    expect(screen.getByText('Healthy')).toBeInTheDocument()
    expect(screen.queryByText(/First seen at cycle/)).not.toBeInTheDocument()
    expect(screen.getByText(/Moderate confidence/)).toBeInTheDocument()
  })

  it('warns when the episode is out of distribution', () => {
    render(<DiagnosisPanel result={makeResult({ in_distribution: false })} onReset={() => {}} />)
    expect(screen.getByText(/outside the training distribution/)).toBeInTheDocument()
  })

  it('calls onReset from the "Analyse another episode" button and builds a CSV report', () => {
    const onReset = vi.fn()
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    render(<DiagnosisPanel result={makeResult()} onReset={onReset} />)
    fireEvent.click(screen.getByRole('button', { name: 'Analyse another episode' }))
    expect(onReset).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: 'Download report' }))
    expect(click).toHaveBeenCalledTimes(1)
    expect(URL.createObjectURL).toHaveBeenCalled()
  })
})
