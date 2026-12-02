import { render, screen, fireEvent } from '@testing-library/react'
import History from './History.jsx'
import { makeResult, healthyResult } from '../test/fixtures.js'

describe('History', () => {
  it('shows an empty state when nothing has been analysed', () => {
    render(<History items={[]} onOpen={() => {}} />)
    expect(screen.getByText(/Nothing analysed yet/)).toBeInTheDocument()
  })
  it('lists entries with verdict pills and reopens one on click', () => {
    const onOpen = vi.fn()
    const items = [{ id: 1, at: '12:01', result: makeResult() }, { id: 2, at: '12:05', result: healthyResult() }]
    render(<History items={items} onOpen={onOpen} />)
    expect(screen.getByText('Grid Phase Disconnection')).toHaveClass('fault')
    expect(screen.getByText('Healthy / Normal Operation')).toHaveClass('healthy')
    fireEvent.click(screen.getAllByRole('button', { name: 'Open' })[1])
    expect(onOpen).toHaveBeenCalledWith(items[1].result)
  })
})
