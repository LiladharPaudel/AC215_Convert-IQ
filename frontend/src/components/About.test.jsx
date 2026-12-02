import { render, screen } from '@testing-library/react'
import About from './About.jsx'
import { modelCard } from '../test/fixtures.js'

describe('About', () => {
  it('renders the five pipeline steps and the current model', () => {
    render(<About model={modelCard} />)
    expect(screen.getAllByRole('listitem')).toHaveLength(5)
    expect(screen.getByText(/8 classes/)).toBeInTheDocument()
    expect(screen.getByText('cnn-k5-a040-T1.14-582389c0')).toBeInTheDocument()
  })
  it('degrades gracefully before the model card has loaded', () => {
    render(<About model={null} />)
    expect(screen.getByText(/loading…/)).toBeInTheDocument()
  })
})
