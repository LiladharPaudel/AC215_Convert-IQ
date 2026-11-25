import { render, screen } from '@testing-library/react'
import BackendNotice from './BackendNotice.jsx'

describe('BackendNotice', () => {
  it('renders nothing when the CNN is serving', () => {
    const { container } = render(<BackendNotice backend="cnn" version="cnn-k5" />)
    expect(container).toBeEmptyDOMElement()
  })
  it('renders nothing when the backend is unknown yet', () => {
    const { container } = render(<BackendNotice backend={undefined} />)
    expect(container).toBeEmptyDOMElement()
  })
  it('shows a visible, polite status when the rules fallback is active', () => {
    render(<BackendNotice backend="rules" version="rules-v0" where="result" />)
    const n = screen.getByRole('status')
    expect(n).toHaveTextContent(/Rule-based fallback active/)
    expect(n).toHaveTextContent(/This diagnosis came from the threshold rules/)
    expect(n).toHaveTextContent('rules-v0')
  })
})
