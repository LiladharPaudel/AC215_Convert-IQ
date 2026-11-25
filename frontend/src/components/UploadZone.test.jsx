import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import UploadZone from './UploadZone.jsx'
import { modelCard } from '../test/fixtures.js'

const base = { onFile: vi.fn(), onImage: vi.fn(), busy: false, error: '', notice: '', model: null }

describe('UploadZone', () => {
  it('shows the idle drop zone and the eight real sample buttons', () => {
    render(<UploadZone {...base} />)
    expect(screen.getByText('Drop a recorded episode here')).toBeInTheDocument()
    expect(screen.getAllByRole('button').filter((b) => /cycles$/.test(b.textContent))).toHaveLength(8)
  })

  it('shows a loading state and disables inputs while busy', () => {
    render(<UploadZone {...base} busy />)
    expect(screen.getByText('Analysing episode')).toBeInTheDocument()
    expect(screen.getByLabelText('Choose an episode file')).toBeDisabled()
    expect(screen.getByRole('button', { name: /Healthy/ })).toBeDisabled()
  })

  it('renders an error as an alert and a notice as plain text', () => {
    render(<UploadZone {...base} error="Expected 60 values per record" notice="Photo upload arrives in M4" />)
    expect(screen.getByRole('alert')).toHaveTextContent('Expected 60 values per record')
    expect(screen.getByText('Photo upload arrives in M4')).toBeInTheDocument()
  })

  it('routes a chosen data file to onFile and a dropped image to onImage', () => {
    const onFile = vi.fn(), onImage = vi.fn()
    render(<UploadZone {...base} onFile={onFile} onImage={onImage} />)
    const data = new File(['[]'], 'ep.json', { type: 'application/json' })
    fireEvent.change(screen.getByLabelText('Choose an episode file'), { target: { files: [data] } })
    expect(onFile).toHaveBeenCalledWith(data)
    const img = new File(['x'], 'scope.png', { type: 'image/png' })
    fireEvent.drop(screen.getByText('Drop a recorded episode here').closest('.dropzone'), { dataTransfer: { files: [img] } })
    expect(onImage).toHaveBeenCalledWith(img)
  })

  it('fetches a sample episode and hands it to onFile as a JSON File', async () => {
    const onFile = vi.fn()
    vi.stubGlobal('fetch', vi.fn(async () => ({ blob: async () => new Blob(['[]'], { type: 'application/json' }) })))
    render(<UploadZone {...base} onFile={onFile} />)
    fireEvent.click(screen.getByRole('button', { name: /Grid Phase Disconnection/ }))
    await waitFor(() => expect(onFile).toHaveBeenCalledTimes(1))
    expect(fetch).toHaveBeenCalledWith('/samples/episode_grid_phase_disconnection.json')
    expect(onFile.mock.calls[0][0].name).toBe('episode_grid_phase_disconnection.json')
  })

  it('shows the model card when the model is known', () => {
    render(<UploadZone {...base} model={modelCard} />)
    expect(screen.getByText(/20 × 3/)).toBeInTheDocument()
    expect(screen.getByText(/8 classes/)).toBeInTheDocument()
  })
})
