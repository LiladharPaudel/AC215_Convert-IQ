import '@testing-library/jest-dom/vitest'
import { afterEach, vi } from 'vitest'
import { cleanup } from '@testing-library/react'

// jsdom has no canvas; WaveformScope only needs a drawing context that accepts calls.
const ctx = new Proxy({}, { get: (_t, prop) => (prop === 'measureText' ? () => ({ width: 10 }) : vi.fn()) })
HTMLCanvasElement.prototype.getContext = () => ctx
Element.prototype.scrollIntoView = vi.fn()
if (!window.URL.createObjectURL) window.URL.createObjectURL = vi.fn(() => 'blob:mock')
if (!window.URL.revokeObjectURL) window.URL.revokeObjectURL = vi.fn()

afterEach(() => { cleanup(); vi.restoreAllMocks() })
