"""Deterministic synthetic stress cases in raw (cycle, time, phase) units."""
from itertools import combinations

import numpy as np


def stress_cases(test, scale):
    rng = np.random.default_rng(215)
    n, steps, _ = test.shape
    yield "original", test
    for size in (1, 2, 3):
        for phases in combinations(range(3), size):
            x = test.copy()
            x[:, :, phases] = 0
            yield "dropout_" + "".join("ABC"[k] for k in phases), x

    for k, phase in enumerate("ABC"):
        v = test[:, :, k]
        # Same noise, spike location and sign across severities for this phase.
        noise = rng.standard_normal(v.shape, dtype=np.float32)
        positions = rng.integers(0, steps, size=n)
        signs = rng.choice([-1, 1], size=n)
        for level in (0.25, 1.0):
            for sign in (-1, 1):
                x = test.copy()
                x[:, :, k] += sign * level * scale[k]
                yield f"offset_{phase}_{sign * level:+g}scale", x
            x = test.copy()
            x[:, :, k] += noise * level * scale[k]
            yield f"noise_{phase}_{level:g}scale", x
        for gain in (0.5, 1.5):
            x = test.copy()
            x[:, :, k] *= gain
            yield f"gain_{phase}_{gain:g}", x
        x = test.copy()
        x[:, :, k] = -v
        yield f"polarity_{phase}", x
        x = test.copy()
        x[:, :, k] = v[:, :1]
        yield f"stuck_first_{phase}", x
        for length in (2, 10):
            x = test.copy()
            x[:, 5:5+length, k] = 0
            yield f"partial_dropout_{phase}_{length}samples", x
        for cap in (1.0, 0.5):
            x = test.copy()
            x[:, :, k] = np.clip(v, -cap * scale[k], cap * scale[k])
            yield f"clip_{phase}_{cap:g}scale", x
        for magnitude in (1, 3):
            x = test.copy()
            x[np.arange(n), positions, k] += signs * magnitude * scale[k]
            yield f"single_spike_{phase}_{magnitude}scale", x
        x = test.copy()
        x[:, 1:, k] = v[:, :-1]
        yield f"lag_{phase}_one_sample", x

    for i, j in combinations(range(3), 2):
        x = test.copy()
        x[:, :, [i, j]] = test[:, :, [j, i]]
        yield f"swap_{'ABC'[i]}{'ABC'[j]}", x
    for gain in (0.5, 1.5):
        yield f"all_gain_{gain:g}", test * gain
    yield "all_dc_ramp", test + np.linspace(0, 1, steps, dtype=np.float32)[None, :, None] * scale
    yield "all_hold_alternate_samples", test[:, (np.arange(steps) // 2) * 2, :]
    phase = np.arange(3) * 2 * np.pi / 3
    angle = 2 * np.pi * np.arange(steps)[:, None] / steps + phase
    for order in (3, 5):
        for amplitude in (0.25, 1.0):
            wave = (amplitude * scale * np.sin(order * angle)).astype(np.float32)
            yield f"harmonic_{order}_{amplitude:g}scale", test + wave
    x = test.copy()
    x[:, :, 1] = 0
    x[:, :, 2] += scale[2] * 0.5
    yield "combined_B_dropout_C_offset", x
