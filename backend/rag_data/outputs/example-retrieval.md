# End-to-end retrieval example

- Date: 2026-10-18 04:25
- Collection: `recursive-split`
- Top-k: 5
- Generator: `gemini-2.5-flash`

## Classifier verdict

```json
{
  "label": "Phase C disconnection",
  "confidence": 0.96,
  "healthy": false,
  "alternatives": [
    {
      "label": "Grid unbalance",
      "probability": 0.02
    }
  ],
  "first_fault_cycle": 8,
  "n_cycles": 40,
  "mean_unbalance": 0.41,
  "mean_distortion": 0.03,
  "in_distribution": true
}
```

## Question

Explain this verdict to a field technician and list what to inspect first.

## Retrieved passages

**[1] sample_fault_primer.txt** (chunk 3, cosine distance 0.2269)

> . Unlike a short circuit, the condition does not trip overcurrent protection and the converter can run in this degraded state until a technician intervenes. Inspection order for a suspected phase disconnection: confirm which phase reads near-zero RMS, then check the line fuse and contactor pole for that phase with the converter de-energised

**[2] sample_fault_primer.txt** (chunk 1, cosine distance 0.2575)

> . Typical causes are a blown line fuse, a contactor pole that failed to close, a loose or corroded terminal, or an open-circuit fault in both switching devices of one inverter leg

**[3] sample_fault_primer.txt** (chunk 6, cosine distance 0.2672)

> . Unlike a disconnection, all three phases still carry current; the unbalance factor sits in the range of roughly 5 to 20 percent rather than approaching 100 percent. Causes are uneven single-phase loads on the feeder, a failed capacitor in a nearby power-factor-correction bank, or asymmetric line impedance after a conductor repair

**[4] sample_fault_primer.txt** (chunk 4, cosine distance 0.27)

> . Next, check terminal torque and look for discolouration at the AC terminals. If the external path is intact, test the gate-driver output and the collector-emitter path of both devices in the matching inverter leg

**[5] sample_fault_primer.txt** (chunk 2, cosine distance 0.2738)

> . The current in the lost phase collapses to zero while the other two phases continue to carry the load, so the RMS of the affected phase drops below a few percent of nominal and the measured unbalance rises sharply, often above 30 percent

## Generated answer

A "Phase C disconnection" means that the electrical connection for phase C to the converter has been lost. This can be caused by a blown line fuse, a contactor pole failing to close, a loose or corroded terminal, or an open-circuit fault within the inverter leg's switching devices [sample_fault_primer.txt]. Unlike a short circuit, this condition typically does not trip overcurrent protection, allowing the converter to operate in a degraded state [sample_fault_primer.txt].

The measured features strongly support this verdict. The high confidence (0.96) for "Phase C disconnection" is consistent with the `mean_unbalance` of 0.41 (41%). A phase disconnection causes the current in the affected phase to collapse to near zero, leading to a sharp rise in measured unbalance, often above 30 percent [sample_fault_primer.txt]. This distinguishes it from "Grid unbalance," where the unbalance factor is typically 5 to 20 percent and all three phases still carry current [sample_fault_primer.txt].

To inspect this fault, follow these steps:
1.  Confirm that Phase C reads near-zero RMS current [sample_fault_primer.txt].
2.  With the converter de-energized, check the line fuse and contactor pole for Phase C [sample_fault_primer.txt].
3.  Check terminal torque and look for discolouration at the AC terminals [sample_fault_primer.txt].
4.  If the external path is intact, test the gate-driver output and the collector-emitter path of both devices in the matching inverter leg [sample_fault_primer.txt].
