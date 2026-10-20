# End-to-end retrieval example

- Date: 2026-10-20 05:44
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

**[1] sample_fault_primer.txt** (chunk 3, cosine distance 0.2294)

> Unlike a short circuit, the condition does not trip overcurrent protection and the converter can run in this degraded state until a technician intervenes. Inspection order for a suspected phase disconnection: confirm which phase reads near-zero RMS, then check the line fuse and contactor pole for that phase with the converter de-energised.

**[2] sample_fault_primer.txt** (chunk 1, cosine distance 0.2615)

> Typical causes are a blown line fuse, a contactor pole that failed to close, a loose or corroded terminal, or an open-circuit fault in both switching devices of one inverter leg.

**[3] sample_fault_primer.txt** (chunk 6, cosine distance 0.2669)

> Unlike a disconnection, all three phases still carry current; the unbalance factor sits in the range of roughly 5 to 20 percent rather than approaching 100 percent. Causes are uneven single-phase loads on the feeder, a failed capacitor in a nearby power-factor-correction bank, or asymmetric line impedance after a conductor repair.

**[4] sample_fault_primer.txt** (chunk 2, cosine distance 0.2744)

> The current in the lost phase collapses to zero while the other two phases continue to carry the load, so the RMS of the affected phase drops below a few percent of nominal and the measured unbalance rises sharply, often above 30 percent.

**[5] sample_fault_primer.txt** (chunk 4, cosine distance 0.2745)

> Next, check terminal torque and look for discolouration at the AC terminals. If the external path is intact, test the gate-driver output and the collector-emitter path of both devices in the matching inverter leg.

## Generated answer

This verdict indicates a Phase C disconnection. This fault occurs when the electrical connection to one of the three phases of the power converter is lost. Common causes include a blown line fuse, a contactor pole failing to close, a loose or corroded terminal, or an open-circuit fault in both switching devices of one inverter leg [sample_fault_primer.txt]. Unlike a short circuit, this condition typically does not trip overcurrent protection, allowing the converter to operate in a degraded state [sample_fault_primer.txt].

The classifier's high confidence (0.96) in "Phase C disconnection" is strongly supported by the measured features. In a phase disconnection, the current in the affected phase collapses to near zero, while the other two phases continue to carry the load [sample_fault_primer.txt]. This leads to a sharp rise in measured unbalance, often above 30 percent [sample_fault_primer.txt]. Your recording shows a mean unbalance of 0.41 (41%), which aligns with this characteristic. The alternative, "Grid unbalance," typically has an unbalance factor between 5 and 20 percent, and all three phases still carry current [sample_fault_primer.txt], which is inconsistent with the high unbalance observed here.

For inspection, first confirm that Phase C reads near-zero RMS current. Then, with the converter de-energised, check the line fuse and the contactor pole for Phase C [sample_fault_primer.txt]. Next, inspect the terminal torque and look for any discolouration at the AC terminals. If the external path is intact, proceed to test the gate-driver output and the collector-emitter path of both devices in the matching inverter leg [sample_fault_primer.txt].
