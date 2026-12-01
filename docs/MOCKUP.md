# ConverterIQ — application mock-up

> **Historical Milestone 2 design.** The wireframes, example values and planned features below describe the original prototype, not the current MS4 implementation. For the current architecture, model and verified functionality, see [DESIGN.md](DESIGN.md), [TESTING.md](TESTING.md) and [the project README](../README.md).

Target user: a field or plant engineer who has a recorded three-phase current
episode from a grid-connected converter and needs to know *whether* something is
wrong, *what*, and *what to check first*. One screen for input, one for the
answer, nothing to configure.

The wireframes below describe the three screens of the app. The working
skeleton that implements them lives in `frontend/` (React + Vite) and talks to
`backend/` (FastAPI). A historical Milestone 2 screen recording is at
https://share.vidyard.com/watch/jap2f6QwoaGXpmzMzUASwt.

## User flow

```
 Upload episode  ──►  Diagnosis + replay  ──►  Ask the assistant  ──►  Download report
 (.json / .csv)       verdict, confidence,      grounded explanation,     (planned, M4)
  or sample            per-cycle timeline        inspection order
```

Every interaction is one API call:

| Screen action | Request | Response used for |
|---|---|---|
| App loads | `GET /api/health`, `GET /api/model` | status dot in the top bar, model card |
| Drop a file / pick a sample | `POST /api/predict` (multipart) | verdict panel, metrics, timeline, waveform replay |
| Results screen mounts | `GET /api/rag/status` | show or hide the Assistant panel |
| "Explain this verdict" / follow-up question | `POST /api/rag/explain` | assistant answer + cited passages |
| Upload a photo of a scope | `POST /api/predict/image` | 501 until Milestone 4 |

## Screen 1 — Diagnose (upload)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ ◆ ConverterIQ  fault diagnosis        Diagnose | History | How it works  ● API│
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Diagnose a converter fault from its         ┌─ Try a sample episode ──────┐ │
│  current waveform                            │  episode_healthy.json       │ │
│  Drop a logger export; get a verdict,        │  episode_phase_c_open.json  │ │
│  a confidence and a cycle-by-cycle replay.   │  episode_unbalance.json     │ │
│                                              │  episode_harmonics.json     │ │
│  ┌ - - - - - - - - - - - - - - - - - - - ┐   ├─────────────────────────────┤ │
│  :            ⬆                          :   │ Model: rules-v0             │ │
│  :   Drop a recorded episode here        :   │ 8 classes · 20×3 @ 1 kHz    │ │
│  :   .json or .csv from the converter    :   └─────────────────────────────┘ │
│  :   logger, up to 50 MB                 :                                   │
│  :   [ Choose file ]  [ 📷 Photo (M4) ]  :                                   │
│  └ - - - - - - - - - - - - - - - - - - - ┘                                   │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

Design decisions: a single drop zone is the only required action; four sample
episodes let a reviewer try the app without any data; the model card shows
which classifier version produced the result, which matters once the CNN
replaces the rule-based stand-in.

## Screen 2 — Results

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ ◆ ConverterIQ                          Diagnose | History | How it works  ● │
├──────────────────────────────────────────────────────────────────────────────┤
│ 📄 episode_phase_c_open.json · 40 cycles · 20×3 @ 1 kHz      [Upload another]│
├───────────────────────────────────────────────────┬──────────────────────────┤
│ Three-phase grid current — instantaneous          │ ▌FAULT DETECTED          │
│ ┌───────────────────────────────────────────────┐ │ Phase C disconnection    │
│ │  ~A~   ~B~   ___C flat___   (dark scope,      │ │ Phase C current collapses│
│ │        4-cycle window, animated replay)       │ │ to zero; A and B carry   │
│ └───────────────────────────────────────────────┘ │ the load. First seen at  │
│ [Pause] ─────●──────────── cycle 15/40  0.5× 1× 3×│ cycle 9 of 40.           │
│ ┌────────┬────────┬────────┬──────────┬─────────┐ ├──────────────────────────┤
│ │RMS A   │RMS B   │RMS C   │Unbalance │Distort. │ │ Confidence        87%    │
│ │1512 A  │1498 A  │11 A    │49.3 %    │2.8 %    │ │ ████████████████░░░      │
│ └────────┴────────┴────────┴──────────┴─────────┘ │ High confidence on a     │
├───────────────────────────────────────────────────┤ known class.             │
│ Cycle-by-cycle                                    ├──────────────────────────┤
│ ■■■■■■■■▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │ Next most likely         │
│ (green = nominal, red = fault, click to jump)     │ Grid unbalance      2 %  │
├───────────────────────────────────────────────────┤ DC offset           1 %  │
│ Assistant                        21 passages idx. ├──────────────────────────┤
│ ┌───────────────────────────────────────────────┐ │ ● Signature matches the  │
│ │ Explain this verdict                          │ │   training distribution  │
│ │ A phase disconnection means ... [primer.txt]  │ ├──────────────────────────┤
│ │ The 41% unbalance supports ... [primer.txt]   │ │ [  Download report   ]   │
│ │ Inspect first: 1. confirm phase C RMS ...     │ │ [ Analyse another ep. ]  │
│ │ [Show 5 sources]        gemini-2.5-flash 4 s  │ │                          │
│ └───────────────────────────────────────────────┘ │ rules-v0 · 0.6 ms        │
│ (What should I inspect first?) (Sensor fault?)    │                          │
│ [ Ask about this diagnosis…              ] [Ask]  │                          │
└───────────────────────────────────────────────────┴──────────────────────────┘
```

Design decisions: the verdict sits in the right rail so it is visible without
scrolling; the waveform replay and per-cycle strip let the engineer verify the
verdict against the raw signal rather than trust a label; the Assistant panel
appears below the evidence, not above it, and every statement it makes carries a
citation to a document in the knowledge base. The panel hides itself when the
knowledge base is not loaded, so the app degrades to a plain classifier.

## Screen 3 — History and How it works

```
┌──────────────────────────────────────────────────────────────┐
│ Episode history                                              │
│ File                      Verdict                 Conf. When │
│ episode_phase_c_open.json [Phase C disconnection] 87%  12:04 │
│ episode_healthy.json      [Nominal operation]     94%  12:01 │
└──────────────────────────────────────────────────────────────┘
```

History is kept in browser memory for the session (persistent storage is a
Milestone 4 item). "How it works" is a four-step explainer: parse → features →
classify → explain.

## Implementation status as of Milestone 2

The following table preserves the original Milestone 2 implementation status and roadmap. Planned features are not claims of completed MS4 functionality.

| Element | Milestone 2 | Later |
|---|---|---|
| Upload, parsing, per-cycle features, replay | working | — |
| Classifier | rule-based stand-in behind the final API contract; trained CNN artifact committed under `ml/` | backend loads the committed CNN artifact at startup, no retraining (M3) |
| Assistant | working, grounded on a seed knowledge base | larger corpus, streaming answers (M3–M4) |
| Photo of a scope | button present, API returns 501 | image ingestion (M4) |
| Download report | button present | PDF export (M4) |
| History | in-memory | persisted per user (M4) |
