# Project memory

## Product intent & audience

- **HarmoniAI** — web-based "Smart Age-Adaptive Sound Equalizer" (Vite + React + TS + Tailwind + lucide-react).
- Academic demo project: client-side AI (Fuzzy Logic + Genetic Algorithm) must be functional and inspectable live ("Panel Algoritma AI (Mode Presentasi)" at page bottom for showing calculations to a lecturer).
- Target users: listeners aged 50+; secondary audience is students demonstrating the algorithms.
- All user-facing UI text in polite, clear **Bahasa Indonesia**.
- Key flows: age input → fuzzy calibration → play built-in generated music (or upload MP3/WAV) → large feedback buttons drive GA generations → "Sudah Pas & Nyaman (Puas)" locks result → Final Result Card (step 4).

## Brand personality & voice

- Warm, reassuring, respectful, non-intimidating; zero audio jargon on the main screen (technical terms only in the presentation panel and result explanations).
- Feedback buttons are large, plainly worded: "Suara / Vokal Kurang Jelas", "Terlalu Cempreng / Tajam", "Kurang Bass / Terlalu Tipis", "Suara Terlalu Mendem", "Sudah Pas & Nyaman (Puas)".

## Visual design & UX direction

- Age-50+-friendly: high contrast, body text ≥16–18px, generous spacing, large clearly labeled buttons.
- Clean primary interface; complexity hidden behind the collapsible presentation panel.
- Result card: HTML5 Canvas log-frequency chart (20Hz–20kHz, dB curve, age baseline, Sub-Bass/Bass/Vokal/Treble zones, dataset reference overlay) plus terminology explanations.
- History controls (Urungkan/Ulangi/Atur Ulang) auto-dim when unavailable — reusable pattern; same dimming used for export buttons while rendering.
- Presentation panel now includes a **"Kode Sumber (Dapat Disalin)"** section: per-file tabs (fuzzy, GA, benchmark, audio engine, chart, UI), "Salin File Ini" per tab, "Salin Semua File" button; source text served via Vite raw import module.

## Decisions, constraints & rationale

- Web Audio API only (`AudioContext`, `BiquadFilterNode` ×8 peaking bands at [32, 64, 250, 1k, 2k, 4k, 8k, 16k] Hz, `AnalyserNode`); built-in warm instrumental generator (sine/triangle oscillators, chord progression + melody loop).
- **Fuzzy Logic**: triangular/trapezoidal memberships — Muda (<35), Dewasa (30–55), Usia Lanjut (>48); centroid defuzzification → dB baseline; older ages get gentle 2k–8kHz clarity boost (presbycusis compensation), warm non-fatiguing bass. Kaggle audiogram dataset is the conceptual basis.
- **Genetic Algorithm**: chromosome = 8 floats (−12..+12 dB), population 6 seeded around fuzzy baseline; each feedback click runs selection → crossover → mutation, updates live filters, increments generation counter; "Puas" converges/locks best chromosome.
- Fitness mapping: clarity → 1k–4kHz; harshness → penalize 4k–16kHz; thin bass → boost 32–250Hz; muddiness → reduce ~250–500Hz.
- **Step 1 age input**: number input, range 15–120, clamped on blur/change; re-calibration clears history.
- **Step 3 history**: snapshot-based Undo/Redo; Reset returns to fuzzy baseline and empties history.
- **Step 4 benchmark**: per-band table (age-expected threshold dB HL, ideal compensation, actual AI output, difference, status), simple-language hearing classification (avg 2–16 kHz decline), dataset-decline vs AI-gain summary. Reference values interpolated for ages 20–80.
- **Step 4 exports**: full-length WAV download (whole uploaded file, or full ~2-minute render of internal music) for both EQ-processed and original versions; buttons disabled with "sedang memproses" message during rendering. PNG export of EQ graph via canvas remains.
- **Objective vs subjective explanation** in step 4: Objective — deterministic dB curve math, ±3 dB tolerance vs dataset reference, filter chain Q≈1.1, A/B verification via the two WAV files; Subjective — audiogram data is population-average, listener feedback is the primary fitness signal, compensation limited for comfort, result locks on satisfaction; closed with presentation-ready conclusion.
- Constraint honored: built-in stack + lucide-react only; `@/` path alias; zero TS errors, zero broken external assets.

## Open questions & assumptions

- Kaggle dataset referenced conceptually; membership boundaries and benchmark thresholds hand-defined/interpolated. Ages beyond 80 are extrapolated, accuracy unverified.
- Single-session use assumed (no persistence; history in-memory only).
- Full-track export for internal music is capped at ~2 minutes (generated loop length); arbitrary-length export not required.
- Whether the presentation panel needs lecturer-facing print/PDF output is undecided.