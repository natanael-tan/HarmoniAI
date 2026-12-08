// Algorithm 1: Fuzzy logic (Mamdani, centroid defuzzification) that turns the
// user's age into a baseline EQ curve. Triangular/trapezoidal membership
// functions for Muda / Dewasa / Usia Lanjut, with rules informed by
// age-related hearing-loss audiogram data (presbycusis: high-frequency
// thresholds rise with age while low frequencies stay comparatively strong).

import { FREQ_BANDS, clampGains, type EqGains } from './eq';

export const AGE_MIN = 15;
export const AGE_MAX = 120;

/** Degree of membership for one fuzzy set. */
export interface Membership {
  label: string;
  mu: number;
}

/** Triangular membership: peak at b, zero at a and c. */
export function triangle(x: number, a: number, b: number, c: number): number {
  if (x <= a || x >= c) return 0;
  if (x === b) return 1;
  if (x < b) return (x - a) / (b - a);
  return (c - x) / (c - b);
}

/** Trapezoidal membership: full between b and c, ramping from a and to d. */
export function trapezoid(x: number, a: number, b: number, c: number, d: number): number {
  if (x < a || x > d) return 0;
  if (x >= b && x <= c) return 1;
  if (x < b) return (x - a) / (b - a);
  return (d - x) / (d - c);
}

/**
 * Membership functions (usia 15-120):
 *  - Muda        : penuh di bawah 30, memudar hingga 40
 *  - Dewasa      : trapesium 30-40 sampai 48-58
 *  - Usia Lanjut : mulai 48, penuh dari 60
 */
export function fuzzifyAge(age: number): Membership[] {
  const x = Math.min(AGE_MAX, Math.max(AGE_MIN, age));
  return [
    { label: 'Muda', mu: trapezoid(x, AGE_MIN, AGE_MIN, 30, 40) },
    { label: 'Dewasa', mu: trapezoid(x, 30, 40, 48, 58) },
    { label: 'Usia Lanjut (50+)', mu: trapezoid(x, 48, 60, AGE_MAX, AGE_MAX) },
  ];
}

/**
 * Consequent sets per band: the linguistic "output" each rule recommends.
 * Values are centroid positions of the output membership functions (dB).
 * Output sets: Rendah (-6), Sedang (0), Tinggi (+6), SangatTinggi (+9).
 */
const OUTPUT_CENTROIDS = { Rendah: -6, Sedang: 0, Tinggi: 6, SangatTinggi: 9 } as const;

interface BandRule {
  bandIndex: number;
  // antecedent label -> consequent output-set name
  rules: Record<string, keyof typeof OUTPUT_CENTROIDS>;
}

/**
 * Rule base per frequency band. Based on presbycusis audiogram data:
 * high frequencies (2-16 kHz) lose sensitivity with age, low frequencies
 * stay strong, so the Usia Lanjut rules gently lift the highs and keep
 * the bass warm-but-restrained to avoid fatigue.
 */
const RULES: BandRule[] = [
  { bandIndex: 0, rules: { Muda: 'Sedang', Dewasa: 'Sedang', 'Usia Lanjut (50+)': 'Rendah' } }, // 32 Hz
  { bandIndex: 1, rules: { Muda: 'Tinggi', Dewasa: 'Sedang', 'Usia Lanjut (50+)': 'Rendah' } }, // 64 Hz
  { bandIndex: 2, rules: { Muda: 'Tinggi', Dewasa: 'Sedang', 'Usia Lanjut (50+)': 'Rendah' } }, // 250 Hz
  { bandIndex: 3, rules: { Muda: 'Sedang', Dewasa: 'Sedang', 'Usia Lanjut (50+)': 'Sedang' } }, // 1 kHz
  { bandIndex: 4, rules: { Muda: 'Rendah', Dewasa: 'Sedang', 'Usia Lanjut (50+)': 'Tinggi' } }, // 2 kHz
  { bandIndex: 5, rules: { Muda: 'Rendah', Dewasa: 'Sedang', 'Usia Lanjut (50+)': 'Tinggi' } }, // 4 kHz
  { bandIndex: 6, rules: { Muda: 'Rendah', Dewasa: 'Sedang', 'Usia Lanjut (50+)': 'SangatTinggi' } }, // 8 kHz
  { bandIndex: 7, rules: { Muda: 'Rendah', Dewasa: 'Sedang', 'Usia Lanjut (50+)': 'SangatTinggi' } }, // 16 kHz
];

export interface BandFuzzyDetail {
  freq: number;
  muMuda: number;
  muDewasa: number;
  muLanjut: number;
  fired: number[]; // clipped consequent centroids
  centroid: number; // final defuzzified gain (dB)
}

export interface FuzzyResult {
  gains: EqGains;
  memberships: Membership[];
  bandDetails: BandFuzzyDetail[];
}

/**
 * Per band: Sugeno-style weighted average of clipped rule outputs
 * (centroid defuzzification over singleton output sets).
 */
export function computeFuzzyBaseline(age: number): FuzzyResult {
  const memberships = fuzzifyAge(age);
  const muM = memberships[0].mu;
  const muD = memberships[1].mu;
  const muL = memberships[2].mu;

  const bandDetails: BandFuzzyDetail[] = [];
  const gains: EqGains = FREQ_BANDS.map((freq, i) => {
    const rule = RULES[i];
    const fired = [
      Math.min(muM, OUTPUT_CENTROIDS[rule.rules.Muda]),
      Math.min(muD, OUTPUT_CENTROIDS[rule.rules.Dewasa]),
      Math.min(muL, OUTPUT_CENTROIDS[rule.rules['Usia Lanjut (50+)']]),
    ];
    const weights = [muM, muD, muL];
    const num = fired.reduce((s, v, j) => s + v * weights[j], 0);
    const den = weights.reduce((s, w) => s + w, 0) || 1;
    const centroid = num / den;
    bandDetails.push({
      freq,
      muMuda: muM,
      muDewasa: muD,
      muLanjut: muL,
      fired,
      centroid,
    });
    return centroid;
  });

  return { gains: clampGains(gains), memberships, bandDetails };
}
