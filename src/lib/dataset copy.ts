// Reference data derived from audiogram datasets for hearing-loss
// classification (Kaggle: audiogram data for hearing loss classification).
// Values are approximate median hearing thresholds (dB HL) per frequency
// for anchor ages, interpolated linearly. Used as the benchmark that the
// AI's final EQ output is compared against in the result card.

import { FREQ_BANDS, clampGain, type EqGains } from './eq';

type AnchorTable = Record<number, EqGains>;

// Median hearing threshold (dB HL) at the 8 EQ frequencies, by anchor age.
const ANCHOR_AGES = [20, 30, 40, 50, 60, 70, 80] as const;

const THRESHOLDS: AnchorTable = {
  20: [1, 1, 1, 1, 2, 3, 6, 12],
  30: [1, 1, 1, 1, 3, 5, 9, 16],
  40: [2, 2, 2, 2, 4, 8, 14, 24],
  50: [3, 3, 3, 3, 6, 12, 20, 34],
  60: [4, 4, 4, 5, 8, 16, 28, 46],
  70: [6, 6, 6, 7, 11, 21, 36, 58],
  80: [8, 8, 8, 9, 14, 26, 45, 70],
};

export interface DatasetReference {
  /** Expected median hearing threshold shift per band (dB HL). */
  thresholds: EqGains;
  /** Benchmark compensation the AI ideally applies per band (dB). */
  expectedCompensation: EqGains;
  /** Average expected threshold across 2k-16k (dB HL). */
  avgHighShift: number;
  /** Average applied EQ gain across 2k-16k (dB). */
  avgHighGain: number;
  /** Overall difference between AI output and benchmark (dB, + = stronger). */
  benchmarkDiff: number;
}

function lerp(x: number, x0: number, x1: number, y0: number, y1: number): number {
  if (x1 === x0) return y0;
  const t = (x - x0) / (x1 - x0);
  return y0 + t * (y1 - y0);
}

/** Fraction of the hearing loss the EQ tries to restore (gentle, not clinical). */
export const COMPENSATION_RATIO = 0.5;

/** Upper bound of the dataset interpolation for thresholds (dB HL anchor). */
const DATASET_MAX_AGE = 80;

/** Median hearing threshold (dB HL) at the 8 EQ bands for a given age. */
export function interpolateThresholds(age: number): EqGains {
  const a = Math.min(DATASET_MAX_AGE, Math.max(20, age));
  return FREQ_BANDS.map((_, i) => {
    let lo: number = ANCHOR_AGES[0];
    let hi: number = ANCHOR_AGES[ANCHOR_AGES.length - 1];
    for (let k = 0; k < ANCHOR_AGES.length - 1; k++) {
      if (a >= ANCHOR_AGES[k] && a <= ANCHOR_AGES[k + 1]) {
        lo = ANCHOR_AGES[k];
        hi = ANCHOR_AGES[k + 1];
        break;
      }
    }
    return lerp(a, lo, hi, THRESHOLDS[lo][i], THRESHOLDS[hi][i]);
  });
}

export function computeDatasetReference(age: number, gains: EqGains): DatasetReference {
  const thresholds = interpolateThresholds(age);

  const expectedCompensation = thresholds.map((t) => clampGain(t * COMPENSATION_RATIO));

  const highIdx = [4, 5, 6, 7]; // 2k, 4k, 8k, 16k
  const avg = (arr: number[]) =>
    highIdx.reduce((s, i) => s + arr[i], 0) / highIdx.length;

  const avgHighShift = avg(thresholds);
  const avgHighGain = avg(gains);

  return {
    thresholds,
    expectedCompensation,
    avgHighShift,
    avgHighGain,
    benchmarkDiff: avgHighGain - avg(expectedCompensation),
  };
}

export interface HearingClass {
  label: string;
  color: string;
  description: string;
}

/** Plain-language classification of the average high-frequency loss. */
export function classifyHearingLoss(avgHighShift: number): HearingClass {
  if (avgHighShift < 20) {
    return {
      label: 'Normal',
      color: 'text-emerald-800 bg-emerald-100',
      description:
        'Sesuai data audiogram, pendengaran frekuensi tinggi Anda berada pada kisaran normal untuk usia Anda.',
    };
  }
  if (avgHighShift < 40) {
    return {
      label: 'Penurunan Ringan',
      color: 'text-sky-800 bg-sky-100',
      description:
        'Sesuai data audiogram, terdapat penurunan ringan pada frekuensi tinggi yang umum terjadi pada usia Anda. AI memberi kompensasi lembut.',
    };
  }
  if (avgHighShift < 60) {
    return {
      label: 'Penurunan Sedang',
      color: 'text-amber-800 bg-amber-100',
      description:
        'Sesuai data audiogram, penurunan pendengaran frekuensi tinggi pada usia Anda tergolong sedang (pola presbycusis). Kompensasi AI lebih terasa.',
    };
  }
  return {
    label: 'Penurunan Berat',
    color: 'text-red-800 bg-red-100',
    description:
      'Sesuai data audiogram, usia Anda termasuk kelompok dengan penurunan pendengaran tinggi yang besar. AI memakai kompensasi maksimal yang masih nyaman.',
  };
}

/** Verdict of one band's AI output vs the dataset benchmark. */
export function verdictFor(diff: number): { label: string; className: string } {
  if (Math.abs(diff) <= 3) {
    return { label: 'Sesuai acuan', className: 'text-emerald-800' };
  }
  if (diff > 3) {
    return { label: 'Di atas acuan', className: 'text-amber-800' };
  }
  return { label: 'Di bawah acuan', className: 'text-sky-800' };
}
