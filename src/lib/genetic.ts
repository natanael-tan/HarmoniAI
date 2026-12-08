// Algorithm 2: Genetic algorithm for iterative preference tuning.
// Chromosome = 8 dB gains (one per band), population = 6, evolved each time
// the user gives feedback. Fitness Rewards / penalties are applied to the
// bands named by each feedback button, then selection (roulette),
// crossover (arithmetic), and mutation produce the next generation.

import {
  FREQ_BANDS,
  GAIN_MAX,
  GAIN_MIN,
  clampGain,
  cloneGains,
  type EqGains,
} from './eq';

export const POPULATION_SIZE = 6;
export const MUTATION_RATE = 0.35;
export const MUTATION_STRENGTH = 3.5; // dB sigma

export interface FeedbackOption {
  id: FeedbackId;
  label: string;
  help: string;
}

export type FeedbackId = 'unclear' | 'harsh' | 'thin' | 'muddy' | 'satisfied';

export const FEEDBACK_OPTIONS: FeedbackOption[] = [
  {
    id: 'unclear',
    label: 'Suara / Vokal Kurang Jelas',
    help: 'AI akan menaikkan area 1-4 kHz agar lirik lebih terdengar.',
  },
  {
    id: 'harsh',
    label: 'Terlalu Cempreng / Tajam',
    help: 'AI akan menurunkan area 4-16 kHz agar suara lebih lembut.',
  },
  {
    id: 'thin',
    label: 'Kurang Bass / Terlalu Tipis',
    help: 'AI akan menaikkan area 32-250 Hz agar musik lebih hangat.',
  },
  {
    id: 'muddy',
    label: 'Suara Terlalu Mendem',
    help: 'AI akan mengurangi area 250-500 Hz (sekitar 250 Hz) agar lebih terbuka.',
  },
  {
    id: 'satisfied',
    label: 'Sudah Pas & Nyaman (Puas)',
    help: 'AI akan mengunci hasil terbaik dan menyiapkan hasil akhir.',
  },
];

/** Bands touched and fitness direction of each feedback type. */
export function feedbackTargets(id: FeedbackId): { bands: number[]; sign: 1 | -1; weight: number } {
  switch (id) {
    case 'unclear':
      return { bands: [3, 4, 5], sign: 1, weight: 5 }; // 1k, 2k, 4k
    case 'harsh':
      return { bands: [5, 6, 7], sign: -1, weight: 5 }; // 4k, 8k, 16k
    case 'thin':
      return { bands: [0, 1, 2], sign: 1, weight: 5 }; // 32, 64, 250
    case 'muddy':
      return { bands: [2], sign: -1, weight: 5 }; // 250 Hz muddiness
    case 'satisfied':
      return { bands: [], sign: 1, weight: 0 };
  }
}

export interface Individual {
  gains: EqGains;
  fitness: number;
}

export interface GaState {
  population: Individual[];
  generation: number;
  best: EqGains;
  bestFitness: number;
  history: { generation: number; bestFitness: number; avgFitness: number; gains: EqGains }[];
  log: GaLogEntry[];
}

export interface GaLogEntry {
  generation: number;
  feedback: FeedbackId | 'init';
  message: string;
}

/** Gaussian random via Box-Muller. */
function gauss(): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function clampChromosome(g: EqGains): EqGains {
  return g.map(clampGain);
}

/** Population seeded around the fuzzy baseline (small random spread). */
export function initPopulation(baseline: EqGains): Individual[] {
  const pop: Individual[] = [];
  for (let i = 0; i < POPULATION_SIZE; i++) {
    const gains = clampChromosome(
      baseline.map((g) => g + gauss() * 1.2)
    );
    pop.push({ gains, fitness: 0 });
  }
  return pop;
}

export function createGaState(baseline: EqGains): GaState {
  const population = initPopulation(baseline);
  return {
    population,
    generation: 0,
    best: cloneGains(baseline),
    bestFitness: 0,
    history: [],
    log: [
      {
        generation: 0,
        feedback: 'init',
        message: `Populasi awal (${POPULATION_SIZE} kromosom) dibuat di sekitar garis dasar Logika Fuzzy.`,
      },
    ],
  };
}

/**
 * One feedback click = one generation. Fitness is built from the feedback
 * profile, then Selection -> Crossover -> Mutation runs on the population.
 * Returns the new state plus the chosen feedback label for logging.
 */
export function evolve(
  state: GaState,
  feedback: FeedbackId,
  baseline: EqGains
): GaState {
  const target = feedbackTargets(feedback);

  // --- Fitness evaluation -------------------------------------------------
  const scored: Individual[] = state.population.map((ind) => {
    let fitness = 0;
    // Similarity to fuzzy baseline keeps the curve sensible.
    const dist = ind.gains.reduce(
      (s, g, i) => s + Math.abs(g - baseline[i]),
      0
    );
    fitness -= dist * 0.25;
    if (feedback !== 'satisfied') {
      for (const b of target.bands) {
        fitness += target.sign * ind.gains[b] * target.weight;
        // Peaks beyond ±9 dB are discouraged.
        if (Math.abs(ind.gains[b]) > 9) fitness -= 3;
      }
    }
    return { gains: ind.gains, fitness };
  });

  scored.sort((a, b) => b.fitness - a.fitness);
  const best = scored[0];
  const avg = scored.reduce((s, i) => s + i.fitness, 0) / scored.length;

  if (feedback === 'satisfied') {
    // Converge: lock current best, no evolution.
    return {
      ...state,
      best: cloneGains(best.gains),
      bestFitness: best.fitness,
      population: scored,
      log: [
        ...state.log,
        {
          generation: state.generation,
          feedback,
          message:
            'Pengguna puas: kromosom terbaik dikunci sebagai hasil akhir (konvergensi).',
        },
      ],
    };
  }

  // --- Selection (elitism + roulette) -------------------------------------
  const minFit = Math.min(...scored.map((i) => i.fitness));
  const total = scored.reduce((s, i) => s + (i.fitness - minFit + 1), 0);
  const roulette = (): Individual => {
    let r = Math.random() * total;
    for (const ind of scored) {
      r -= ind.fitness - minFit + 1;
      if (r <= 0) return ind;
    }
    return scored[scored.length - 1];
  };

  const nextGen: Individual[] = [{ gains: cloneGains(best.gains), fitness: best.fitness }]; // elitism
  while (nextGen.length < POPULATION_SIZE) {
    const p1 = roulette();
    const p2 = roulette();
    // --- Crossover (arithmetic blend) -------------------------------------
    const alpha = 0.35 + Math.random() * 0.3;
    const child = p1.gains.map((g, i) => alpha * g + (1 - alpha) * p2.gains[i]);
    // --- Mutation ----------------------------------------------------------
    const mutated = child.map((g) =>
      Math.random() < MUTATION_RATE ? g + gauss() * MUTATION_STRENGTH : g
    );
    nextGen.push({ gains: clampChromosome(mutated), fitness: 0 });
  }

  const generation = state.generation + 1;
  const feedbackLabel =
    FEEDBACK_OPTIONS.find((f) => f.id === feedback)?.label ?? feedback;
  const bandDesc = target.bands
    .map((b) => `${FREQ_BANDS[b]} Hz`)
    .join(', ');

  return {
    population: nextGen,
    generation,
    best: cloneGains(best.gains),
    bestFitness: best.fitness,
    history: [
      ...state.history,
      {
        generation,
        bestFitness: best.fitness,
        avgFitness: avg,
        gains: cloneGains(best.gains),
      },
    ],
    log: [
      ...state.log,
      {
        generation,
        feedback,
        message: `Generasi ${generation}: masukan "${feedbackLabel}" dipakai sebagai fungsi kebugaran (band: ${bandDesc || '-'}). Seleksi, persilangan, dan mutasi menghasilkan populasi baru.`,
      },
    ],
  };
}

/** Chromosome currently driving the audio (evolving best, or locked best). */
export function currentBestGains(state: GaState): EqGains {
  return cloneGains(state.best);
}

export { GAIN_MIN, GAIN_MAX };
