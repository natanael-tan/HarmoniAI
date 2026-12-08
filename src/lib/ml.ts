// Algorithm 3: Machine Learning - a small neural network (MLP) trained from
// scratch in pure TypeScript (no ML library). It learns the mapping
//
//     usia (1 input)  ->  ambang pendengaran 8 band (8 output, dB HL)
//
// from an audiogram dataset, using forward pass, backpropagation, the Adam
// optimizer and a mean-squared-error loss, over many epochs with a
// train / validation / test split. The trained model then predicts the
// starting EQ curve (baseline) that the genetic algorithm fine-tunes.

import { clampGain, type EqGains } from './eq';
import { COMPENSATION_RATIO, interpolateThresholds } from './dataset';

// ---------------------------------------------------------------------------
// Dataset
// ---------------------------------------------------------------------------

export interface Sample {
  age: number;
  /** Hearing threshold (dB HL) at the 8 EQ bands. */
  thresholds: number[];
}

export type DatasetSource = 'synthetic' | 'csv';

const N_BANDS = 8;
const TRAIN_AGE_MIN = 20;
const TRAIN_AGE_MAX = 85;
const TARGET_SCALE = 70; // dB HL, used to normalise outputs to ~[0, 1]

/** Small, fast, seedable PRNG so every training run is reproducible. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/**
 * Builds a training set of individual audiograms. Each person is drawn around
 * the age-median table in dataset.ts with (a) an individual susceptibility
 * factor (some people lose hearing faster than others) and (b) measurement
 * noise. This is synthetic data; upload a real CSV to train on real audiograms.
 */
export function generateSyntheticDataset(n: number, seed: number): Sample[] {
  const rng = mulberry32(seed);
  const out: Sample[] = [];
  for (let i = 0; i < n; i++) {
    const age = TRAIN_AGE_MIN + rng() * (TRAIN_AGE_MAX - TRAIN_AGE_MIN);
    const median = interpolateThresholds(age);
    const susceptibility = 1 + gaussian(rng) * 0.18;
    const thresholds = median.map((m, b) => {
      // High bands are affected more by the individual factor.
      const f = 1 + (susceptibility - 1) * (b / (N_BANDS - 1) + 0.3);
      return Math.max(0, m * f + gaussian(rng) * 1.5);
    });
    out.push({ age, thresholds });
  }
  return out;
}

/**
 * Parses a CSV of audiograms. Each row: age, then 8 thresholds in dB HL for
 * 32, 64, 250, 1k, 2k, 4k, 8k, 16k Hz. A non-numeric header row is skipped.
 */
export function parseAudiogramCsv(text: string): Sample[] {
  const samples: Sample[] = [];
  for (const line of text.split(/\r?\n/)) {
    const cells = line.split(/[,;\t]/).map((c) => c.trim());
    if (cells.length < 1 + N_BANDS) continue;
    const nums = cells.slice(0, 1 + N_BANDS).map(Number);
    if (nums.some((v) => !Number.isFinite(v))) continue; // header / bad row
    const [age, ...thr] = nums;
    if (age < 5 || age > 120) continue;
    samples.push({
      age,
      thresholds: thr.map((v) => Math.min(120, Math.max(-10, v))),
    });
  }
  if (samples.length < 30) {
    throw new Error(
      `CSV hanya berisi ${samples.length} baris valid. Dibutuhkan minimal 30 baris dengan format: umur, lalu 8 nilai ambang (dB HL) untuk 32, 64, 250, 1k, 2k, 4k, 8k, 16k Hz.`
    );
  }
  return samples;
}

export interface DataSplit {
  train: Sample[];
  val: Sample[];
  test: Sample[];
}

export function splitDataset(data: Sample[], seed: number): DataSplit {
  const rng = mulberry32(seed ^ 0x9e3779b9);
  const idx = data.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  const nTest = Math.max(1, Math.round(data.length * 0.15));
  const nVal = Math.max(1, Math.round(data.length * 0.15));
  const pick = (from: number, to: number) => idx.slice(from, to).map((i) => data[i]);
  return {
    test: pick(0, nTest),
    val: pick(nTest, nTest + nVal),
    train: pick(nTest + nVal, data.length),
  };
}

// ---------------------------------------------------------------------------
// Neural network
// ---------------------------------------------------------------------------

interface Layer {
  /** weights[out][in] */
  w: number[][];
  b: number[];
}

export interface Network {
  layers: Layer[];
}

export interface TrainConfig {
  epochs: number;
  learningRate: number;
  hiddenUnits: number;
  batchSize: number;
  seed: number;
}

export const DEFAULT_CONFIG: TrainConfig = {
  epochs: 150,
  learningRate: 0.01,
  hiddenUnits: 16,
  batchSize: 32,
  seed: 42,
};

function normaliseAge(age: number): number {
  const a = Math.min(TRAIN_AGE_MAX, Math.max(TRAIN_AGE_MIN, age));
  return (a - 50) / 30;
}

function createNetwork(hidden: number, rng: () => number): Network {
  const sizes = [1, hidden, hidden, N_BANDS];
  const layers: Layer[] = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    const nIn = sizes[l];
    const nOut = sizes[l + 1];
    const limit = Math.sqrt(6 / (nIn + nOut)); // Xavier / Glorot uniform
    layers.push({
      w: Array.from({ length: nOut }, () =>
        Array.from({ length: nIn }, () => (rng() * 2 - 1) * limit)
      ),
      b: new Array(nOut).fill(0),
    });
  }
  return { layers };
}

function cloneNetwork(net: Network): Network {
  return {
    layers: net.layers.map((L) => ({ w: L.w.map((r) => r.slice()), b: L.b.slice() })),
  };
}

/** Forward pass. Returns the activation of every layer (index 0 = input). */
function forward(net: Network, x: number[]): number[][] {
  const acts: number[][] = [x];
  let cur = x;
  net.layers.forEach((L, li) => {
    const last = li === net.layers.length - 1;
    const next = L.w.map((row, o) => {
      let s = L.b[o];
      for (let i = 0; i < row.length; i++) s += row[i] * cur[i];
      return last ? s : Math.tanh(s); // hidden = tanh, output = linear
    });
    acts.push(next);
    cur = next;
  });
  return acts;
}

function predictNormalised(net: Network, age: number): number[] {
  const acts = forward(net, [normaliseAge(age)]);
  return acts[acts.length - 1];
}

export function predictThresholdsRaw(net: Network, age: number): number[] {
  return predictNormalised(net, age).map((v) => Math.max(0, v * TARGET_SCALE));
}

function evaluate(net: Network, data: Sample[]): { mse: number; maeDb: number } {
  if (data.length === 0) return { mse: 0, maeDb: 0 };
  let se = 0;
  let ae = 0;
  for (const s of data) {
    const out = predictNormalised(net, s.age);
    for (let b = 0; b < N_BANDS; b++) {
      const t = s.thresholds[b] / TARGET_SCALE;
      se += (out[b] - t) ** 2;
      ae += Math.abs(out[b] - t) * TARGET_SCALE;
    }
  }
  const n = data.length * N_BANDS;
  return { mse: se / n, maeDb: ae / n };
}

export interface EpochMetrics {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  valMaeDb: number;
}

/**
 * Mini-batch trainer: backpropagation + Adam. Call step() once per epoch so
 * the UI can render progress between epochs. Keeps the weights of the epoch
 * with the best validation loss (early-stopping checkpoint).
 */
export class Trainer {
  readonly config: TrainConfig;
  readonly split: DataSplit;
  history: EpochMetrics[] = [];

  private net: Network;
  private best: { net: Network; valLoss: number; epoch: number };
  private rng: () => number;
  private mW: number[][][];
  private vW: number[][][];
  private mB: number[][];
  private vB: number[][];
  private t = 0;

  constructor(data: Sample[], config: TrainConfig) {
    this.config = config;
    this.split = splitDataset(data, config.seed);
    this.rng = mulberry32(config.seed);
    this.net = createNetwork(config.hiddenUnits, this.rng);
    this.best = { net: cloneNetwork(this.net), valLoss: Infinity, epoch: 0 };
    this.mW = this.net.layers.map((L) => L.w.map((r) => r.map(() => 0)));
    this.vW = this.net.layers.map((L) => L.w.map((r) => r.map(() => 0)));
    this.mB = this.net.layers.map((L) => L.b.map(() => 0));
    this.vB = this.net.layers.map((L) => L.b.map(() => 0));
  }

  get done(): boolean {
    return this.history.length >= this.config.epochs;
  }

  get bestEpoch(): number {
    return this.best.epoch;
  }

  get bestNetwork(): Network {
    return cloneNetwork(this.best.net);
  }

  get testScores(): { mse: number; maeDb: number } {
    return evaluate(this.best.net, this.split.test);
  }

  /** Error of the naive "always predict the mean audiogram" model (test set). */
  get naiveTestMaeDb(): number {
    const train = this.split.train;
    const mean = new Array(N_BANDS).fill(0);
    for (const s of train) s.thresholds.forEach((v, b) => (mean[b] += v / train.length));
    let ae = 0;
    for (const s of this.split.test) {
      for (let b = 0; b < N_BANDS; b++) ae += Math.abs(s.thresholds[b] - mean[b]);
    }
    return ae / (this.split.test.length * N_BANDS);
  }

  step(): EpochMetrics {
    const { batchSize, learningRate } = this.config;
    const train = this.split.train;
    const order = train.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(this.rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }

    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const layers = this.net.layers;

    for (let start = 0; start < order.length; start += batchSize) {
      const batch = order.slice(start, start + batchSize);
      const gW = layers.map((L) => L.w.map((r) => r.map(() => 0)));
      const gB = layers.map((L) => L.b.map(() => 0));

      for (const si of batch) {
        const s = train[si];
        const acts = forward(this.net, [normaliseAge(s.age)]);
        const out = acts[acts.length - 1];
        // dLoss/dOut for MSE averaged over outputs and batch.
        let delta = out.map(
          (o, b) => (2 * (o - s.thresholds[b] / TARGET_SCALE)) / (N_BANDS * batch.length)
        );
        for (let l = layers.length - 1; l >= 0; l--) {
          const prev = acts[l];
          const L = layers[l];
          for (let o = 0; o < L.w.length; o++) {
            gB[l][o] += delta[o];
            for (let i = 0; i < prev.length; i++) gW[l][o][i] += delta[o] * prev[i];
          }
          if (l > 0) {
            const nextDelta = new Array(prev.length).fill(0);
            for (let i = 0; i < prev.length; i++) {
              let sum = 0;
              for (let o = 0; o < L.w.length; o++) sum += L.w[o][i] * delta[o];
              nextDelta[i] = sum * (1 - prev[i] * prev[i]); // tanh'
            }
            delta = nextDelta;
          }
        }
      }

      // Adam update
      this.t += 1;
      const c1 = 1 - beta1 ** this.t;
      const c2 = 1 - beta2 ** this.t;
      layers.forEach((L, l) => {
        for (let o = 0; o < L.w.length; o++) {
          for (let i = 0; i < L.w[o].length; i++) {
            const g = gW[l][o][i];
            this.mW[l][o][i] = beta1 * this.mW[l][o][i] + (1 - beta1) * g;
            this.vW[l][o][i] = beta2 * this.vW[l][o][i] + (1 - beta2) * g * g;
            L.w[o][i] -=
              (learningRate * (this.mW[l][o][i] / c1)) /
              (Math.sqrt(this.vW[l][o][i] / c2) + eps);
          }
          const g = gB[l][o];
          this.mB[l][o] = beta1 * this.mB[l][o] + (1 - beta1) * g;
          this.vB[l][o] = beta2 * this.vB[l][o] + (1 - beta2) * g * g;
          L.b[o] -=
            (learningRate * (this.mB[l][o] / c1)) /
            (Math.sqrt(this.vB[l][o] / c2) + eps);
        }
      });
    }

    const tr = evaluate(this.net, train);
    const va = evaluate(this.net, this.split.val);
    const epoch = this.history.length + 1;
    const m: EpochMetrics = {
      epoch,
      trainLoss: tr.mse,
      valLoss: va.mse,
      valMaeDb: va.maeDb,
    };
    this.history.push(m);
    if (va.mse < this.best.valLoss) {
      this.best = { net: cloneNetwork(this.net), valLoss: va.mse, epoch };
    }
    return m;
  }
}

// ---------------------------------------------------------------------------
// Trained model (what the app keeps and uses)
// ---------------------------------------------------------------------------

export interface TrainedModel {
  network: Network;
  config: TrainConfig;
  source: DatasetSource;
  datasetSize: number;
  bestEpoch: number;
  epochsRun: number;
  trainLoss: number;
  valLoss: number;
  testMaeDb: number;
  naiveTestMaeDb: number;
  history: EpochMetrics[];
  trainedAt: string;
}

export function finalizeModel(
  trainer: Trainer,
  source: DatasetSource,
  datasetSize: number
): TrainedModel {
  const last = trainer.history[trainer.history.length - 1];
  const best = trainer.history[trainer.bestEpoch - 1] ?? last;
  return {
    network: trainer.bestNetwork,
    config: trainer.config,
    source,
    datasetSize,
    bestEpoch: trainer.bestEpoch,
    epochsRun: trainer.history.length,
    trainLoss: best?.trainLoss ?? 0,
    valLoss: best?.valLoss ?? 0,
    testMaeDb: trainer.testScores.maeDb,
    naiveTestMaeDb: trainer.naiveTestMaeDb,
    history: trainer.history,
    trainedAt: new Date().toISOString(),
  };
}

/** Predicted hearing thresholds (dB HL, 8 bands) for an age. */
export function predictThresholds(model: TrainedModel, age: number): number[] {
  return predictThresholdsRaw(model.network, age);
}

/** EQ baseline (dB per band) predicted by the model for an age. */
export function predictEqGains(model: TrainedModel, age: number): EqGains {
  return predictThresholds(model, age).map((t) => clampGain(t * COMPENSATION_RATIO));
}

// --- Persistence (best effort; storage may be unavailable) ------------------

const STORAGE_KEY = 'harmoniai.model.v1';

export function saveModel(model: TrainedModel): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(model));
  } catch {
    /* storage unavailable: model simply lives for this session */
  }
}

export function loadModel(): TrainedModel | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const m = JSON.parse(raw) as TrainedModel;
    if (!m?.network?.layers?.length || !m.config) return null;
    return m;
  } catch {
    return null;
  }
}

export function clearModel(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    /* ignore */
  }
}
