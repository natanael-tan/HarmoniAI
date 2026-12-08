// UI for Algorithm 3: train the neural network live in the browser, watch the
// loss curves, inspect the result and (optionally) train on a CSV dataset.

import { useCallback, useEffect, useRef, useState } from 'react';
import { BrainCircuit, FileSpreadsheet, Play, Square, Trash2 } from 'lucide-react';
import {
  DEFAULT_CONFIG,
  Trainer,
  finalizeModel,
  generateSyntheticDataset,
  parseAudiogramCsv,
  predictThresholds,
  type DatasetSource,
  type EpochMetrics,
  type Sample,
  type TrainConfig,
  type TrainedModel,
} from '@/lib/ml';

interface Props {
  model: TrainedModel | null;
  age: number;
  onTrained: (model: TrainedModel) => void;
  onClear: () => void;
}

const SYNTH_SIZE = 800;

export default function TrainingPanel({ model, age, onTrained, onClear }: Props) {
  const [epochs, setEpochs] = useState(DEFAULT_CONFIG.epochs);
  const [hidden, setHidden] = useState(DEFAULT_CONFIG.hiddenUnits);
  const [lr, setLr] = useState(DEFAULT_CONFIG.learningRate);
  const [csv, setCsv] = useState<{ name: string; samples: Sample[] } | null>(null);
  const [training, setTraining] = useState(false);
  const [history, setHistory] = useState<EpochMetrics[]>([]);
  const [err, setErr] = useState('');
  const stopRef = useRef(false);
  const timerRef = useRef<number | null>(null);

  useEffect(
    () => () => {
      stopRef.current = true;
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    },
    []
  );

  const handleCsv = useCallback(async (file: File) => {
    setErr('');
    try {
      const samples = parseAudiogramCsv(await file.text());
      setCsv({ name: file.name, samples });
    } catch (e) {
      setCsv(null);
      setErr(e instanceof Error ? e.message : 'CSV tidak dapat dibaca.');
    }
  }, []);

  const startTraining = useCallback(() => {
    setErr('');
    const config: TrainConfig = {
      ...DEFAULT_CONFIG,
      epochs,
      hiddenUnits: hidden,
      learningRate: lr,
    };
    const source: DatasetSource = csv ? 'csv' : 'synthetic';
    const data = csv ? csv.samples : generateSyntheticDataset(SYNTH_SIZE, config.seed);
    const trainer = new Trainer(data, config);
    stopRef.current = false;
    setTraining(true);
    setHistory([]);

    const finish = () => {
      setTraining(false);
      if (trainer.history.length === 0) return;
      onTrained(finalizeModel(trainer, source, data.length));
    };

    // Run epochs in short slices so the page stays responsive.
    const tick = () => {
      if (stopRef.current) return finish();
      const t0 = performance.now();
      while (!trainer.done && performance.now() - t0 < 14) trainer.step();
      setHistory(trainer.history.slice());
      if (trainer.done) return finish();
      timerRef.current = window.setTimeout(tick, 0);
    };
    tick();
  }, [csv, epochs, hidden, lr, onTrained]);

  const stopTraining = () => {
    stopRef.current = true;
  };

  const shown = training || !model ? history : model.history;
  const last = shown[shown.length - 1];
  const pred = model ? predictThresholds(model, age) : null;
  const improvement =
    model && model.naiveTestMaeDb > 0
      ? (1 - model.testMaeDb / model.naiveTestMaeDb) * 100
      : 0;

  return (
    <div>
      <div className="grid gap-4 sm:grid-cols-3">
        <label className="block text-base font-semibold text-slate-800">
          Epoch: {epochs}
          <input
            type="range"
            min={20}
            max={400}
            step={10}
            value={epochs}
            disabled={training}
            onChange={(e) => setEpochs(Number(e.target.value))}
            className="mt-2 w-full accent-sky-700"
          />
        </label>
        <label className="block text-base font-semibold text-slate-800">
          Neuron per lapisan tersembunyi
          <select
            value={hidden}
            disabled={training}
            onChange={(e) => setHidden(Number(e.target.value))}
            className="mt-2 block w-full rounded-lg border-2 border-slate-300 px-3 py-2 text-base"
          >
            {[8, 16, 32].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>
        <label className="block text-base font-semibold text-slate-800">
          Learning rate
          <select
            value={lr}
            disabled={training}
            onChange={(e) => setLr(Number(e.target.value))}
            className="mt-2 block w-full rounded-lg border-2 border-slate-300 px-3 py-2 text-base"
          >
            {[0.001, 0.005, 0.01, 0.03].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-3 rounded-xl bg-slate-50 p-4 text-base text-slate-700">
        <FileSpreadsheet className="h-6 w-6 text-sky-700" />
        <span>
          Data latih:{' '}
          <strong>
            {csv
              ? `${csv.name} (${csv.samples.length} baris)`
              : `${SYNTH_SIZE} audiogram sintetis dari tabel acuan usia`}
          </strong>
        </span>
        <label className="cursor-pointer rounded-lg border-2 border-sky-700 px-3 py-1.5 font-semibold text-sky-800 hover:bg-sky-50">
          Unggah CSV
          <input
            type="file"
            accept=".csv,text/csv,text/plain"
            className="hidden"
            disabled={training}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleCsv(f);
              e.target.value = '';
            }}
          />
        </label>
        {csv && (
          <button
            onClick={() => setCsv(null)}
            disabled={training}
            className="text-sm font-semibold text-slate-600 underline"
          >
            Pakai data sintetis
          </button>
        )}
        <p className="w-full text-sm text-slate-500">
          Format CSV: <code>umur,32Hz,64Hz,250Hz,1k,2k,4k,8k,16k</code> (ambang dalam dB
          HL, satu orang per baris, baris judul boleh ada).
        </p>
      </div>

      <div className="mt-5 flex flex-wrap items-center gap-3">
        {!training ? (
          <button
            onClick={startTraining}
            className="flex items-center gap-3 rounded-xl bg-teal-700 px-6 py-4 text-xl font-bold text-white shadow-md transition hover:bg-teal-800 focus:outline-none focus:ring-4 focus:ring-teal-300"
          >
            <Play className="h-7 w-7" />
            {model ? 'Latih Ulang Model' : 'Latih Model AI'}
          </button>
        ) : (
          <button
            onClick={stopTraining}
            className="flex items-center gap-3 rounded-xl bg-amber-600 px-6 py-4 text-xl font-bold text-white shadow-md transition hover:bg-amber-700 focus:outline-none focus:ring-4 focus:ring-amber-300"
          >
            <Square className="h-7 w-7" />
            Hentikan &amp; Simpan Terbaik
          </button>
        )}
        {model && !training && (
          <button
            onClick={onClear}
            className="flex items-center gap-2 rounded-xl border-2 border-slate-300 px-4 py-3 text-base font-semibold text-slate-700 hover:bg-slate-100"
          >
            <Trash2 className="h-5 w-5" />
            Hapus model
          </button>
        )}
        {training && last && (
          <span className="text-lg font-semibold text-slate-700">
            Epoch {last.epoch} / {epochs}
          </span>
        )}
      </div>

      {training && (
        <div className="mt-3 h-3 w-full rounded-full bg-slate-200">
          <div
            className="h-3 rounded-full bg-teal-600 transition-all"
            style={{ width: `${((last?.epoch ?? 0) / epochs) * 100}%` }}
          />
        </div>
      )}

      {err && (
        <p className="mt-3 rounded-lg border-2 border-red-300 bg-red-50 p-3 text-base text-red-900">
          {err}
        </p>
      )}

      {shown.length > 1 && (
        <div className="mt-6">
          <h3 className="flex items-center gap-2 text-lg font-bold text-slate-900">
            <BrainCircuit className="h-6 w-6 text-teal-700" />
            Kurva loss (MSE) per epoch
          </h3>
          <LossChart history={shown} bestEpoch={training ? undefined : model?.bestEpoch} />
        </div>
      )}

      {model && !training && (
        <>
          <div className="mt-6 grid grid-cols-2 gap-3 text-center sm:grid-cols-4">
            <Metric label="Epoch terbaik" value={`${model.bestEpoch} / ${model.epochsRun}`} />
            <Metric label="Loss latih" value={model.trainLoss.toFixed(5)} />
            <Metric label="Loss validasi" value={model.valLoss.toFixed(5)} />
            <Metric label="Error uji (MAE)" value={`${model.testMaeDb.toFixed(2)} dB`} />
          </div>
          <p className="mt-3 text-base text-slate-700">
            Pada data uji yang tidak pernah dilihat model, rata-rata galat prediksi{' '}
            <strong>{model.testMaeDb.toFixed(2)} dB</strong>, dibanding{' '}
            <strong>{model.naiveTestMaeDb.toFixed(2)} dB</strong> bila hanya menebak
            rata-rata audiogram (
            <strong className="text-emerald-800">
              {improvement.toFixed(0)}% lebih akurat
            </strong>
            ). Dilatih dari{' '}
            {model.source === 'csv' ? 'CSV unggahan' : 'data sintetis'} (
            {model.datasetSize} orang, arsitektur 1 → {model.config.hiddenUnits} →{' '}
            {model.config.hiddenUnits} → 8).
          </p>
          {pred && (
            <p className="mt-2 text-base text-slate-700">
              Prediksi ambang pendengaran untuk usia <strong>{age}</strong> (dB HL,
              32 Hz → 16 kHz):{' '}
              <strong>{pred.map((v) => v.toFixed(0)).join(', ')}</strong>
            </p>
          )}
        </>
      )}
    </div>
  );
}

function Metric(props: { label: string; value: string }) {
  return (
    <div className="rounded-lg bg-slate-100 p-3">
      <div className="text-xs uppercase tracking-wide text-slate-500">{props.label}</div>
      <div className="text-xl font-bold text-slate-900">{props.value}</div>
    </div>
  );
}

function LossChart(props: { history: EpochMetrics[]; bestEpoch?: number }) {
  const { history, bestEpoch } = props;
  const W = 640;
  const H = 220;
  const pad = { l: 56, r: 12, t: 12, b: 28 };
  const maxLoss = Math.max(...history.map((h) => Math.max(h.trainLoss, h.valLoss)));
  const n = history.length;
  const x = (i: number) => pad.l + (i / Math.max(1, n - 1)) * (W - pad.l - pad.r);
  const y = (v: number) => pad.t + (1 - v / maxLoss) * (H - pad.t - pad.b);
  const line = (key: 'trainLoss' | 'valLoss') =>
    history.map((h, i) => `${x(i).toFixed(1)},${y(h[key]).toFixed(1)}`).join(' ');

  return (
    <div className="mt-2">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full rounded-lg border border-slate-200 bg-white"
        role="img"
        aria-label="Grafik loss latih dan validasi terhadap epoch"
      >
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line
              x1={pad.l}
              x2={W - pad.r}
              y1={y(maxLoss * t)}
              y2={y(maxLoss * t)}
              stroke="#e2e8f0"
            />
            <text x={pad.l - 6} y={y(maxLoss * t) + 4} textAnchor="end" fontSize="11" fill="#64748b">
              {(maxLoss * t).toFixed(4)}
            </text>
          </g>
        ))}
        <polyline points={line('trainLoss')} fill="none" stroke="#0369a1" strokeWidth="2" />
        <polyline points={line('valLoss')} fill="none" stroke="#d97706" strokeWidth="2" />
        {bestEpoch && bestEpoch <= n && (
          <line
            x1={x(bestEpoch - 1)}
            x2={x(bestEpoch - 1)}
            y1={pad.t}
            y2={H - pad.b}
            stroke="#15803d"
            strokeDasharray="4 3"
          />
        )}
        <text x={pad.l} y={H - 8} fontSize="11" fill="#64748b">
          epoch 1
        </text>
        <text x={W - pad.r} y={H - 8} textAnchor="end" fontSize="11" fill="#64748b">
          epoch {n}
        </text>
      </svg>
      <div className="mt-1 flex flex-wrap gap-4 text-sm text-slate-700">
        <span>
          <span className="mr-1 inline-block h-2 w-5 rounded bg-sky-700 align-middle" />
          Loss latih
        </span>
        <span>
          <span className="mr-1 inline-block h-2 w-5 rounded bg-amber-600 align-middle" />
          Loss validasi
        </span>
        {bestEpoch && (
          <span>
            <span className="mr-1 inline-block h-2 w-5 rounded bg-emerald-700 align-middle" />
            Epoch terbaik (bobot disimpan)
          </span>
        )}
      </div>
    </div>
  );
}
