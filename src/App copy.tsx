import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Brain,
  ChevronDown,
  ChevronRight,
  Download,
  ImageDown,
  Music,
  Play,
  Pause,
  Redo2,
  RotateCcw,
  Settings2,
  Undo2,
  Sparkles,
  Upload,
  Users,
} from 'lucide-react';
import {
  BAND_LABELS,
  FREQ_BANDS,
  ZONES,
  cloneGains,
  type EqGains,
} from '@/lib/eq';
import {
  AGE_MAX,
  AGE_MIN,
  computeFuzzyBaseline,
  type FuzzyResult,
} from '@/lib/fuzzy';
import {
  classifyHearingLoss,
  computeDatasetReference,
  verdictFor,
} from '@/lib/dataset';
import {
  FEEDBACK_OPTIONS,
  POPULATION_SIZE,
  createGaState,
  evolve,
  type FeedbackId,
  type GaState,
} from '@/lib/genetic';
import {
  buildEqChain,
  startBuiltinMusic,
  decodeUploadedFile,
  renderProcessedSample,
  audioBufferToWav,
  type BuiltinHandles,
  type EqChain,
} from '@/lib/audio';
import { drawChart, downloadChartPng, type ChartSpec } from '@/lib/chart';
import SourceCodePanel from '@/components/SourceCodePanel';
import TrainingPanel from '@/components/TrainingPanel';
import {
  clearModel,
  loadModel,
  predictEqGains,
  saveModel,
  type TrainedModel,
} from '@/lib/ml';

type Phase = 'setup' | 'ready' | 'playing';

export default function App() {
  const [phase, setPhase] = useState<Phase>('setup');
  const [age, setAge] = useState(55);
  const [fuzzy, setFuzzy] = useState<FuzzyResult | null>(null);
  const [ga, setGa] = useState<GaState | null>(null);
  const [model, setModel] = useState<TrainedModel | null>(() => loadModel());
  // Baseline curve the GA starts from: ML prediction if a model is trained,
  // otherwise the fuzzy-logic curve.
  const [baseline, setBaseline] = useState<EqGains | null>(null);
  const [baselineSource, setBaselineSource] = useState<'ml' | 'fuzzy'>('fuzzy');
  const [isPlaying, setIsPlaying] = useState(false);
  const [trackName, setTrackName] = useState<string>('Musik Internal HarmoniAI');
  const [uploadedBuffer, setUploadedBuffer] = useState<AudioBuffer | null>(null);
  const [playbackPos, setPlaybackPos] = useState(0);
  const [sliderVal, setSliderVal] = useState(0);
  const [dragging, setDragging] = useState(false);
  const [showPanel, setShowPanel] = useState(false);
  const [showResult, setShowResult] = useState(false);
  const [ageInput, setAgeInput] = useState('55');
  const [status, setStatus] = useState<string>('');
  const [error, setError] = useState<string>('');

  const audioCtxRef = useRef<AudioContext | null>(null);
  const chainRef = useRef<EqChain | null>(null);
  const musicRef = useRef<BuiltinHandles | null>(null);
  const srcNodeRef = useRef<AudioBufferSourceNode | null>(null);
  const chartRef = useRef<HTMLCanvasElement | null>(null);
  const satisfiedRef = useRef(false);
  const undoStack = useRef<GaState[]>([]);
  const redoStack = useRef<GaState[]>([]);
  const [, forceRender] = useState(0);
  const seekPosRef = useRef(0);
  const srcStartRef = useRef<{ ctxTime: number; offset: number } | null>(null);

  const currentGains: EqGains = useMemo(
    () => (ga ? cloneGains(ga.best) : []),
    [ga]
  );

  // Redraw the chart whenever the curve changes or the panel opens.
  useEffect(() => {
    if (!chartRef.current || !fuzzy || !baseline || !ga || currentGains.length === 0) return;
    const spec: ChartSpec = {
      gains: currentGains,
      baseline,
      age,
      generation: ga.generation,
      satisfied: satisfiedRef.current,
    };
    drawChart(chartRef.current, spec);
  }, [currentGains, fuzzy, baseline, ga, age, showResult, showPanel]);

  const ensureCtx = useCallback((): { ctx: AudioContext; chain: EqChain } => {
    if (!audioCtxRef.current) audioCtxRef.current = new AudioContext();
    if (!chainRef.current) {
      chainRef.current = buildEqChain(audioCtxRef.current);
      chainRef.current.output.connect(audioCtxRef.current.destination);
    }
    return { ctx: audioCtxRef.current, chain: chainRef.current };
  }, []);

  const applyGains = useCallback((gains: EqGains) => {
    if (chainRef.current) chainRef.current.applyGains(gains);
  }, []);

  // --- Start / stop playback ----------------------------------------------

  const startPlayback = useCallback(async (offsetSec?: number) => {
    setError('');
    try {
      const { ctx, chain } = ensureCtx();
      if (ctx.state === 'suspended') await ctx.resume();
      chain.applyGains(currentGains);
      musicRef.current?.stop();
      musicRef.current = null;
      try {
        srcNodeRef.current?.stop();
      } catch {
        /* already stopped */
      }
      srcNodeRef.current = null;

      const offset = Math.max(0, offsetSec ?? seekPosRef.current);

      if (uploadedBuffer) {
        const src = ctx.createBufferSource();
        src.buffer = uploadedBuffer;
        src.loop = true;
        src.connect(chain.input);
        src.start(0, Math.min(offset, Math.max(0, uploadedBuffer.duration - 0.5)));
        srcNodeRef.current = src;
        srcStartRef.current = { ctxTime: ctx.currentTime, offset };
      } else {
        musicRef.current = startBuiltinMusic(ctx, chain.input, { startAt: offset });
        srcStartRef.current = null;
      }
      setIsPlaying(true);
      setPhase('playing');
      setStatus('Musik sedang diputar dengan pengaturan EQ dari AI.');
    } catch {
      setError('Gagal memulai audio. Silakan coba lagi.');
    }
  }, [currentGains, ensureCtx, uploadedBuffer]);

  const stopPlayback = useCallback(() => {
    musicRef.current?.stop();
    musicRef.current = null;
    try {
      srcNodeRef.current?.stop();
    } catch {
      /* already stopped */
    }
    srcNodeRef.current = null;
    setIsPlaying(false);
    setStatus('Musik dihentikan sementara. Anda bisa melanjutkan kapan saja.');
  }, []);

  // --- Playback position tracking + seek -----------------------------------

  const getPlaybackPosition = useCallback((): number => {
    if (uploadedBuffer && srcStartRef.current && audioCtxRef.current) {
      return (
        srcStartRef.current.offset +
        (audioCtxRef.current.currentTime - srcStartRef.current.ctxTime)
      );
    }
    return musicRef.current?.getPosition() ?? 0;
  }, [uploadedBuffer]);

  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      const p = getPlaybackPosition();
      seekPosRef.current = p;
      if (!dragging) {
        setPlaybackPos(p);
        setSliderVal(p);
      }
    }, 500);
    return () => window.clearInterval(id);
  }, [isPlaying, dragging, getPlaybackPosition]);

  const commitSeek = useCallback(
    (pos: number) => {
      setDragging(false);
      seekPosRef.current = pos;
      setPlaybackPos(pos);
      setSliderVal(pos);
      if (isPlaying) void startPlayback(pos);
    },
    [isPlaying, startPlayback]
  );

  // --- Setup: fuzzy baseline + GA init ------------------------------------

  const handleCalibrate = useCallback(() => {
    const fz = computeFuzzyBaseline(age);
    const start = model ? predictEqGains(model, age) : fz.gains;
    setFuzzy(fz);
    setBaseline(start);
    setBaselineSource(model ? 'ml' : 'fuzzy');
    setGa(createGaState(start));
    satisfiedRef.current = false;
    undoStack.current = [];
    redoStack.current = [];
    setShowResult(false);
    setPhase('ready');
    setStatus(
      model
        ? 'Kalibrasi awal selesai memakai prediksi Model Neural Network. Silakan putar musik, lalu berikan masukan dengan tombol besar di bawah.'
        : 'Kalibrasi awal selesai. Silakan putar musik, lalu berikan masukan dengan tombol besar di bawah.'
    );
  }, [age, model]);

  const baselineName =
    baselineSource === 'ml' ? 'Model Neural Network' : 'Logika Fuzzy';

  const handleTrained = useCallback((m: TrainedModel) => {
    setModel(m);
    saveModel(m);
  }, []);

  const handleClearModel = useCallback(() => {
    setModel(null);
    clearModel();
  }, []);

  // --- Undo / Redo / Reset -------------------------------------------------

  const commitGa = useCallback(
    (next: GaState) => {
      if (ga) undoStack.current.push(ga);
      redoStack.current = [];
      setGa(next);
      forceRender((n) => n + 1);
      return next;
    },
    [ga]
  );

  const handleUndo = useCallback(() => {
    if (!fuzzy || !ga || undoStack.current.length === 0) return;
    const prev = undoStack.current.pop() as GaState;
    redoStack.current.push(ga);
    satisfiedRef.current = false;
    setShowResult(false);
    setGa(prev);
    applyGains(prev.best);
    setStatus(
      `Urungkan: kembali ke generasi ${prev.generation}. Hasil akhir tidak lagi terkunci.`
    );
  }, [applyGains, fuzzy, ga]);

  const handleRedo = useCallback(() => {
    if (!fuzzy || !ga || redoStack.current.length === 0) return;
    const next = redoStack.current.pop() as GaState;
    undoStack.current.push(ga);
    setGa(next);
    applyGains(next.best);
    setStatus(`Ulangi: kembali ke generasi ${next.generation}.`);
  }, [applyGains, fuzzy, ga]);

  const handleReset = useCallback(() => {
    if (!baseline) return;
    const fresh = createGaState(baseline);
    undoStack.current = [];
    redoStack.current = [];
    satisfiedRef.current = false;
    setShowResult(false);
    setGa(fresh);
    applyGains(fresh.best);
    setStatus(
      `Pengaturan dikembalikan ke garis dasar ${baselineName}. Riwayat evolusi dimulai kembali dari nol.`
    );
  }, [applyGains, baseline, baselineName]);

  // --- GA feedback ----------------------------------------------------------

  const handleFeedback = useCallback(
    (id: FeedbackId) => {
      if (!baseline || !ga) return;
      if (id === 'satisfied') {
        if (satisfiedRef.current) return;
        const next = evolve(ga, 'satisfied', baseline);
        satisfiedRef.current = true;
        commitGa(next);
        applyGains(next.best);
        stopPlayback();
        setShowResult(true);
        setStatus(
          'Terima kasih! Hasil akhir telah dikunci. Grafik dan berkas audio siap diunduh di bawah.'
        );
        return;
      }
      if (satisfiedRef.current) {
        setStatus('Hasil sudah dikunci. Silakan muat ulang halaman untuk memulai sesi baru.');
        return;
      }
      const next = evolve(ga, id, baseline);
      commitGa(next);
      applyGains(next.best);
      setStatus(
        `Generasi ${next.generation}: AI menyesuaikan suara sesuai masukan Anda. Dengarkan sekarang, lalu beri masukan lagi bila perlu.`
      );
    },
    [applyGains, baseline, commitGa, ga, stopPlayback]
  );

  // --- Upload --------------------------------------------------------------

  const handleUpload = useCallback(
    async (file: File) => {
      setError('');
      try {
        const buf = await decodeUploadedFile(file);
        setUploadedBuffer(buf);
        setTrackName(file.name);
        setStatus(`Berkas "${file.name}" siap diputar. Tekan tombol Putar Musik.`);
      } catch {
        setError('Berkas tidak dapat dibaca. Gunakan file MP3 atau WAV.');
      }
    },
    []
  );

  // --- Export outputs --------------------------------------------------------

  const [exporting, setExporting] = useState(false);

  const handleDownloadWav = useCallback(
    async (withEq: boolean) => {
      if (!fuzzy || !ga) return;
      setError('');
      setExporting(true);
      setStatus(
        'Menyiapkan berkas lagu utuh dari awal sampai akhir... mohon tunggu sebentar.'
      );
      try {
        let buffer: AudioBuffer | null = null;
        if (uploadedBuffer) {
          buffer = await renderProcessedSample({
            sourceBuffer: uploadedBuffer,
            gains: currentGains,
            withEq,
            full: true,
          });
        } else {
          // Built-in track: render the full 2-minute piece (no EQ or through EQ).
          buffer = await renderBuiltinOffline(withEq ? currentGains : null);
        }
        if (!buffer) throw new Error('render failed');
        const blob = audioBufferToWav(buffer);
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = withEq
          ? 'harmoniai-lagu-hasil-eq.wav'
          : 'harmoniai-lagu-asli-tanpa-eq.wav';
        a.click();
        URL.revokeObjectURL(url);
        setStatus(
          withEq
            ? 'Berkas lagu utuh hasil EQ berhasil diunduh.'
            : 'Berkas lagu utuh asli (tanpa EQ) berhasil diunduh.'
        );
      } catch {
        setError('Gagal membuat berkas audio. Coba lagi sebentar.');
      } finally {
        setExporting(false);
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [currentGains, fuzzy, ga, uploadedBuffer]
  );

  // Offline render of the built-in piece (full 2 minutes), optionally through EQ.
  async function renderBuiltinOffline(gains: EqGains | null): Promise<AudioBuffer | null> {
    try {
      const seconds = 120;
      const offline = new OfflineAudioContext(2, 44100 * seconds, 44100);
      renderBuiltinSync(offline, gains, seconds);
      return await offline.startRendering();
    } catch {
      return null;
    }
  }

  // Synchronously schedule the built-in piece on any BaseAudioContext.
  function renderBuiltinSync(ctx: BaseAudioContext, gains: EqGains | null, seconds: number): void {
    let dest: AudioNode = ctx.destination;
    const filters: BiquadFilterNode[] = [];
    if (gains) {
      for (let i = 0; i < FREQ_BANDS.length; i++) {
        const f = ctx.createBiquadFilter();
        f.type = 'peaking';
        f.frequency.value = FREQ_BANDS[i];
        f.Q.value = i === 0 || i === FREQ_BANDS.length - 1 ? 0.9 : 1.1;
        f.gain.value = gains[i];
        filters.push(f);
      }
      let node: AudioNode = filters[0];
      for (let i = 1; i < filters.length; i++) {
        node.connect(filters[i]);
        node = filters[i];
      }
      node.connect(ctx.destination);
      dest = filters[0];
    }

    const chords: number[][] = [
      [130.81, 196.0, 261.63, 329.63],
      [110.0, 164.81, 220.0, 261.63],
      [87.31, 174.61, 220.0, 261.63],
      [98.0, 146.83, 196.0, 246.94],
    ];
    const melody = [
      [523.25, 659.25, 783.99, 659.25],
      [440.0, 523.25, 659.25, 523.25],
      [349.23, 523.25, 698.46, 523.25],
      [392.0, 493.88, 587.33, 783.99],
    ];
    const barDur = 3.2;
    const bars = Math.ceil(seconds / barDur);
    for (let bar = 0; bar < bars; bar++) {
      const t0 = bar * barDur;
      const chord = chords[bar % 4];
      const notes = melody[bar % 4];
      chord.forEach((freq, i) => {
        const osc = ctx.createOscillator();
        osc.type = 'triangle';
        osc.frequency.value = freq;
        const harm = ctx.createOscillator();
        harm.type = 'sine';
        harm.frequency.value = freq * 2;
        const g = ctx.createGain();
        const hg = ctx.createGain();
        g.gain.setValueAtTime(0, t0);
        g.gain.linearRampToValueAtTime(0.11 - i * 0.015, t0 + 0.6);
        g.gain.setValueAtTime(0.11 - i * 0.015, t0 + barDur - 1.0);
        g.gain.linearRampToValueAtTime(0, t0 + barDur);
        hg.gain.setValueAtTime(0, t0);
        hg.gain.linearRampToValueAtTime(0.025, t0 + 0.8);
        hg.gain.linearRampToValueAtTime(0, t0 + barDur);
        osc.connect(g).connect(dest);
        harm.connect(hg).connect(dest);
        osc.start(t0);
        harm.start(t0);
        osc.stop(t0 + barDur + 0.1);
        harm.stop(t0 + barDur + 0.1);
      });
      notes.forEach((freq, i) => {
        const osc = ctx.createOscillator();
        osc.type = 'sine';
        osc.frequency.value = freq;
        const g = ctx.createGain();
        const t = t0 + i * (barDur / 4);
        const dur = (barDur / 4) * 0.9;
        g.gain.setValueAtTime(0, t);
        g.gain.linearRampToValueAtTime(0.16, t + 0.12);
        g.gain.linearRampToValueAtTime(0.06, t + dur * 0.6);
        g.gain.linearRampToValueAtTime(0, t + dur);
        osc.connect(g).connect(dest);
        osc.start(t);
        osc.stop(t + dur + 0.05);
      });
      const bass = ctx.createOscillator();
      bass.type = 'sine';
      bass.frequency.value = chord[0] / 2;
      const bg = ctx.createGain();
      bg.gain.setValueAtTime(0, t0);
      bg.gain.linearRampToValueAtTime(0.2, t0 + 0.1);
      bg.gain.exponentialRampToValueAtTime(0.01, t0 + barDur * 0.8);
      bass.connect(bg).connect(dest);
      bass.start(t0);
      bass.stop(t0 + barDur);
    }
  }

  const handleDownloadPng = useCallback(() => {
    if (chartRef.current) downloadChartPng(chartRef.current, age);
  }, [age]);

  // --- Derived values for the presentation panel ----------------------------

  const strongestBands = useMemo(() => {
    if (currentGains.length === 0) return '';
    const maxIdx = currentGains.indexOf(Math.max(...currentGains));
    return `${BAND_LABELS[maxIdx]} (${currentGains[maxIdx] > 0 ? '+' : ''}${currentGains[maxIdx].toFixed(1)} dB)`;
  }, [currentGains]);

  const trackDuration = uploadedBuffer ? uploadedBuffer.duration : 300;
  const formatTime = (s: number) => {
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return `${m}:${sec.toString().padStart(2, '0')}`;
  };

  return (
    <div className="min-h-screen bg-slate-100 text-slate-900">
      <div className="mx-auto max-w-5xl px-4 py-8 sm:px-6 lg:px-8">
        {/* Header */}
        <header className="mb-8 rounded-2xl bg-gradient-to-r from-sky-800 to-teal-700 p-8 text-white shadow-lg">
          <div className="flex items-center gap-4">
            <div className="rounded-xl bg-white/15 p-3">
              <Sparkles className="h-10 w-10" />
            </div>
            <div>
              <h1 className="text-3xl font-bold leading-tight sm:text-4xl">
                HarmoniAI
              </h1>
              <p className="mt-1 text-lg text-sky-100 sm:text-xl">
                Penyetel Suara Pintar yang Menyesuaikan Usia Anda
              </p>
            </div>
          </div>
        </header>

        {/* Optional: train the ML model */}
        <Section
          number="ML"
          title="Latih Model AI (Neural Network)"
          description="Latih jaringan saraf tiruan langsung di perangkat Anda dari data audiogram. Model yang sudah dilatih akan dipakai sebagai titik awal kalibrasi, menggantikan aturan fuzzy."
        >
          <TrainingPanel
            model={model}
            age={age}
            onTrained={handleTrained}
            onClear={handleClearModel}
          />
        </Section>

        {/* Step 1: Age */}
        <Section
          number={1}
          title="Siapkan Diri Anda"
          description="Masukkan usia Anda agar AI dapat menyesuaikan suara dari awal. Semua perhitungan berjalan di perangkat Anda."
        >
          <label htmlFor="umur" className="flex items-center gap-2 text-xl font-semibold">
            <Users className="h-6 w-6 text-sky-700" />
            Umur Pengguna:
          </label>
          <div className="mt-3 flex items-center gap-4">
            <input
              id="umur"
              type="number"
              inputMode="numeric"
              min={AGE_MIN}
              max={AGE_MAX}
              value={ageInput}
              onChange={(e) => {
                setAgeInput(e.target.value);
                const n = Number(e.target.value);
                if (!Number.isNaN(n) && n >= AGE_MIN && n <= AGE_MAX) setAge(n);
              }}
              onBlur={() => {
                const n = Math.min(AGE_MAX, Math.max(AGE_MIN, Math.round(Number(ageInput) || AGE_MIN)));
                setAge(n);
                setAgeInput(String(n));
              }}
              className="w-32 rounded-xl border-2 border-slate-300 px-4 py-3 text-2xl font-bold text-slate-900 focus:border-sky-500 focus:outline-none focus:ring-4 focus:ring-sky-200"
            />
            <span className="text-xl text-slate-600">tahun (antara {AGE_MIN}–{AGE_MAX})</span>
          </div>
          <button
            onClick={handleCalibrate}
            className="mt-6 flex w-full items-center justify-center gap-3 rounded-xl bg-sky-700 px-6 py-4 text-xl font-bold text-white shadow-md transition hover:bg-sky-800 focus:outline-none focus:ring-4 focus:ring-sky-300 sm:w-auto sm:px-10"
          >
            <Settings2 className="h-7 w-7" />
            {model ? 'Mulai Kalibrasi Awal (Model Neural Network)' : 'Mulai Kalibrasi Awal (Logika Fuzzy)'}
          </button>
        </Section>

        {phase !== 'setup' && fuzzy && ga && (
          <>
            {/* Step 2: Music source + play */}
            <Section
              number={2}
              title="Putar Musik"
              description="Musik internal sudah tersedia. Anda juga boleh memakai lagu sendiri."
            >
              <div className="flex flex-col gap-4 sm:flex-row sm:items-center">
                <button
                  onClick={() => (isPlaying ? stopPlayback() : void startPlayback())}
                  className={`flex items-center justify-center gap-3 rounded-xl px-8 py-4 text-xl font-bold text-white shadow-md transition focus:outline-none focus:ring-4 focus:ring-sky-300 ${
                    isPlaying
                      ? 'bg-amber-600 hover:bg-amber-700'
                      : 'bg-emerald-600 hover:bg-emerald-700'
                  }`}
                >
                  {isPlaying ? (
                    <Pause className="h-7 w-7" />
                  ) : (
                    <Play className="h-7 w-7" />
                  )}
                  {isPlaying ? 'Jeda Musik' : 'Putar Musik'}
                </button>
                <label className="flex cursor-pointer items-center justify-center gap-3 rounded-xl border-2 border-slate-300 bg-white px-6 py-4 text-lg font-semibold text-slate-700 transition hover:border-sky-500 hover:text-sky-700">
                  <Upload className="h-6 w-6" />
                  Unggah Lagu Sendiri (MP3/WAV)
                  <input
                    type="file"
                    accept="audio/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void handleUpload(f);
                    }}
                  />
                </label>
              </div>
              <p className="mt-3 flex items-center gap-2 text-lg text-slate-600">
                <Music className="h-5 w-5 text-emerald-700" />
                Sumber musik: {trackName}
              </p>

              {/* Position slider with seek */}
              <div className="mt-5 rounded-xl border-2 border-slate-200 bg-slate-50 p-4">
                <div className="flex items-center justify-between text-base font-semibold text-slate-700">
                  <span>Posisi lagu</span>
                  <span>
                    {formatTime(Math.min(playbackPos, trackDuration))} /{' '}
                    {formatTime(trackDuration)}
                  </span>
                </div>
                <input
                  type="range"
                  aria-label="Geser posisi lagu"
                  min={0}
                  max={Math.max(1, trackDuration)}
                  step={0.5}
                  value={Math.min(sliderVal, trackDuration)}
                  onChange={(e) => {
                    setDragging(true);
                    setSliderVal(Number(e.target.value));
                  }}
                  onPointerUp={() => commitSeek(sliderVal)}
                  onTouchEnd={() => commitSeek(sliderVal)}
                  onKeyUp={() => commitSeek(sliderVal)}
                  className="mt-3 h-3 w-full cursor-pointer appearance-none rounded-full bg-slate-300 accent-sky-700"
                />
                <div className="mt-1 flex justify-between text-sm text-slate-500">
                  <span>0:00</span>
                  <span>Geser ke kanan untuk melompat ke bagian lain</span>
                  <span>{formatTime(trackDuration)}</span>
                </div>
                <button
                  onClick={() => commitSeek(0)}
                  className="mt-3 rounded-lg border-2 border-slate-300 bg-white px-4 py-2 text-base font-semibold text-slate-700 transition hover:border-sky-500 hover:text-sky-700"
                >
                  Mulai dari Awal
                </button>
              </div>
            </Section>

            {/* Step 3: Feedback */}
            <Section
              number={3}
              title="Beri Tahu AI: Bagaimana Suaranya?"
              description={
                isPlaying
                  ? 'Dengarkan musik, lalu tekan salah satu tombol berikut. Setiap tekanan membuat AI belajar dan mengubah suara seketika.'
                  : 'Anda dapat memberi masukan kapan saja. Suara akan diperbarui seketika saat musik diputar.'
              }
            >
              <div className="grid gap-4 sm:grid-cols-2">
                {FEEDBACK_OPTIONS.map((opt) => {
                  const isSatisfied = opt.id === 'satisfied';
                  const locked = satisfiedRef.current && !isSatisfied;
                  return (
                    <button
                      key={opt.id}
                      onClick={() => handleFeedback(opt.id)}
                      disabled={locked || (isSatisfied && satisfiedRef.current)}
                      className={`rounded-xl px-6 py-5 text-left shadow-md transition focus:outline-none focus:ring-4 focus:ring-sky-300 disabled:cursor-not-allowed disabled:opacity-40 ${
                        isSatisfied
                          ? 'bg-emerald-700 text-white hover:bg-emerald-800'
                          : 'bg-white text-slate-800 hover:bg-sky-50 hover:ring-2 hover:ring-sky-400'
                      }`}
                    >
                      <span className="block text-xl font-bold">{opt.label}</span>
                      <span
                        className={`mt-1 block text-base ${isSatisfied ? 'text-emerald-100' : 'text-slate-600'}`}
                      >
                        {opt.help}
                      </span>
                    </button>
                  );
                })}
              </div>
              <div className="mt-5 rounded-xl border-2 border-sky-200 bg-sky-50 p-5">
                <p className="flex items-center gap-2 text-xl font-semibold text-sky-900">
                  <Brain className="h-6 w-6" />
                  Generasi Evolusi AI: {ga.generation}
                </p>
                <p className="mt-1 text-lg text-sky-800">
                  {ga.generation === 0
                    ? `AI masih memakai garis dasar ${baselineName}. Beri masukan untuk memulai evolusi.`
                    : `AI telah belajar dari ${ga.generation} kali masukan Anda. Penguatan terbesar saat ini: ${strongestBands}.`}
                </p>
                <div className="mt-4 flex flex-col gap-3 sm:flex-row">
                  <button
                    onClick={handleUndo}
                    disabled={undoStack.current.length === 0 || (satisfiedRef.current && undoStack.current.length === 0)}
                    className="flex items-center justify-center gap-2 rounded-xl border-2 border-sky-300 bg-white px-5 py-3 text-lg font-semibold text-sky-800 transition hover:bg-sky-100 focus:outline-none focus:ring-4 focus:ring-sky-200 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Undo2 className="h-5 w-5" />
                    Urungkan
                  </button>
                  <button
                    onClick={handleRedo}
                    disabled={redoStack.current.length === 0}
                    className="flex items-center justify-center gap-2 rounded-xl border-2 border-sky-300 bg-white px-5 py-3 text-lg font-semibold text-sky-800 transition hover:bg-sky-100 focus:outline-none focus:ring-4 focus:ring-sky-200 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Redo2 className="h-5 w-5" />
                    Ulangi
                  </button>
                  <button
                    onClick={handleReset}
                    disabled={ga.generation === 0 && !satisfiedRef.current}
                    className="flex items-center justify-center gap-2 rounded-xl border-2 border-red-300 bg-white px-5 py-3 text-lg font-semibold text-red-700 transition hover:bg-red-50 focus:outline-none focus:ring-4 focus:ring-red-200 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <RotateCcw className="h-5 w-5" />
                    Atur Ulang
                  </button>
                </div>
              </div>
            </Section>

            {/* Final result */}
            {showResult && (
              <Section
                number={4}
                title="Hasil Akhir Anda"
                description="Selamat! Berikut ringkasan hasil penyetelan AI, lengkap dengan grafik dan berkas audio yang dapat diunduh."
              >
                <div className="grid gap-4 sm:grid-cols-2">
                  <div className="rounded-xl bg-white p-6 shadow-md ring-2 ring-emerald-200">
                    <h3 className="text-xl font-bold text-slate-900">
                      Kurva EQ Final
                    </h3>
                    <ul className="mt-3 space-y-1 text-lg">
                      {BAND_LABELS.map((label, i) => (
                        <li key={label} className="flex justify-between">
                          <span className="text-slate-700">{label}</span>
                          <span className="font-bold text-sky-800">
                            {currentGains[i] > 0 ? '+' : ''}
                            {currentGains[i].toFixed(1)} dB
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                  <div className="rounded-xl bg-white p-6 shadow-md ring-2 ring-emerald-200">
                    <h3 className="text-xl font-bold text-slate-900">
                      Ringkasan Penyetelan
                    </h3>
                    <dl className="mt-3 space-y-2 text-lg">
                      <div className="flex justify-between">
                        <dt className="text-slate-700">Usia</dt>
                        <dd className="font-semibold">{age} tahun</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-slate-700">Generasi evolusi</dt>
                        <dd className="font-semibold">{ga.generation}</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-slate-700">Total masukan</dt>
                        <dd className="font-semibold">{ga.log.length - 1}</dd>
                      </div>
                    </dl>
                  </div>
                </div>

                {/* Dataset benchmark comparison */}
                {(() => {
                  const ref = computeDatasetReference(age, currentGains);
                  const cls = classifyHearingLoss(ref.avgHighShift);
                  return (
                    <div className="mt-6 rounded-xl bg-white p-6 shadow-md ring-2 ring-sky-200">
                      <h3 className="text-xl font-bold text-slate-900">
                        Perbandingan dengan Data Audiogram (Acuan Dataset)
                      </h3>
                      <p className="mt-2 text-base leading-relaxed text-slate-600">
                        Tabel berikut membandingkan keluaran akhir AI dengan acuan
                        dataset audiogram penurunan pendengaran (Kaggle). "Ambang
                        pendengaran" adalah perkiraan seberapa kuat suara harus
                        agar terdengar pada usia Anda; "kompensasi acuan" adalah
                        penguatan ideal menurut data tersebut.
                      </p>
                      <div
                        className={`mt-3 inline-block rounded-lg px-4 py-2 text-lg font-bold ${cls.color}`}
                      >
                        Klasifikasi data: {cls.label}
                      </div>
                      <p className="mt-2 text-base text-slate-700">{cls.description}</p>
                      <div className="mt-4 overflow-x-auto">
                        <table className="w-full min-w-[640px] text-base">
                          <thead>
                            <tr className="text-left text-slate-600">
                              <th className="py-2 pr-3">Frekuensi</th>
                              <th className="py-2 pr-3 text-right">Ambang usia (dB HL)</th>
                              <th className="py-2 pr-3 text-right">Kompensasi acuan</th>
                              <th className="py-2 pr-3 text-right">Output AI</th>
                              <th className="py-2 pr-3 text-right">Selisih</th>
                              <th className="py-2">Status</th>
                            </tr>
                          </thead>
                          <tbody>
                            {BAND_LABELS.map((label, i) => {
                              const diff =
                                currentGains[i] - ref.expectedCompensation[i];
                              const v = verdictFor(diff);
                              return (
                                <tr
                                  key={label}
                                  className="border-t border-slate-100"
                                >
                                  <td className="py-2 pr-3 font-medium">{label}</td>
                                  <td className="py-2 pr-3 text-right text-slate-600">
                                    {ref.thresholds[i].toFixed(1)}
                                  </td>
                                  <td className="py-2 pr-3 text-right text-slate-600">
                                    +{ref.expectedCompensation[i].toFixed(1)} dB
                                  </td>
                                  <td className="py-2 pr-3 text-right font-bold text-sky-800">
                                    {currentGains[i] > 0 ? '+' : ''}
                                    {currentGains[i].toFixed(1)} dB
                                  </td>
                                  <td className="py-2 pr-3 text-right">
                                    {diff > 0 ? '+' : ''}
                                    {diff.toFixed(1)} dB
                                  </td>
                                  <td className={`py-2 font-semibold ${v.className}`}>
                                    {v.label}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                      <p className="mt-3 text-base leading-relaxed text-slate-700">
                        Rata-rata penurunan pendengaran frekuensi tinggi (2–16 kHz)
                        pada usia {age} tahun menurut data acuan adalah{' '}
                        <strong>{ref.avgHighShift.toFixed(1)} dB HL</strong>, dan AI
                        mengeluarkan penguatan rata-rata{' '}
                        <strong>{ref.avgHighGain.toFixed(1)} dB</strong> di area yang
                        sama (selisih keseluruhan{' '}
                        <strong>
                          {ref.benchmarkDiff > 0 ? '+' : ''}
                          {ref.benchmarkDiff.toFixed(1)} dB
                        </strong>{' '}
                        dari acuan). Selisih kecil berarti AI bekerja sesuai data;
                        selisih positif berarti AI memberi suara lebih terang dari
                        acuan, biasanya karena masukan pribadi Anda melalui Algoritma
                        Genetika.
                      </p>
                    </div>
                  );
                })()}

                {/* Chart */}
                <div className="mt-6 overflow-x-auto rounded-xl bg-white p-4 shadow-md">
                  <canvas ref={chartRef} className="mx-auto block w-full max-w-4xl" />
                  <div className="mt-4 flex flex-col gap-3 sm:flex-row">
                    <button
                      onClick={handleDownloadPng}
                      className="flex flex-1 items-center justify-center gap-3 rounded-xl bg-sky-700 px-6 py-4 text-lg font-bold text-white shadow-md transition hover:bg-sky-800 focus:outline-none focus:ring-4 focus:ring-sky-300"
                    >
                      <ImageDown className="h-6 w-6" />
                      Download Gambar Grafik EQ (.PNG)
                    </button>
                  </div>
                  <details className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-4">
                    <summary className="cursor-pointer text-lg font-semibold text-slate-800">
                      Penjelasan Istilah &amp; Alasan Penyetelan
                    </summary>
                    <div className="mt-3 space-y-3 text-base leading-relaxed text-slate-700">
                      <p>
                        Grafik di atas memperlihatkan seberapa besar tiap area frekuensi
                        dikuatkan atau dikurangi (sumbu tegak, dB) di sepanjang rentang
                        pendengaran manusia 20 Hz hingga 20.000 Hz (sumbu mendatar,
                        skala logaritmik agar seluruh rentang muat rapi).
                      </p>
                      {ZONES.map((z) => (
                        <div key={z.key}>
                          <p className="font-semibold" style={{ color: z.color }}>
                            {z.label} ({z.range})
                          </p>
                          <p>{z.explanation}</p>
                        </div>
                      ))}
                      <p>
                        <span className="font-semibold">Garis dasar {baselineName}</span>{' '}
                        adalah titik awal yang {baselineSource === 'ml' ? 'diprediksi model neural network' : 'dihitung'} dari usia {age} tahun, berdasarkan
                        pola data audiogram penurunan pendengaran: semakin bertambah
                        usia, kepekaan telinga terhadap frekuensi tinggi (2-16 kHz)
                        menurun, sehingga AI memberi penguatan lembut di area tersebut
                        sambil menjaga bass tetap hangat dan tidak melelahkan telinga.
                        Setelah itu, Algoritma Genetika menyempurnakan kurva sesuai
                        rasa Anda selama {ga.generation} generasi evolusi.
                      </p>
                    </div>
                  </details>
                </div>

                {/* Downloads */}
                <div className="mt-6 grid gap-4 sm:grid-cols-2">
                  <button
                    onClick={() => void handleDownloadWav(true)}
                    disabled={exporting}
                    className="flex items-center justify-center gap-3 rounded-xl bg-emerald-700 px-6 py-5 text-lg font-bold text-white shadow-md transition hover:bg-emerald-800 focus:outline-none focus:ring-4 focus:ring-emerald-300 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <Download className="h-6 w-6" />
                    Download Lagu Hasil EQ (.WAV)
                  </button>
                  <button
                    onClick={() => void handleDownloadWav(false)}
                    disabled={exporting}
                    className="flex items-center justify-center gap-3 rounded-xl border-2 border-slate-400 bg-white px-6 py-5 text-lg font-bold text-slate-700 shadow-md transition hover:border-slate-600 focus:outline-none focus:ring-4 focus:ring-slate-300 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <Download className="h-6 w-6" />
                    Download Lagu Asli Tanpa EQ (.WAV)
                  </button>
                </div>
                <p className="mt-3 text-base text-slate-600">
                  {exporting
                    ? 'Sedang memproses lagu utuh... ini dapat memakan waktu hingga satu menit untuk lagu berdurasi panjang.'
                    : 'Kedua berkas berisi lagu UTUH dari awal sampai akhir. Unduh keduanya, lalu dengarkan perbedaannya.'}
                </p>

                {/* Objective vs subjective technical explanation */}
                <div className="mt-6 rounded-xl border border-slate-200 bg-slate-50 p-6">
                  <h3 className="text-xl font-bold text-slate-900">
                    Penjelasan Teknis: Hasil EQ Objektif vs Subjektif
                  </h3>
                  <div className="mt-4 grid gap-4 lg:grid-cols-2">
                    <div className="rounded-lg bg-white p-5 ring-1 ring-slate-200">
                      <h4 className="text-lg font-bold text-sky-800">
                        Hasil Objektif (Terukur)
                      </h4>
                      <p className="mt-2 text-base leading-relaxed text-slate-700">
                        Hasil objektif adalah bagian yang bisa diukur dengan angka,
                        sehingga dapat diverifikasi tanpa pendengar manusia:
                      </p>
                      <ul className="mt-2 list-disc space-y-1 pl-5 text-base leading-relaxed text-slate-700">
                        <li>
                          Kurva penguatan per band (dB) pada grafik di atas dihitung
                          deterministik: {baselineSource === 'ml'
                            ? 'Model Neural Network memetakan usia → ambang pendengaran → dB'
                            : 'Logika Fuzzy memetakan usia → derajat keanggotaan → dB'}, lalu Algoritma Genetika mengoptimalisasi
                          kebugaran dari masukan Anda.
                        </li>
                        <li>
                          Selisih terhadap acuan dataset audiogram (tabel benchmark)
                          menunjukkan seberapa dekat output AI dengan kompensasi ideal
                          menurut data (toleransi ±3 dB per band).
                        </li>
                        <li>
                          Rantai filter peaking 8 band memakai faktor-Q ≈ 1,1, sehingga
                          pita frekuensinya saling tumpang tindih terkendali dan respon
                          total dapat dihitung sebagai jumlah tiap band.
                        </li>
                        <li>
                          Berkas WAV hasil render OfflineAudioContext memungkinkan
                          pemeriksaan A/B: file hasil EQ vs file asli, sama-sama utuh,
                          untuk pengukuran atau analisis spektrogram lebih lanjut.
                        </li>
                      </ul>
                    </div>
                    <div className="rounded-lg bg-white p-5 ring-1 ring-slate-200">
                      <h4 className="text-lg font-bold text-teal-700">
                        Hasil Subjektif (Kenyamanan Pendengar)
                      </h4>
                      <p className="mt-2 text-base leading-relaxed text-slate-700">
                        Hasil subjektif adalah penilaian indera pendengaran Anda,
                        yang justru menjadi “fungsi kebugaran” utama sistem:
                      </p>
                      <ul className="mt-2 list-disc space-y-1 pl-5 text-base leading-relaxed text-slate-700">
                        <li>
                          Data audiogram hanya rata-rata populasi; dua orang seusia
                          bisa punya kemampuan dengar berbeda. Karena itu koreksi
                          akhir selalu berasal dari pendengar, bukan dari tabel.
                        </li>
                        <li>
                          Tombol masukan (“kurang jelas”, “cepreng”, dll.) menerjemahkan
                          kesan subjektif menjadi arah perbaikan frekuensi yang konkret,
                          lalu Algoritma Genetika mencari kurva terbaik dari generasi ke
                          generasi.
                        </li>
                        <li>
                          Kompensasi sengaja dibatasi (maksimum ±12 dB, umumnya di
                          bawah +9 dB) agar penguatan frekuensi tinggi tidak berubah menjadi
                          tajam dan melelahkan — kenyamanan diutamakan di atas akurasi.
                        </li>
                        <li>
                          Hasil akhir terkunci saat Anda menyatakan puas: kriteria
                          keberhasilan sistem adalah persepsi pendengar, dengan angka
                          objektif sebagai pembanding dan dokumentasi.
                        </li>
                      </ul>
                    </div>
                  </div>
                  <p className="mt-4 text-base leading-relaxed text-slate-700">
                    Kesimpulan untuk presentasi: komponen <em>objektif</em> membuktikan
                    bahwa AI bekerja sesuai teori dan data (fuzzy + genetika + acuan
                    audiogram), sedangkan komponen <em>subjektif</em> membuktikan bahwa
                    sistem menghargai preferensi individual pendengar. Keduanya
                    dipertemukan oleh Algoritma Genetika, yang menyeimbangkan garis
                    dasar berbasis data dengan masukan personal Anda.
                  </p>
                </div>
              </Section>
            )}

            {/* AI presentation panel */}
            <section className="mt-8 overflow-hidden rounded-2xl bg-white shadow-lg">
              <button
                onClick={() => setShowPanel((v) => !v)}
                className="flex w-full items-center justify-between bg-slate-800 px-6 py-5 text-left text-white"
              >
                <span className="flex items-center gap-3 text-xl font-bold">
                  <Activity className="h-6 w-6" />
                  Panel Algoritma AI (Mode Presentasi)
                </span>
                {showPanel ? (
                  <ChevronDown className="h-7 w-7" />
                ) : (
                  <ChevronRight className="h-7 w-7" />
                )}
              </button>

              {showPanel && fuzzy && ga && (
                <div className="grid gap-6 p-6 lg:grid-cols-2">
                  {/* Fuzzy */}
                  <div className="rounded-xl border border-slate-200 p-5">
                    <h3 className="text-lg font-bold text-slate-900">
                      Algoritma 1: Logika Fuzzy (Kalibrasi Usia)
                    </h3>
                    <p className="mt-2 text-base text-slate-600">
                      Input usia: <strong>{age}</strong>. Derajat keanggotaan hasil
                      fuzzification:
                    </p>
                    <div className="mt-3 space-y-2">
                      {fuzzy.memberships.map((m) => (
                        <div key={m.label}>
                          <div className="flex justify-between text-sm font-medium text-slate-700">
                            <span>{m.label}</span>
                            <span>{m.mu.toFixed(2)}</span>
                          </div>
                          <div className="h-3 w-full rounded-full bg-slate-200">
                            <div
                              className="h-3 rounded-full bg-sky-600 transition-all"
                              style={{ width: `${m.mu * 100}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                    <table className="mt-4 w-full text-sm">
                      <thead>
                        <tr className="text-left text-slate-500">
                          <th className="py-1">Band</th>
                          <th className="py-1">μ Muda</th>
                          <th className="py-1">μ Dewasa</th>
                          <th className="py-1">μ Lanjut</th>
                          <th className="py-1 text-right">Hasil (dB)</th>
                        </tr>
                      </thead>
                      <tbody className="text-slate-800">
                        {fuzzy.bandDetails.map((b, i) => (
                          <tr key={b.freq} className="border-t border-slate-100">
                            <td className="py-1">{BAND_LABELS[i]}</td>
                            <td className="py-1">{b.muMuda.toFixed(2)}</td>
                            <td className="py-1">{b.muDewasa.toFixed(2)}</td>
                            <td className="py-1">{b.muLanjut.toFixed(2)}</td>
                            <td className="py-1 text-right font-semibold">
                              {b.centroid > 0 ? '+' : ''}
                              {b.centroid.toFixed(2)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <p className="mt-3 text-sm text-slate-500">
                      Defuzzification memakai rata-rata tertimbang (metode centroid)
                      dari keluaran aturan yang terpangkas (clipping) oleh derajat
                      keanggotaan.
                    </p>
                  </div>

                  {/* ML */}
                  <div className="rounded-xl border border-slate-200 p-5 lg:col-span-2">
                    <h3 className="text-lg font-bold text-slate-900">
                      Algoritma 3: Neural Network (Machine Learning)
                    </h3>
                    {model ? (
                      <p className="mt-2 text-base text-slate-600">
                        Model MLP 1 → {model.config.hiddenUnits} → {model.config.hiddenUnits} → 8
                        dilatih {model.epochsRun} epoch (backpropagation + Adam, loss MSE) dari{' '}
                        {model.datasetSize} audiogram. Bobot epoch terbaik ({model.bestEpoch}) dipakai.
                        Galat uji {model.testMaeDb.toFixed(2)} dB vs {model.naiveTestMaeDb.toFixed(2)} dB
                        untuk tebakan rata-rata.{' '}
                        {baselineSource === 'ml'
                          ? 'Prediksinya menjadi garis dasar sesi ini.'
                          : 'Model ini dilatih setelah kalibrasi, jadi belum dipakai di sesi ini; tekan Reset atau kalibrasi ulang.'}
                      </p>
                    ) : (
                      <p className="mt-2 text-base text-slate-600">
                        Belum ada model yang dilatih. Latih model di bagian "Latih Model AI"
                        di atas, lalu kalibrasi ulang.
                      </p>
                    )}
                  </div>

                  {/* GA */}
                  <div className="rounded-xl border border-slate-200 p-5">
                    <h3 className="text-lg font-bold text-slate-900">
                      Algoritma 2: Algoritma Genetika (Tuning Preferensi)
                    </h3>
                    <div className="mt-3 grid grid-cols-3 gap-3 text-center">
                      <Stat label="Generasi" value={String(ga.generation)} />
                      <Stat label="Ukuran populasi" value={String(POPULATION_SIZE)} />
                      <Stat
                        label="Kebugaran terbaik"
                        value={ga.bestFitness.toFixed(1)}
                      />
                    </div>
                    <p className="mt-4 text-sm font-semibold text-slate-700">
                      Kromosom terbaik saat ini (dB):
                    </p>
                    <div className="mt-1 grid grid-cols-4 gap-2 text-sm sm:grid-cols-8">
                      {currentGains.map((g, i) => (
                        <div
                          key={i}
                          className="rounded-lg bg-slate-100 p-2 text-center"
                        >
                          <div className="text-xs text-slate-500">
                            {BAND_LABELS[i]}
                          </div>
                          <div className="font-bold text-sky-800">
                            {g > 0 ? '+' : ''}
                            {g.toFixed(1)}
                          </div>
                        </div>
                      ))}
                    </div>
                    <p className="mt-4 text-sm font-semibold text-slate-700">
                      Riwayat evolusi:
                    </p>
                    <ul className="mt-1 max-h-56 space-y-2 overflow-y-auto text-sm text-slate-700">
                      {ga.log.map((entry, i) => (
                        <li
                          key={i}
                          className="rounded-lg bg-amber-50 px-3 py-2 ring-1 ring-amber-100"
                        >
                          <span className="font-semibold">
                            {entry.feedback === 'init'
                              ? 'Inisialisasi'
                              : FEEDBACK_OPTIONS.find((f) => f.id === entry.feedback)
                                  ?.label}{' '}
                            (Gen. {entry.generation}):
                          </span>{' '}
                          {entry.message}
                        </li>
                      ))}
                    </ul>
                  </div>
                  <div className="rounded-xl border border-slate-200 p-5">
                    <SourceCodePanel />
                  </div>
                </div>
              )}
            </section>
          </>
        )}

        {/* Status & errors */}
        {status && !error && (
          <div className="mt-6 rounded-xl border-2 border-emerald-300 bg-emerald-50 p-4 text-lg text-emerald-900">
            {status}
          </div>
        )}
        {error && (
          <div className="mt-6 flex items-start gap-3 rounded-xl border-2 border-red-300 bg-red-50 p-4 text-lg text-red-900">
            <AlertTriangle className="mt-0.5 h-6 w-6 shrink-0" />
            {error}
          </div>
        )}

        <footer className="mt-12 pb-6 text-center text-base text-slate-500">
          HarmoniAI - Tugas Akhir: Penyetel EQ Adaptif Usia dengan Neural Network, Logika Fuzzy &amp;
          Algoritma Genetika. Data acuan: dataset klasifikasi audiogram gangguan
          pendengaran (Kaggle).
        </footer>
      </div>
    </div>
  );
}

function Section(props: {
  number: number | string;
  title: string;
  description: string;
  children: React.ReactNode;
}) {
  return (
    <section className="mb-6 rounded-2xl bg-white p-6 shadow-md sm:p-8">
      <div className="mb-4 flex items-start gap-4">
        <span className="flex h-12 w-12 shrink-0 items-center justify-center rounded-full bg-sky-700 text-2xl font-bold text-white">
          {props.number}
        </span>
        <div>
          <h2 className="text-2xl font-bold leading-tight text-slate-900 sm:text-3xl">
            {props.title}
          </h2>
          <p className="mt-1 text-lg leading-relaxed text-slate-600">
            {props.description}
          </p>
        </div>
      </div>
      {props.children}
    </section>
  );
}

function Stat(props: { label: string; value: string }) {
  return (
    <div className="rounded-lg bg-slate-100 p-3">
      <div className="text-xs uppercase tracking-wide text-slate-500">
        {props.label}
      </div>
      <div className="text-xl font-bold text-slate-900">{props.value}</div>
    </div>
  );
}
