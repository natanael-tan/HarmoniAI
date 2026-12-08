// Web Audio engine: built-in warm instrumental music generator, an 8-band
// peaking EQ chain, and an OfflineAudioContext renderer for WAV export.

import { FREQ_BANDS, type EqGains } from './eq';

// --- Built-in music -------------------------------------------------------

export interface BuiltinHandles {
  stop: () => void;
  /** Seconds elapsed since the (offset) start. */
  getPosition: () => number;
  readonly isStopped: boolean;
}

/** The built-in piece repeats every 4 bars of 3.2 s (chord cycle). */
export const BUILTIN_BAR_DURATION = 3.2;
export const BUILTIN_LOOP_BARS = 4;
export const BUILTIN_LOOP_DURATION = BUILTIN_BAR_DURATION * BUILTIN_LOOP_BARS;

/**
 * A warm, gentle instrumental loop: a chord pad (triangle + sine partials),
 * a slow melody line, and a soft bass pulse. Loops until stopped.
 * `startAt` (seconds) snaps the start to the nearest chord-cycle position.
 * Returns a handle so the app can schedule the stop.
 */
export function startBuiltinMusic(
  ctx: AudioContext,
  destination: AudioNode,
  opts?: { onLoop?: () => void; startAt?: number }
): BuiltinHandles {
  const onLoop = opts?.onLoop;
  const startAt = opts?.startAt ?? 0;
  const master = ctx.createGain();
  master.gain.value = 0.9;
  master.connect(destination);

  const reverbish = ctx.createBiquadFilter();
  reverbish.type = 'lowpass';
  reverbish.frequency.value = 5200;
  reverbish.connect(master);

  // Warm chord progression: C - Am - F - G (Hz values in octave 3/4).
  const chords: number[][] = [
    [130.81, 196.0, 261.63, 329.63], // C
    [110.0, 164.81, 220.0, 261.63], // Am
    [87.31, 174.61, 220.0, 261.63], // F
    [98.0, 146.83, 196.0, 246.94], // G
  ];
  const melody = [
    [523.25, 659.25, 783.99, 659.25],
    [440.0, 523.25, 659.25, 523.25],
    [349.23, 523.25, 698.46, 523.25],
    [392.0, 493.88, 587.33, 783.99],
  ];

  const barDur = 3.2; // seconds per chord
  let stopped = false;
  // Wall-clock position tracking so the UI can show and seek a position.
  let startedAt = 0;
  let pausedOffset = 0;
  let timer: number | undefined;

  const playBar = (startTime: number, bar: number) => {
    if (stopped) return;
    const chord = chords[bar % chords.length];
    const notes = melody[bar % melody.length];

    // Pad: each chord tone as triangle + quiet sine octave harmonic.
    chord.forEach((freq, i) => {
      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.value = freq;

      const harm = ctx.createOscillator();
      harm.type = 'sine';
      harm.frequency.value = freq * 2;

      const g = ctx.createGain();
      const hg = ctx.createGain();
      const t0 = startTime;
      g.gain.setValueAtTime(0, t0);
      g.gain.linearRampToValueAtTime(0.11 - i * 0.015, t0 + 0.6);
      g.gain.setValueAtTime(0.11 - i * 0.015, t0 + barDur - 1.0);
      g.gain.linearRampToValueAtTime(0.0, t0 + barDur);

      hg.gain.setValueAtTime(0, t0);
      hg.gain.linearRampToValueAtTime(0.025, t0 + 0.8);
      hg.gain.linearRampToValueAtTime(0.0, t0 + barDur);

      osc.connect(g).connect(reverbish);
      harm.connect(hg).connect(reverbish);
      osc.start(t0);
      harm.start(t0);
      osc.stop(t0 + barDur + 0.1);
      harm.stop(t0 + barDur + 0.1);
    });

    // Melody: soft sine with gentle vibrato-like gain swells.
    notes.forEach((freq, i) => {
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = freq;
      const g = ctx.createGain();
      const t0 = startTime + i * (barDur / 4);
      const noteDur = barDur / 4 * 0.9;
      g.gain.setValueAtTime(0, t0);
      g.gain.linearRampToValueAtTime(0.16, t0 + 0.12);
      g.gain.linearRampToValueAtTime(0.06, t0 + noteDur * 0.6);
      g.gain.linearRampToValueAtTime(0, t0 + noteDur);
      osc.connect(g).connect(reverbish);
      osc.start(t0);
      osc.stop(t0 + noteDur + 0.05);
    });

    // Soft bass pulse on beat 1.
    const bass = ctx.createOscillator();
    bass.type = 'sine';
    bass.frequency.value = chord[0] / 2;
    const bg = ctx.createGain();
    bg.gain.setValueAtTime(0, startTime);
    bg.gain.linearRampToValueAtTime(0.2, startTime + 0.1);
    bg.gain.exponentialRampToValueAtTime(0.01, startTime + barDur * 0.8);
    bass.connect(bg).connect(reverbish);
    bass.start(startTime);
    bass.stop(startTime + barDur);
  };

  const schedule = (from: number, bar: number) => {
    const loopBars = 8;
    for (let i = 0; i < loopBars; i++) {
      playBar(from + i * barDur, (bar + i) % 4);
    }
    timer = window.setTimeout(() => {
      if (stopped) return;
      onLoop?.();
      schedule(from + loopBars * barDur, (bar + loopBars) % 4);
    }, loopBars * barDur * 1000 - 250);
  };

  // Start offset is expressed in whole chord bars so the music always
  // enters on a chord change (the "minute 1 -> minute 2" style jump).
  const startOffsetBars = Math.floor(startAt / barDur);
  const offsetTime = startOffsetBars * barDur;
  startedAt = ctx.currentTime + 0.1 - offsetTime;
  pausedOffset = offsetTime;

  schedule(ctx.currentTime + 0.1, startOffsetBars);

  return {
    stop: () => {
      stopped = true;
      if (timer !== undefined) window.clearTimeout(timer);
      pausedOffset = ctx.currentTime - startedAt;
      master.gain.setValueAtTime(master.gain.value, ctx.currentTime);
      master.gain.linearRampToValueAtTime(0, ctx.currentTime + 0.2);
      window.setTimeout(() => master.disconnect(), 400);
    },
    getPosition: () => (stopped ? pausedOffset : ctx.currentTime - startedAt),
    get isStopped() {
      return stopped;
    },
  };
}

// --- Live EQ chain ---------------------------------------------------------

export interface EqChain {
  input: GainNode;
  output: GainNode;
  filters: BiquadFilterNode[];
  analyser: AnalyserNode;
  applyGains: (gains: EqGains) => void;
}

export function buildEqChain(ctx: AudioContext): EqChain {
  const input = ctx.createGain();
  const output = ctx.createGain();
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 2048;
  analyser.smoothingTimeConstant = 0.8;

  const filters = FREQ_BANDS.map((freq, i) => {
    const f = ctx.createBiquadFilter();
    f.type = 'peaking';
    f.frequency.value = freq;
    f.Q.value = i === 0 || i === FREQ_BANDS.length - 1 ? 0.9 : 1.1;
    f.gain.value = 0;
    return f;
  });

  // Chain input -> f1 -> ... -> f8 -> output, plus a tap to the analyser.
  let node: AudioNode = input;
  for (const f of filters) {
    node.connect(f);
    node = f;
  }
  node.connect(output);
  output.connect(analyser);

  const applyGains = (gains: EqGains) => {
    filters.forEach((f, i) => {
      f.gain.setTargetAtTime(gains[i], ctx.currentTime, 0.08);
    });
  };

  return { input, output, filters, analyser, applyGains };
}

// --- Offline render + WAV export ------------------------------------------

export interface RenderOptions {
  sourceBuffer: AudioBuffer;
  gains: EqGains;
  /** true = apply EQ, false = original audio */
  withEq: boolean;
  seconds?: number;
  /** true = render the whole track from start to end. */
  full?: boolean;
}

/** Render a sample (or the whole track) through (or without) the EQ filters offline. */
export async function renderProcessedSample(opts: RenderOptions): Promise<AudioBuffer> {
  const { sourceBuffer, gains, withEq, seconds = 10, full = false } = opts;
  const sampleRate = sourceBuffer.sampleRate;
  const length = full
    ? sourceBuffer.length
    : Math.min(Math.floor(seconds * sampleRate), sourceBuffer.length);
  const offsetStart = full
    ? 0
    : Math.min(
        Math.max(0, sourceBuffer.length - length),
        Math.floor(sampleRate * 0.5) // skip potential silence at the very start
      );
  const ctx = new OfflineAudioContext(2, length, sampleRate);

  const src = ctx.createBufferSource();
  src.buffer = sourceBuffer;

  let node: AudioNode = src;
  if (withEq) {
    for (let i = 0; i < FREQ_BANDS.length; i++) {
      const f = ctx.createBiquadFilter();
      f.type = 'peaking';
      f.frequency.value = FREQ_BANDS[i];
      f.Q.value = i === 0 || i === FREQ_BANDS.length - 1 ? 0.9 : 1.1;
      f.gain.value = gains[i];
      node.connect(f);
      node = f;
    }
  }
  node.connect(ctx.destination);
  src.start(0, offsetStart / sampleRate);
  return ctx.startRendering();
}

/** Encode an AudioBuffer to a 16-bit PCM WAV blob. */
export function audioBufferToWav(buffer: AudioBuffer): Blob {
  const numCh = Math.min(2, buffer.numberOfChannels);
  const len = buffer.length;
  const sampleRate = buffer.sampleRate;
  const bytesPerSample = 2;
  const blockAlign = numCh * bytesPerSample;
  const dataSize = len * blockAlign;
  const ab = new ArrayBuffer(44 + dataSize);
  const view = new DataView(ab);

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numCh, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  const channels: Float32Array[] = [];
  for (let c = 0; c < numCh; c++) channels.push(buffer.getChannelData(c));

  let off = 44;
  for (let i = 0; i < len; i++) {
    for (let c = 0; c < numCh; c++) {
      const s = Math.max(-1, Math.min(1, channels[c][i]));
      view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      off += 2;
    }
  }
  return new Blob([ab], { type: 'audio/wav' });
}

/** Decode an uploaded audio file to an AudioBuffer using a scratch context. */
export async function decodeUploadedFile(file: File): Promise<AudioBuffer> {
  const scratch = new AudioContext();
  try {
    const arr = await file.arrayBuffer();
    return await scratch.decodeAudioData(arr);
  } finally {
    void scratch.close();
  }
}
