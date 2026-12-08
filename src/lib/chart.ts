// Frequency response chart renderer (20 Hz - 20 kHz, log axis) on HTML5
// canvas, with PNG download. Draws the final EQ curve, the age baseline,
// and frequency zone labels.

import { FREQ_BANDS, ZONES, type EqGains } from './eq';

export interface ChartSpec {
  gains: EqGains;
  baseline: EqGains;
  age: number;
  generation: number;
  satisfied: boolean;
}

const W = 1200;
const H = 700;
const PAD = { top: 60, right: 50, bottom: 90, left: 90 };
const F_MIN = 20;
const F_MAX = 20000;
const DB_RANGE = 18; // +/- dB shown on the axis

const TAU = 2 * Math.PI;

function interparticle(fr: number, gains: EqGains, i: number): number {
  // Cosine-interpolated response between adjacent peaking bands (dB).
  const f0 = FREQ_BANDS[i];
  const f1 = FREQ_BANDS[i + 1];
  const t = (Math.log(fr / f0) / Math.log(f1 / f0)) % 1;
  const tt = (1 - Math.cos(t * Math.PI)) / 2;
  return gains[i] * (1 - tt) + gains[i + 1] * tt;
}

/** Approximate combined magnitude response (dB) at frequency fr. */
export function responseAt(fr: number, gains: EqGains): number {
  if (fr <= FREQ_BANDS[0]) return gains[0];
  if (fr >= FREQ_BANDS[FREQ_BANDS.length - 1]) return gains[gains.length - 1];
  for (let i = 0; i < FREQ_BANDS.length - 1; i++) {
    if (fr >= FREQ_BANDS[i] && fr <= FREQ_BANDS[i + 1]) {
      return interparticle(fr, gains, i);
    }
  }
  return 0;
}

function xForFreq(fr: number): number {
  const t = Math.log(fr / F_MIN) / Math.log(F_MAX / F_MIN);
  return PAD.left + t * (W - PAD.left - PAD.right);
}

function yForDb(db: number): number {
  const t = (db + DB_RANGE) / (2 * DB_RANGE);
  return PAD.top + (1 - t) * (H - PAD.top - PAD.bottom);
}

function niceFreqLabel(fr: number): string {
  if (fr >= 1000) return `${fr / 1000}k`;
  return `${fr}`;
}

export function drawChart(canvas: HTMLCanvasElement, spec: ChartSpec): void {
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  // Background
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);

  // Title
  ctx.fillStyle = '#0f172a';
  ctx.font = 'bold 26px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(
    `Kurva Respon Frekuensi Akhir - HarmoniAI (Usia ${spec.age} th, Generasi ${spec.generation})`,
    W / 2,
    36
  );

  // Zone backgrounds
  const zoneSpans: [number, number, string, string][] = [
    [20, 60, '#eff6ff', ZONES[0].label],
    [60, 300, '#f0fdfa', ZONES[1].label],
    [300, 3000, '#f0fdf4', ZONES[2].label],
    [3000, 20000, '#fffbeb', ZONES[3].label],
  ];
  for (const [a, b, color] of zoneSpans) {
    ctx.fillStyle = color;
    ctx.fillRect(
      xForFreq(a),
      PAD.top,
      xForFreq(b) - xForFreq(a),
      H - PAD.top - PAD.bottom
    );
  }

  // Grid + axis labels
  ctx.font = '16px system-ui, sans-serif';
  const gridFreqs = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000];
  ctx.textAlign = 'center';
  for (const fr of gridFreqs) {
    const x = xForFreq(fr);
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, PAD.top);
    ctx.lineTo(x, H - PAD.bottom);
    ctx.stroke();
    ctx.fillStyle = '#475569';
    ctx.fillText(niceFreqLabel(fr), x, H - PAD.bottom + 26);
  }
  ctx.save();
  ctx.translate(28, H / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.font = 'bold 18px system-ui, sans-serif';
  ctx.fillText('Penguatan (dB)', 0, 0);
  ctx.restore();

  ctx.save();
  ctx.translate(W / 2, H - PAD.bottom + 60);
  ctx.font = 'bold 18px system-ui, sans-serif';
  ctx.fillText('Frekuensi (Hz, skala logaritmik)', 0, 0);
  ctx.restore();

  for (let db = -DB_RANGE; db <= DB_RANGE; db += 6) {
    const y = yForDb(db);
    ctx.strokeStyle = '#e2e8f0';
    ctx.beginPath();
    ctx.moveTo(PAD.left, y);
    ctx.lineTo(W - PAD.right, y);
    ctx.stroke();
    ctx.fillStyle = '#475569';
    ctx.font = '15px system-ui, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(`${db > 0 ? '+' : ''}${db}`, PAD.left - 12, y + 5);
  }

  // Age baseline (dashed)
  ctx.strokeStyle = '#94a3b8';
  ctx.lineWidth = 2;
  ctx.setLineDash([8, 6]);
  ctx.beginPath();
  for (let px = PAD.left; px <= W - PAD.right; px += 3) {
    const fr = F_MIN * Math.pow(F_MAX / F_MIN, (px - PAD.left) / (W - PAD.left - PAD.right));
    const y = yForDb(responseAt(fr, spec.baseline));
    if (px === PAD.left) ctx.moveTo(px, y);
    else ctx.lineTo(px, y);
  }
  ctx.stroke();
  ctx.setLineDash([]);

  // Final EQ curve (bold)
  ctx.strokeStyle = '#1d4ed8';
  ctx.lineWidth = 4;
  ctx.beginPath();
  for (let px = PAD.left; px <= W - PAD.right; px += 2) {
    const fr = F_MIN * Math.pow(F_MAX / F_MIN, (px - PAD.left) / (W - PAD.left - PAD.right));
    const y = yForDb(responseAt(fr, spec.gains));
    if (px === PAD.left) ctx.moveTo(px, y);
    else ctx.lineTo(px, y);
  }
  ctx.stroke();

  // Band markers on final curve
  for (let i = 0; i < FREQ_BANDS.length; i++) {
    const x = xForFreq(FREQ_BANDS[i]);
    const y = yForDb(spec.gains[i]);
    ctx.fillStyle = '#1d4ed8';
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, TAU);
    ctx.fill();
    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 13px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(
      `${spec.gains[i] > 0 ? '+' : ''}${spec.gains[i].toFixed(1)}`,
      x,
      y - 12
    );
  }

  // Zone labels at bottom of plot area
  ctx.font = 'bold 17px system-ui, sans-serif';
  for (const [a, b, , label] of zoneSpans) {
    const x = (xForFreq(a) + xForFreq(b)) / 2;
    ctx.fillStyle = '#334155';
    ctx.fillText(label, x, H - PAD.bottom - 10);
  }

  // Legend
  const legendY = PAD.top - 14;
  ctx.fillStyle = '#1d4ed8';
  ctx.fillRect(PAD.left, legendY - 8, 26, 5);
  ctx.fillStyle = '#0f172a';
  ctx.font = '15px system-ui, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText('Hasil akhir EQ (AI)', PAD.left + 34, legendY);
  ctx.fillStyle = '#94a3b8';
  ctx.fillRect(PAD.left + 210, legendY - 8, 26, 5);
  ctx.fillStyle = '#0f172a';
  ctx.fillText(
    `Garis dasar Logika Fuzzy (usia ${spec.age})`,
    PAD.left + 244,
    legendY
  );

  // Footer note
  ctx.fillStyle = '#64748b';
  ctx.font = 'italic 14px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(
    spec.satisfied
      ? 'Status: hasil terkunci (pengguna puas). Grafik menampilkan kurva final dari Algoritma Genetika.'
      : 'Status: pengaturan sementara - tekan "Sudah Pas & Nyaman (Puas)" untuk mengunci hasil.',
    W / 2,
    H - 22
  );
}

export function downloadChartPng(canvas: HTMLCanvasElement, age: number): void {
  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `harmoniai-grafik-eq-usia-${age}.png`;
    a.click();
    URL.revokeObjectURL(url);
  }, 'image/png');
}
