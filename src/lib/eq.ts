// 8-band equalizer shared constants and helpers.

export const FREQ_BANDS = [32, 64, 250, 1000, 2000, 4000, 8000, 16000] as const;

export const BAND_LABELS = [
  '32 Hz',
  '64 Hz',
  '250 Hz',
  '1 kHz',
  '2 kHz',
  '4 kHz',
  '8 kHz',
  '16 kHz',
] as const;

export const GAIN_MIN = -12;
export const GAIN_MAX = 12;

export type EqGains = number[]; // 8 values in dB

export function cloneGains(gains: EqGains): EqGains {
  return gains.slice();
}

export function clampGain(v: number): number {
  return Math.min(GAIN_MAX, Math.max(GAIN_MIN, v));
}

export function clampGains(gains: EqGains): EqGains {
  return gains.map(clampGain);
}

export type ZoneKey = 'subBass' | 'bass' | 'mid' | 'treble';

export interface ZoneInfo {
  key: ZoneKey;
  label: string;
  range: string;
  color: string;
  explanation: string;
}

export const ZONES: ZoneInfo[] = [
  {
    key: 'subBass',
    label: 'Sub-Bass',
    range: '20 – 60 Hz',
    color: '#1d4ed8',
    explanation:
      'Getaran paling rendah yang lebih dirasakan daripada didengar, misalnya gema gendang atau bass ganda. Pada pengguna usia lanjut area ini biasanya masih terdengar baik, sehingga tidak perlu terlalu ditingkatkan agar telinga tidak cepat lelah.',
  },
  {
    key: 'bass',
    label: 'Bass',
    range: '60 – 300 Hz',
    color: '#0e7490',
    explanation:
      'Kehangatan dan ketebalan suara, berasal dari kontrebass, gitar bass, dan nada rendah piano. Jika terlalu besar, musik terdengar "mendem" atau tertutup; jika terlalu kecil, musik terdengar tipis.',
  },
  {
    key: 'mid',
    label: 'Vokal / Mid',
    range: '300 – 3.000 Hz',
    color: '#15803d',
    explanation:
      'Area suara vokal utama dan sebagian besar alat musik melodis. Ini zona paling penting untuk memahami lirik, sehingga penyesuaian kecil di sini langsung terasa pada kejelasan penyanyi.',
  },
  {
    key: 'treble',
    label: 'Treble',
    range: '3.000 – 20.000 Hz',
    color: '#b45309',
    explanation:
      'Kelenturan suara: hidungan simbal, napas vokal, dan detail string. Pendengaran frekuensi tinggi menurun seiring bertambahnya usia (presbycusis), sehingga kompensasi lembut di area ini membuat suara kembali terasa jelas tanpa tajam.',
  },
];

export function zoneForFreq(freq: number): ZoneInfo {
  if (freq < 60) return ZONES[0];
  if (freq < 300) return ZONES[1];
  if (freq < 3000) return ZONES[2];
  return ZONES[3];
}
