// Source code viewer: lets students copy the full TypeScript source of the
// AI algorithms directly from the app (for reports / live demos).

import { useEffect, useState } from 'react';
import { Check, Copy, FileCode2 } from 'lucide-react';

// Vite raw imports: each file is inlined as a string at build time.
import eqSrc from '@/lib/eq.ts?raw';
import fuzzySrc from '@/lib/fuzzy.ts?raw';
import geneticSrc from '@/lib/genetic.ts?raw';
import mlSrc from '@/lib/ml.ts?raw';
import datasetSrc from '@/lib/dataset.ts?raw';
import audioSrc from '@/lib/audio.ts?raw';
import chartSrc from '@/lib/chart.ts?raw';
import appSrc from '@/App.tsx?raw';

const FILES: { name: string; label: string; code: string }[] = [
  { name: 'eq.ts', label: 'Konstanta 8 band EQ & zona frekuensi', code: eqSrc },
  { name: 'fuzzy.ts', label: 'Algoritma 1: Logika Fuzzy', code: fuzzySrc },
  { name: 'genetic.ts', label: 'Algoritma 2: Algoritma Genetika', code: geneticSrc },
  { name: 'ml.ts', label: 'Algoritma 3: Training Neural Network (ML)', code: mlSrc },
  { name: 'dataset.ts', label: 'Acuan dataset audiogram (benchmark)', code: datasetSrc },
  { name: 'audio.ts', label: 'Mesin Web Audio & ekspor WAV', code: audioSrc },
  { name: 'chart.ts', label: 'Grafik respon frekuensi (Canvas)', code: chartSrc },
  { name: 'App.tsx', label: 'Antarmuka utama (React)', code: appSrc },
];

export default function SourceCodePanel() {
  const [activeIdx, setActiveIdx] = useState(1); // default: fuzzy.ts
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) return;
    const id = window.setTimeout(() => setCopied(false), 2000);
    return () => window.clearTimeout(id);
  }, [copied]);

  const file = FILES[activeIdx];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(file.code);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };

  const handleCopyAll = async () => {
    try {
      const all = FILES.map((f) => `// ===== ${f.name} =====\n${f.code}`).join('\n\n');
      await navigator.clipboard.writeText(all);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="rounded-xl border border-slate-200 p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="flex items-center gap-2 text-lg font-bold text-slate-900">
          <FileCode2 className="h-5 w-5 text-sky-700" />
          Kode Sumber (Dapat Disalin)
        </h3>
        <button
          onClick={() => void handleCopyAll()}
          className="rounded-lg bg-sky-700 px-4 py-2 text-sm font-semibold text-white transition hover:bg-sky-800"
        >
          Salin Semua File
        </button>
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        {FILES.map((f, i) => (
          <button
            key={f.name}
            onClick={() => setActiveIdx(i)}
            className={`rounded-lg px-3 py-1.5 text-sm font-semibold transition ${
              i === activeIdx
                ? 'bg-sky-700 text-white'
                : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
            }`}
          >
            {f.name}
          </button>
        ))}
      </div>
      <p className="mt-2 text-sm text-slate-500">{file.label}</p>
      <div className="relative mt-2">
        <button
          onClick={() => void handleCopy()}
          className="absolute right-2 top-2 flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-slate-700"
        >
          {copied ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
          {copied ? 'Tersalin!' : 'Salin File Ini'}
        </button>
        <pre className="max-h-96 overflow-auto rounded-lg bg-slate-900 p-4 text-left text-xs leading-relaxed text-slate-100">
          <code>{file.code}</code>
        </pre>
      </div>
    </div>
  );
}
