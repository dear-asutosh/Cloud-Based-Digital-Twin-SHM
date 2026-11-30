import React from 'react';
import { BarChart3, PieChart, ShieldCheck, AlertTriangle, Scale, Target } from 'lucide-react';

export default function CumulativeStats({ history, totalWindowsInRun, groundTruth }) {
  const evaluatedCount = history.length;
  if (evaluatedCount === 0) {
    return null;
  }

  // Count predictions
  let countHealthy = 0;
  let countDamaged = 0;
  let truePositives = 0;
  let trueNegatives = 0;
  let falsePositives = 0;
  let falseNegatives = 0;

  for (let item of history) {
    const pred = item.predicted_class;
    const actual = item.ground_truth_label;

    if (pred === 0) countHealthy++;
    else countDamaged++;

    if (actual === 0 && pred === 0) trueNegatives++;
    else if (actual === 0 && pred === 1) falsePositives++;
    else if (actual === 1 && pred === 1) truePositives++;
    else if (actual === 1 && pred === 0) falseNegatives++;
  }

  const windowAccPct = evaluatedCount > 0
    ? (((truePositives + trueNegatives) / evaluatedCount) * 100).toFixed(1)
    : '0.0';

  // Majority vote diagnosis
  const majorityClass = countDamaged >= countHealthy ? 1 : 0;
  const isMajorityCorrect = groundTruth ? majorityClass === groundTruth.binary_label : true;

  return (
    <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 shadow-sm space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-white flex items-center gap-2">
          <BarChart3 className="w-4 h-4 text-purple-400" />
          <span>Cumulative Run Health Diagnosis (Streaming Aggregate)</span>
        </h2>
        <span className="text-xs font-mono text-slate-400">
          Processed: <strong className="text-white">{evaluatedCount}</strong> of {totalWindowsInRun} windows ({((evaluatedCount / totalWindowsInRun) * 100).toFixed(0)}%)
        </span>
      </div>

      {/* Majority-Vote Run Verdict Card */}
      <div className={`p-4 rounded-xl border flex flex-col sm:flex-row items-center justify-between gap-3 ${
        majorityClass === 0
          ? 'bg-emerald-950/30 border-emerald-500/40'
          : 'bg-rose-950/30 border-rose-500/40'
      }`}>
        <div className="flex items-center gap-3">
          <div className={`p-2.5 rounded-lg border ${
            majorityClass === 0
              ? 'bg-emerald-500/20 text-emerald-400 border-emerald-500/30'
              : 'bg-rose-500/20 text-rose-400 border-rose-500/30'
          }`}>
            <Scale className="w-6 h-6" />
          </div>
          <div>
            <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400 block">
              Cumulative Run Diagnosis (Majority-Voting Rule)
            </span>
            <div className={`text-lg font-bold ${majorityClass === 0 ? 'text-emerald-300' : 'text-rose-300'}`}>
              {majorityClass === 0 ? 'RUN VERDICT: HEALTHY' : 'RUN VERDICT: DAMAGE DETECTED'}
            </div>
            <p className="text-xs text-slate-300">
              {majorityClass === 0
                ? `${countHealthy} of ${evaluatedCount} windows classified as Healthy.`
                : `${countDamaged} of ${evaluatedCount} windows classified as Damaged.`}
            </p>
          </div>
        </div>

        {/* Comparison with Ground Truth */}
        {groundTruth && (
          <div className="text-right font-mono text-xs">
            <span className="text-slate-400 block text-[10px]">Run Diagnosis Match:</span>
            <span className={`px-2 py-0.5 rounded font-bold inline-block mt-0.5 ${
              isMajorityCorrect
                ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30'
                : 'bg-rose-500/20 text-rose-400 border border-rose-500/30'
            }`}>
              {isMajorityCorrect ? 'CORRECT RUN VERDICT' : 'INCORRECT RUN VERDICT'}
            </span>
          </div>
        )}
      </div>

      {/* Grid of Cumulative Metrics */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
        <div className="bg-slate-950/80 p-3 rounded-lg border border-slate-800">
          <span className="text-slate-400 block text-[11px]">Healthy Windows</span>
          <span className="text-xl font-bold text-emerald-400">{countHealthy}</span>
          <span className="text-[10px] text-slate-500 block">({((countHealthy / evaluatedCount) * 100).toFixed(1)}%)</span>
        </div>

        <div className="bg-slate-950/80 p-3 rounded-lg border border-slate-800">
          <span className="text-slate-400 block text-[11px]">Damaged Windows</span>
          <span className="text-xl font-bold text-rose-400">{countDamaged}</span>
          <span className="text-[10px] text-slate-500 block">({((countDamaged / evaluatedCount) * 100).toFixed(1)}%)</span>
        </div>

        <div className="bg-slate-950/80 p-3 rounded-lg border border-slate-800">
          <span className="text-slate-400 block text-[11px]">Window-Level Accuracy</span>
          <span className="text-xl font-bold text-white">{windowAccPct}%</span>
          <span className="text-[10px] text-slate-500 block">{truePositives + trueNegatives} / {evaluatedCount} correct</span>
        </div>

        <div className="bg-slate-950/80 p-3 rounded-lg border border-slate-800">
          <span className="text-slate-400 block text-[11px]">Error Breakdown</span>
          <div className="text-[11px] text-slate-300 mt-1 space-y-0.5">
            <div>FP (False Alarms): <strong className="text-amber-400">{falsePositives}</strong></div>
            <div>FN (Missed): <strong className="text-amber-400">{falseNegatives}</strong></div>
          </div>
        </div>
      </div>

      <div className="text-[11px] text-slate-400 italic font-mono">
        * Note: Run-level majority-vote aggregates window-level predictions over the entire stream, smoothing out transient operational noise (e.g. train crossings).
      </div>
    </div>
  );
}

