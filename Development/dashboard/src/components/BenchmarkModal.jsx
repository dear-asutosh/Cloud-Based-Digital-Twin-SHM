import React from 'react';
import { X, Award, CheckCircle2, ShieldAlert, Cpu, Database, BookOpen } from 'lucide-react';

export default function BenchmarkModal({ isOpen, onClose }) {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4 overflow-y-auto">
      <div className="bg-slate-900 border border-slate-800 rounded-2xl max-w-2xl w-full p-6 shadow-2xl relative my-8">
        {/* Close Button */}
        <button
          onClick={onClose}
          className="absolute top-4 right-4 p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition"
        >
          <X className="w-5 h-5" />
        </button>

        {/* Modal Header */}
        <div className="flex items-center gap-3 mb-5 border-b border-slate-800 pb-4">
          <div className="p-2.5 rounded-xl bg-blue-600/20 text-blue-400 border border-blue-500/30">
            <Award className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-white">
              Verified Historical Benchmark Metrics
            </h2>
            <p className="text-xs text-slate-400">
              Protocol B Locked Partition | Random Forest ClassBalanced Baseline | Phase 2 & 3 Research
            </p>
          </div>
        </div>

        {/* Primary Metrics Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-5 font-mono">
          <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 text-center">
            <span className="text-[11px] text-slate-400 block uppercase">Accuracy</span>
            <span className="text-2xl font-black text-blue-400">73.28%</span>
            <span className="text-[10px] text-slate-400 block">1,004 / 1,370 Windows</span>
          </div>
          <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 text-center">
            <span className="text-[11px] text-slate-400 block uppercase">Macro-F1</span>
            <span className="text-2xl font-black text-emerald-400">52.68%</span>
            <span className="text-[10px] text-slate-400 block">Unweighted Class Avg</span>
          </div>
          <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 text-center">
            <span className="text-[11px] text-slate-400 block uppercase">Damage Recall</span>
            <span className="text-2xl font-black text-purple-400">90.26%</span>
            <span className="text-[10px] text-slate-400 block">954 / 1,057 Damaged</span>
          </div>
          <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 text-center">
            <span className="text-[11px] text-slate-400 block uppercase">Run Accuracy</span>
            <span className="text-2xl font-black text-amber-400">70.0%</span>
            <span className="text-[10px] text-slate-400 block">7 / 10 Runs (Majority)</span>
          </div>
        </div>

        {/* Confusion Matrix Display */}
        <div className="mb-5 bg-slate-950 p-4 rounded-xl border border-slate-800 font-mono text-xs">
          <h3 className="text-xs font-semibold text-white uppercase tracking-wider mb-3">
            Protocol B Window-Level Confusion Matrix (1,370 Windows)
          </h3>
          <div className="grid grid-cols-2 gap-3 text-center">
            <div className="bg-slate-900/90 p-3 rounded-lg border border-emerald-500/30">
              <span className="text-[11px] text-slate-400 block">True Negatives (TN)</span>
              <span className="text-xl font-bold text-emerald-400">50</span>
              <span className="text-[10px] text-slate-400 block">Healthy correctly identified</span>
            </div>
            <div className="bg-slate-900/90 p-3 rounded-lg border border-rose-500/30">
              <span className="text-[11px] text-slate-400 block">False Positives (FP)</span>
              <span className="text-xl font-bold text-rose-400">263</span>
              <span className="text-[10px] text-slate-400 block">Healthy mistaken as damaged</span>
            </div>
            <div className="bg-slate-900/90 p-3 rounded-lg border border-rose-500/30">
              <span className="text-[11px] text-slate-400 block">False Negatives (FN)</span>
              <span className="text-xl font-bold text-rose-400">103</span>
              <span className="text-[10px] text-slate-400 block">Damaged missed as healthy</span>
            </div>
            <div className="bg-slate-900/90 p-3 rounded-lg border border-emerald-500/30">
              <span className="text-[11px] text-slate-400 block">True Positives (TP)</span>
              <span className="text-xl font-bold text-emerald-400">954</span>
              <span className="text-[10px] text-slate-400 block">Damaged correctly detected</span>
            </div>
          </div>
        </div>

        {/* Academic Partition Metadata */}
        <div className="bg-slate-950/60 p-3.5 rounded-lg border border-slate-800/80 text-xs font-mono space-y-1.5 text-slate-300 mb-5">
          <div className="flex justify-between">
            <span className="text-slate-400">Evaluation Protocol:</span>
            <span>Protocol B (No run overlap, strictly held out)</span>
          </div>
          <div className="flex justify-between">
            <span className="text-slate-400">Training Partition:</span>
            <span>40 Physical Runs (10,932 windows, 50% stride)</span>
          </div>
          <div className="flex justify-between">
            <span className="text-slate-400">Testing Partition:</span>
            <span>10 Physical Runs (1,370 windows, 0% stride)</span>
          </div>
          <div className="flex justify-between">
            <span className="text-slate-400">Feature Dimensions:</span>
            <span>288 features (16 channels × 18 time/frequency metrics)</span>
          </div>
          <div className="flex justify-between">
            <span className="text-slate-400">Preprocessing Scaler:</span>
            <span>StandardScaler (fitted strictly on 10,932 training windows)</span>
          </div>
        </div>

        {/* Footer info */}
        <div className="flex justify-end">
          <button
            onClick={onClose}
            className="px-5 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white font-semibold text-xs transition"
          >
            Close Benchmark Report
          </button>
        </div>
      </div>
    </div>
  );
}

