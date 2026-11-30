import React from 'react';
import { Database, ShieldCheck, AlertTriangle, Train, Wind, Compass } from 'lucide-react';

export default function RunSelector({ runs, selectedRunId, onSelectRun, disabled }) {
  const selected = runs.find(r => r.run_id === selectedRunId);

  return (
    <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 shadow-sm">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-white">
          <Database className="w-4 h-4 text-blue-400" />
          <span>Protocol B Held-Out Physical Run Selector</span>
        </div>
        <span className="text-xs font-mono text-slate-400">
          Locked Evaluation Partition (10 Independent Runs)
        </span>
      </div>

      {/* Dropdown selector */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="md:col-span-2">
          <label className="block text-xs font-medium text-slate-400 mb-1.5">
            Select Physical Test Recording (Simulated Stream Source):
          </label>
          <select
            value={selectedRunId || ''}
            onChange={(e) => onSelectRun(e.target.value)}
            disabled={disabled}
            className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3.5 py-2.5 text-sm text-white focus:outline-none focus:ring-2 focus:ring-blue-500 font-mono disabled:opacity-50"
          >
            <optgroup label="Healthy Baseline Runs (Undamaged Structure - Class 0)">
              {runs.filter(r => r.ground_truth_label === 0).map(r => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} — {r.category} ({r.total_windows} windows, {r.duration_sec}s)
                </option>
              ))}
            </optgroup>
            <optgroup label="Damaged Structure Runs (Damage States DS1 - DS8 - Class 1)">
              {runs.filter(r => r.ground_truth_label === 1).map(r => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} — {r.damage_state} ({r.category}) ({r.total_windows} windows)
                </option>
              ))}
            </optgroup>
          </select>
        </div>

        {/* Selected Run Quick Metadata Card */}
        {selected && (
          <div className="bg-slate-950/70 border border-slate-800/80 rounded-lg p-3 text-xs flex flex-col justify-center space-y-1.5 font-mono">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Ground Truth:</span>
              <span className={`px-2 py-0.5 rounded font-bold ${selected.ground_truth_label === 0 ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30' : 'bg-rose-500/20 text-rose-400 border border-rose-500/30'}`}>
                {selected.ground_truth_label === 0 ? 'HEALTHY (0)' : `DAMAGED (1) [${selected.damage_state}]`}
              </span>
            </div>
            <div className="flex items-center justify-between text-slate-300">
              <span className="text-slate-400">Train Operational:</span>
              <span className="flex items-center gap-1 font-semibold">
                <Train className="w-3 h-3 text-slate-400" />
                {selected.train_passing === 'Yes' ? 'YES (Operational load)' : 'NO (Ambient/Quiet)'}
              </span>
            </div>
            <div className="flex items-center justify-between text-slate-300">
              <span className="text-slate-400">Windows & Duration:</span>
              <span>{selected.total_windows} windows ({selected.duration_sec} s)</span>
            </div>
            <div className="flex items-center justify-between text-slate-300">
              <span className="text-slate-400">Excitation Mode:</span>
              <span className="truncate max-w-[170px]" title={selected.mvs_mode}>{selected.mvs_mode}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

