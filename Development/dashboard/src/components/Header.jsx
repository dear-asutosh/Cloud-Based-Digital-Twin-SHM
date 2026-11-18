import React from 'react';
import { Activity, ShieldCheck, AlertTriangle, Cpu, CheckCircle2, XCircle } from 'lucide-react';

export default function Header({ backendHealth, selectedRun, currentPrediction, latency, onShowMetrics }) {
  const isHealthyPred = currentPrediction?.predicted_class === 0;

  return (
    <header className="bg-slate-900/90 backdrop-blur border-b border-slate-800 sticky top-0 z-30 px-6 py-4">
      <div className="max-w-7xl mx-auto flex flex-col md:flex-row md:items-center justify-between gap-4">
        {/* Title and Academic Context */}
        <div>
          <div className="flex items-center gap-3">
            <div className="p-2 bg-blue-600/20 border border-blue-500/40 rounded-lg text-blue-400">
              <Activity className="w-6 h-6 animate-pulse" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
                Cloud-Based Digital Twin SHM Prototype
                <span className="text-xs px-2.5 py-0.5 rounded-full font-semibold bg-blue-500/10 text-blue-400 border border-blue-500/20">
                  Protocol B
                </span>
              </h1>
              <p className="text-xs text-slate-400">
                Data-Driven Structural Health Monitoring Prototype | Random Forest Baseline | MCA Dissertation
              </p>
            </div>
          </div>
        </div>

        {/* Quick System Telemetry & Benchmark Controls */}
        <div className="flex items-center flex-wrap gap-3">
          {/* Backend Connection Pill */}
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-800/80 border border-slate-700/80 text-xs font-mono">
            <span className={`w-2.5 h-2.5 rounded-full ${backendHealth?.status === 'healthy' ? 'bg-emerald-500 animate-ping' : 'bg-rose-500'}`} />
            <span className="text-slate-300">
              {backendHealth?.status === 'healthy' ? 'Backend Online (FastAPI)' : 'Connecting to API...'}
            </span>
          </div>

          {/* Model Latency Pill */}
          {latency !== null && latency !== undefined && (
            <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800/80 border border-slate-700/80 text-xs font-mono text-slate-300">
              <Cpu className="w-3.5 h-3.5 text-blue-400" />
              <span>Inference: <strong className="text-white">{latency.toFixed(2)} ms</strong></span>
            </div>
          )}

          {/* Benchmark Modal Trigger */}
          <button
            onClick={onShowMetrics}
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-blue-600/20 hover:bg-blue-600/30 border border-blue-500/40 text-blue-300 text-xs font-semibold transition"
          >
            Historical Benchmark (73.28%)
          </button>
        </div>
      </div>
    </header>
  );
}

