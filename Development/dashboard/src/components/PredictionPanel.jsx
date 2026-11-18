import React from 'react';
import { ShieldCheck, AlertTriangle, Cpu, CheckCircle2, XCircle, Info, HelpCircle } from 'lucide-react';

export default function PredictionPanel({ prediction, groundTruth }) {
  if (!prediction) {
    return (
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 text-center text-slate-500 font-mono text-xs">
        Awaiting telemetry window inference...
      </div>
    );
  }

  const isHealthy = prediction.predicted_class === 0;
  const isGroundHealthy = groundTruth?.binary_label === 0;
  const isMatch = prediction.is_correct;

  const probHealthy = (prediction.model_estimated_probability?.healthy * 100) || 0;
  const probDamaged = (prediction.model_estimated_probability?.damaged * 100) || 0;

  return (
    <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 shadow-sm space-y-4">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold text-white flex items-center gap-2">
          <Cpu className="w-4 h-4 text-blue-400" />
          <span>Real-Time Model Inference & Health Verdict</span>
        </h2>
        <span className="text-xs font-mono text-slate-400 flex items-center gap-1">
          Latency: <strong className="text-white">{prediction.inference_latency_ms?.toFixed(2)} ms</strong>
        </span>
      </div>

      {/* Primary Status Banner */}
      <div
        className={`p-4 rounded-xl border flex items-center justify-between transition-all ${
          isHealthy
            ? 'bg-emerald-950/40 border-emerald-500/50 text-emerald-300'
            : 'bg-rose-950/40 border-rose-500/50 text-rose-300'
        }`}
      >
        <div className="flex items-center gap-3">
          {isHealthy ? (
            <div className="p-2.5 rounded-lg bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
              <ShieldCheck className="w-7 h-7" />
            </div>
          ) : (
            <div className="p-2.5 rounded-lg bg-rose-500/20 text-rose-400 border border-rose-500/30">
              <AlertTriangle className="w-7 h-7" />
            </div>
          )}
          <div>
            <span className="text-[11px] font-mono tracking-wider uppercase opacity-80 block">
              Random Forest Verdict (Window Classification)
            </span>
            <div className="text-xl font-black tracking-tight text-white">
              {prediction.status}
            </div>
            <p className="text-xs text-slate-300 mt-0.5">
              {isHealthy
                ? 'Modal vibration features conform to baseline healthy bridge parameters.'
                : 'Vibrational anomaly detected — structural inspection recommended.'}
            </p>
          </div>
        </div>

        {/* Confidence Percentage */}
        <div className="text-right font-mono hidden sm:block">
          <span className="text-[10px] text-slate-400 block uppercase">Confidence</span>
          <span className="text-2xl font-bold text-white">
            {(prediction.confidence * 100).toFixed(1)}%
          </span>
        </div>
      </div>

      {/* Probability Bars (Model Estimated) */}
      <div className="space-y-2 bg-slate-950/80 p-3.5 rounded-lg border border-slate-800 text-xs font-mono">
        <div className="flex justify-between items-center text-slate-400">
          <span>Model-Estimated Probability Distribution:</span>
          <span className="text-[11px] text-slate-400">Random Forest Soft-Voting</span>
        </div>

        {/* P(Healthy) Bar */}
        <div>
          <div className="flex justify-between text-[11px] mb-1">
            <span className="text-emerald-400 font-semibold">P(Healthy / Undamaged):</span>
            <span className="text-emerald-300 font-bold">{probHealthy.toFixed(1)}%</span>
          </div>
          <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
            <div
              className="h-full bg-emerald-500 transition-all duration-300 rounded-full"
              style={{ width: `${probHealthy}%` }}
            />
          </div>
        </div>

        {/* P(Damaged) Bar */}
        <div>
          <div className="flex justify-between text-[11px] mb-1">
            <span className="text-rose-400 font-semibold">P(Damaged / Anomaly):</span>
            <span className="text-rose-300 font-bold">{probDamaged.toFixed(1)}%</span>
          </div>
          <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
            <div
              className="h-full bg-rose-500 transition-all duration-300 rounded-full"
              style={{ width: `${probDamaged}%` }}
            />
          </div>
        </div>
      </div>

      {/* Research Ground-Truth Verification (Visually Separated) */}
      {groundTruth && (
        <div className="bg-slate-950/90 border border-slate-800/90 rounded-lg p-3.5 text-xs font-mono">
          <div className="flex items-center justify-between border-b border-slate-800/80 pb-2 mb-2">
            <span className="text-[11px] font-bold text-slate-400 flex items-center gap-1.5 uppercase tracking-wide">
              <Info className="w-3.5 h-3.5 text-amber-400" />
              Research Ground-Truth Audit
            </span>
            <span className={`px-2 py-0.5 rounded text-[11px] font-bold flex items-center gap-1 ${
              isMatch
                ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30'
                : 'bg-rose-500/20 text-rose-400 border border-rose-500/30'
            }`}>
              {isMatch ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
              {isMatch ? 'ACCURATE WINDOW PREDICTION' : 'DISCREPANCY (CONFUSED WINDOW)'}
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 text-slate-300">
            <div>
              <span className="text-slate-400 block text-[10px]">Actual Structural State:</span>
              <strong className={isGroundHealthy ? 'text-emerald-400' : 'text-rose-400'}>
                {groundTruth.class_name} ({groundTruth.damage_state})
              </strong>
            </div>
            <div>
              <span className="text-slate-400 block text-[10px]">Operational Confounder:</span>
              <span className="text-white">
                Train Crossing: <strong>{groundTruth.train_passing}</strong>
              </span>
            </div>
            <div>
              <span className="text-slate-400 block text-[10px]">Evaluation Category:</span>
              <span className="text-slate-300">
                {isGroundHealthy && !isHealthy && 'False Positive (False Alarm)'}
                {!isGroundHealthy && isHealthy && 'False Negative (Missed Anomaly)'}
                {isGroundHealthy && isHealthy && 'True Negative (Confirmed Normal)'}
                {!isGroundHealthy && !isHealthy && 'True Positive (Confirmed Damage)'}
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Academic Disclaimer */}
      <div className="text-[11px] text-slate-400 bg-slate-950/40 p-2.5 rounded border border-slate-800/50 flex items-start gap-2">
        <HelpCircle className="w-4 h-4 text-slate-400 shrink-0 mt-0.5" />
        <span>
          <strong>Academic Prototype Disclaimer:</strong> Status represents an algorithmic classification derived from recorded HBTA benchmark data for MCA dissertation evaluation; it is not a certified structural engineering safety signoff.
        </span>
      </div>
    </div>
  );
}

