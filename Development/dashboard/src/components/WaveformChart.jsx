import React, { useRef, useEffect, useState } from 'react';
import { Activity, Layers, Maximize2 } from 'lucide-react';

export default function WaveformChart({ waveformData, channels, summaryFeatures, currentWindow }) {
  const canvasRef = useRef(null);
  const [selectedChannel, setSelectedChannel] = useState('AG01-z');

  // Key reference channels for quick switching
  const quickChannels = [
    { id: 'AG01-z', label: 'AG01-z (Pier South)' },
    { id: 'AG05-z', label: 'AG05-z (Mid-Span Vertical)' },
    { id: 'AG07-z', label: 'AG07-z (Mid-Span Quarter)' },
    { id: 'AG14-z', label: 'AG14-z (Pier North)' },
    { id: 'AG01-y', label: 'AG01-y (Transverse)' }
  ];

  // Draw waveform on canvas whenever selected channel or data updates
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;

    // Clear background
    ctx.fillStyle = '#060A10';
    ctx.fillRect(0, 0, width, height);

    // Draw grid lines
    ctx.strokeStyle = '#151E2E';
    ctx.lineWidth = 1;

    // Horizontal grid lines (amplitude)
    const numHGrid = 6;
    for (let i = 0; i <= numHGrid; i++) {
      const y = (height / numHGrid) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    // Vertical grid lines (time: 0s, 1s, 2s, 3s, 4s, 5s)
    for (let i = 0; i <= 5; i++) {
      const x = (width / 5) * i;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();

      // Time label
      ctx.fillStyle = '#475569';
      ctx.font = '10px JetBrains Mono, monospace';
      ctx.fillText(`${i}.0s`, Math.min(x + 4, width - 26), height - 6);
    }

    // Center zero line
    ctx.strokeStyle = '#2A3B53';
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.stroke();

    const dataPoints = waveformData?.[selectedChannel] || [];
    if (dataPoints.length === 0) {
      ctx.fillStyle = '#64748B';
      ctx.font = '12px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Awaiting vibration telemetry stream...', width / 2, height / 2);
      return;
    }

    // Determine scale dynamically with padding
    let maxAbs = 0;
    for (let i = 0; i < dataPoints.length; i++) {
      const absVal = Math.abs(dataPoints[i]);
      if (absVal > maxAbs) maxAbs = absVal;
    }
    if (maxAbs === 0) maxAbs = 0.01;
    const scaleY = (height / 2 - 20) / maxAbs;

    // Draw acceleration waveform line
    ctx.beginPath();
    ctx.strokeStyle = '#38BDF8'; // Sky blue
    ctx.lineWidth = 1.6;
    ctx.lineJoin = 'round';

    const stepX = width / (dataPoints.length - 1);
    for (let i = 0; i < dataPoints.length; i++) {
      const x = i * stepX;
      const y = height / 2 - dataPoints[i] * scaleY;
      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();

    // Subtle area fill under curve
    ctx.lineTo(width, height / 2);
    ctx.lineTo(0, height / 2);
    ctx.closePath();
    const gradient = ctx.createLinearGradient(0, 0, 0, height);
    gradient.addColorStop(0, 'rgba(56, 189, 248, 0.15)');
    gradient.addColorStop(0.5, 'rgba(56, 189, 248, 0.02)');
    gradient.addColorStop(1, 'rgba(56, 189, 248, 0.15)');
    ctx.fillStyle = gradient;
    ctx.fill();

    // Display amplitude limits on canvas
    ctx.fillStyle = '#94A3B8';
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`+${maxAbs.toFixed(4)} m/s²`, 8, 16);
    ctx.fillText(`-${maxAbs.toFixed(4)} m/s²`, 8, height - 20);
    ctx.fillText(`0.0000 m/s²`, 8, height / 2 - 4);
  }, [waveformData, selectedChannel]);

  // Compute live local statistics for selected channel
  const points = waveformData?.[selectedChannel] || [];
  let rms = 0;
  let peak = 0;
  if (points.length > 0) {
    let sumSq = 0;
    for (let p of points) {
      sumSq += p * p;
      if (Math.abs(p) > peak) peak = Math.abs(p);
    }
    rms = Math.sqrt(sumSq / points.length);
  }

  return (
    <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 shadow-sm">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
        <div className="flex items-center gap-2">
          <Activity className="w-4 h-4 text-sky-400" />
          <h2 className="text-sm font-semibold text-white">
            Sensor Vibration Waveform (5.0s Window, 500 Samples @ 100 Hz)
          </h2>
        </div>

        {/* Channel Selector Dropdown */}
        <div className="flex items-center gap-2 text-xs font-mono">
          <label className="text-slate-400">Sensor Channel:</label>
          <select
            value={selectedChannel}
            onChange={(e) => setSelectedChannel(e.target.value)}
            className="bg-slate-950 border border-slate-700 rounded px-2.5 py-1 text-sky-300 font-semibold focus:outline-none focus:ring-1 focus:ring-sky-500"
          >
            {(channels || []).map((ch) => (
              <option key={ch} value={ch}>
                {ch}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Quick Channel Pills */}
      <div className="flex flex-wrap items-center gap-1.5 mb-3">
        <span className="text-[11px] font-mono text-slate-500 mr-1 flex items-center gap-1">
          <Layers className="w-3 h-3" /> Quick Select:
        </span>
        {quickChannels.map((qc) => (
          <button
            key={qc.id}
            onClick={() => setSelectedChannel(qc.id)}
            className={`text-xs px-2.5 py-1 rounded transition font-mono ${
              selectedChannel === qc.id
                ? 'bg-sky-500/20 text-sky-300 border border-sky-500/40 font-semibold'
                : 'bg-slate-800/80 hover:bg-slate-800 text-slate-400 border border-transparent'
            }`}
          >
            {qc.label}
          </button>
        ))}
      </div>

      {/* Canvas Waveform Plot */}
      <div className="relative border border-slate-800 rounded-lg overflow-hidden bg-slate-950">
        <canvas
          ref={canvasRef}
          width={800}
          height={240}
          className="w-full h-[220px] block"
        />
      </div>

      {/* Waveform Telemetry Statistics Footer */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mt-3 pt-3 border-t border-slate-800 text-xs font-mono">
        <div className="bg-slate-950/60 p-2 rounded border border-slate-800/60">
          <span className="text-slate-400 block text-[10px]">RMS Acceleration:</span>
          <span className="text-white font-semibold">{rms.toFixed(5)} m/s²</span>
        </div>
        <div className="bg-slate-950/60 p-2 rounded border border-slate-800/60">
          <span className="text-slate-400 block text-[10px]">Peak Amplitude:</span>
          <span className="text-white font-semibold">{peak.toFixed(5)} m/s²</span>
        </div>
        <div className="bg-slate-950/60 p-2 rounded border border-slate-800/60">
          <span className="text-slate-400 block text-[10px]">Sampling Rate & Window:</span>
          <span className="text-white font-semibold">100.0 Hz (500 pts)</span>
        </div>
        <div className="bg-slate-950/60 p-2 rounded border border-slate-800/60">
          <span className="text-slate-400 block text-[10px]">Current Channel:</span>
          <span className="text-sky-300 font-semibold">{selectedChannel}</span>
        </div>
      </div>
    </div>
  );
}

