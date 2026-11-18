import React from 'react';
import { Play, Pause, SkipBack, SkipForward, RotateCcw, FastForward, Radio } from 'lucide-react';

export default function PlaybackControls({
  isPlaying,
  onTogglePlay,
  currentWindow,
  totalWindows,
  onSeek,
  onPrev,
  onNext,
  onReset,
  playbackSpeed,
  onChangeSpeed,
  disabled
}) {
  const speeds = [0.5, 1.0, 2.0, 5.0];
  const currentTimeSec = (currentWindow * 5.0).toFixed(1);
  const totalDurationSec = (totalWindows * 5.0).toFixed(1);
  const progressPct = totalWindows > 0 ? ((currentWindow / (totalWindows - 1)) * 100).toFixed(1) : 0;

  return (
    <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 shadow-sm">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-white">
          <Radio className={`w-4 h-4 ${isPlaying ? 'text-emerald-400 animate-pulse' : 'text-slate-400'}`} />
          <span>Recorded Telemetry Playback Engine</span>
          {isPlaying && (
            <span className="text-xs px-2 py-0.5 rounded font-mono bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
              STREAMING
            </span>
          )}
        </div>
        <div className="text-xs font-mono text-slate-400">
          Window <span className="text-white font-bold">{currentWindow + 1}</span> of <span className="text-white font-bold">{totalWindows}</span> | {currentTimeSec}s / {totalDurationSec}s ({progressPct}%)
        </div>
      </div>

      {/* Progress Timeline Scrubber Slider */}
      <div className="mb-4">
        <input
          type="range"
          min="0"
          max={Math.max(0, totalWindows - 1)}
          value={currentWindow}
          onChange={(e) => onSeek(parseInt(e.target.value, 10))}
          disabled={disabled}
          className="w-full h-2 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500 disabled:opacity-50"
        />
        <div className="flex justify-between text-[11px] font-mono text-slate-500 mt-1">
          <span>0.0s (Start)</span>
          <span>Window Stride: 5.0s (0% overlap, 100 Hz)</span>
          <span>{totalDurationSec}s (End of Run)</span>
        </div>
      </div>

      {/* Action Buttons Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-800/80">
        <div className="flex items-center gap-2">
          {/* Reset */}
          <button
            onClick={onReset}
            disabled={disabled || currentWindow === 0}
            title="Reset to beginning"
            className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 disabled:opacity-40 transition"
          >
            <RotateCcw className="w-4 h-4" />
          </button>

          {/* Previous Window */}
          <button
            onClick={onPrev}
            disabled={disabled || currentWindow === 0}
            title="Previous window (-5s)"
            className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 disabled:opacity-40 transition"
          >
            <SkipBack className="w-4 h-4" />
          </button>

          {/* Play / Pause Primary Button */}
          <button
            onClick={onTogglePlay}
            disabled={disabled}
            className={`flex items-center gap-2 px-5 py-2 rounded-lg font-semibold text-sm transition shadow-sm ${
              isPlaying
                ? 'bg-amber-600 hover:bg-amber-500 text-white'
                : 'bg-blue-600 hover:bg-blue-500 text-white'
            }`}
          >
            {isPlaying ? (
              <>
                <Pause className="w-4 h-4" />
                <span>Pause Telemetry</span>
              </>
            ) : (
              <>
                <Play className="w-4 h-4" />
                <span>Play Stream</span>
              </>
            )}
          </button>

          {/* Next Window */}
          <button
            onClick={onNext}
            disabled={disabled || currentWindow >= totalWindows - 1}
            title="Next window (+5s)"
            className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 disabled:opacity-40 transition"
          >
            <SkipForward className="w-4 h-4" />
          </button>
        </div>

        {/* Speed Selector */}
        <div className="flex items-center gap-1 bg-slate-950/80 border border-slate-800 rounded-lg p-1 text-xs font-mono">
          <span className="text-slate-400 px-2 flex items-center gap-1">
            <FastForward className="w-3.5 h-3.5 text-blue-400" /> Speed:
          </span>
          {speeds.map((s) => (
            <button
              key={s}
              onClick={() => onChangeSpeed(s)}
              className={`px-2.5 py-1 rounded transition font-semibold ${
                playbackSpeed === s
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {s}x
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

