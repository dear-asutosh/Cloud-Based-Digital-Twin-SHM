import React, { useState, useEffect, useRef, useCallback } from 'react';
import Header from './components/Header';
import RunSelector from './components/RunSelector';
import PlaybackControls from './components/PlaybackControls';
import WaveformChart from './components/WaveformChart';
import PredictionPanel from './components/PredictionPanel';
import CumulativeStats from './components/CumulativeStats';
import BenchmarkModal from './components/BenchmarkModal';
import { AlertCircle, ServerOff, RefreshCw } from 'lucide-react';

const API_BASE = 'http://127.0.0.1:8000';

export default function App() {
  const [backendHealth, setBackendHealth] = useState(null);
  const [backendError, setBackendError] = useState(null);
  const [runs, setRuns] = useState([]);
  const [selectedRunId, setSelectedRunId] = useState('');
  const [currentWindow, setCurrentWindow] = useState(0);
  const [playbackData, setPlaybackData] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1.0);
  const [runHistory, setRunHistory] = useState([]);
  const [showBenchmarkModal, setShowBenchmarkModal] = useState(false);
  const [loading, setLoading] = useState(false);

  // References for playback timer
  const playTimerRef = useRef(null);

  // 1. Initial Health and Runs Fetch
  const checkHealthAndLoadRuns = useCallback(async () => {
    try {
      setBackendError(null);
      const resHealth = await fetch(`${API_BASE}/api/health`);
      if (!resHealth.ok) throw new Error(`Health check returned status ${resHealth.status}`);
      const healthData = await resHealth.json();
      setBackendHealth(healthData);

      const resRuns = await fetch(`${API_BASE}/api/runs`);
      if (!resRuns.ok) throw new Error(`Runs endpoint returned status ${resRuns.status}`);
      const runsData = await resRuns.json();
      setRuns(runsData.runs || []);

      if (runsData.runs && runsData.runs.length > 0 && !selectedRunId) {
        // Default to first run (Quiet Healthy baseline)
        setSelectedRunId(runsData.runs[0].run_id);
      }
    } catch (err) {
      console.error('Backend connection error:', err);
      setBackendError(err.message || 'Unable to connect to FastAPI backend microservice.');
    }
  }, [selectedRunId]);

  useEffect(() => {
    checkHealthAndLoadRuns();
  }, [checkHealthAndLoadRuns]);

  // 2. Fetch specific playback window
  const fetchPlaybackWindow = useCallback(async (runId, windowIdx) => {
    if (!runId) return;
    try {
      setLoading(true);
      const res = await fetch(`${API_BASE}/api/playback/${runId}/${windowIdx}`);
      if (!res.ok) throw new Error(`Playback endpoint error: ${res.statusText}`);
      const data = await res.json();
      setPlaybackData(data);

      // Append to cumulative run history if not already recorded
      setRunHistory(prev => {
        const exists = prev.some(item => item.window_idx === windowIdx);
        if (exists) return prev;
        return [
          ...prev,
          {
            window_idx: windowIdx,
            predicted_class: data.model_prediction.predicted_class,
            ground_truth_label: data.ground_truth.binary_label,
            is_correct: data.model_prediction.is_correct
          }
        ];
      });
    } catch (err) {
      console.error(`Failed to fetch window ${windowIdx} for run ${runId}:`, err);
    } finally {
      setLoading(false);
    }
  }, []);

  // Fetch when run or window changes
  useEffect(() => {
    if (selectedRunId) {
      fetchPlaybackWindow(selectedRunId, currentWindow);
    }
  }, [selectedRunId, currentWindow, fetchPlaybackWindow]);

  // Reset when selected run changes
  const handleSelectRun = (newRunId) => {
    setIsPlaying(false);
    setSelectedRunId(newRunId);
    setCurrentWindow(0);
    setRunHistory([]);
  };

  // Current run metadata lookup
  const currentRunMeta = runs.find(r => r.run_id === selectedRunId);
  const totalWindows = currentRunMeta?.total_windows || 124;

  // 3. Playback Loop Engine
  useEffect(() => {
    if (isPlaying) {
      const intervalMs = Math.max(200, 1000 / playbackSpeed);
      playTimerRef.current = setInterval(() => {
        setCurrentWindow(prev => {
          if (prev >= totalWindows - 1) {
            setIsPlaying(false);
            return prev;
          }
          return prev + 1;
        });
      }, intervalMs);
    } else {
      if (playTimerRef.current) clearInterval(playTimerRef.current);
    }

    return () => {
      if (playTimerRef.current) clearInterval(playTimerRef.current);
    };
  }, [isPlaying, playbackSpeed, totalWindows]);

  // Playback Navigation Handlers
  const handleTogglePlay = () => {
    if (currentWindow >= totalWindows - 1) {
      setCurrentWindow(0);
    }
    setIsPlaying(prev => !prev);
  };

  const handleSeek = (winIdx) => {
    setIsPlaying(false);
    setCurrentWindow(winIdx);
  };

  const handlePrev = () => {
    setIsPlaying(false);
    setCurrentWindow(prev => Math.max(0, prev - 1));
  };

  const handleNext = () => {
    setIsPlaying(false);
    setCurrentWindow(prev => Math.min(totalWindows - 1, prev + 1));
  };

  const handleReset = () => {
    setIsPlaying(false);
    setCurrentWindow(0);
    setRunHistory([]);
  };

  return (
    <div className="min-h-screen bg-[#0B0F17] text-slate-100 flex flex-col">
      {/* Top Header */}
      <Header
        backendHealth={backendHealth}
        selectedRun={currentRunMeta}
        currentPrediction={playbackData?.model_prediction}
        latency={playbackData?.model_prediction?.inference_latency_ms}
        onShowMetrics={() => setShowBenchmarkModal(true)}
      />

      {/* Main Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 space-y-6">
        {/* Backend Connection Error Alert */}
        {backendError && (
          <div className="bg-rose-950/70 border border-rose-500/50 rounded-xl p-4 flex items-center justify-between text-rose-300 text-sm">
            <div className="flex items-center gap-3">
              <ServerOff className="w-5 h-5 text-rose-400 shrink-0" />
              <div>
                <strong>Backend Disconnected:</strong> {backendError}
                <div className="text-xs text-rose-400/80 mt-0.5">
                  Ensure the FastAPI server is running via: <code className="bg-slate-900 px-1 py-0.5 rounded font-mono text-white">python Development/backend/main.py</code>
                </div>
              </div>
            </div>
            <button
              onClick={checkHealthAndLoadRuns}
              className="px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white font-semibold text-xs transition flex items-center gap-1.5"
            >
              <RefreshCw className="w-3.5 h-3.5" /> Retry
            </button>
          </div>
        )}

        {/* Section B: Physical Run Selector */}
        <RunSelector
          runs={runs}
          selectedRunId={selectedRunId}
          onSelectRun={handleSelectRun}
          disabled={loading && isPlaying}
        />

        {/* Section C: Telemetry Playback Controls */}
        <PlaybackControls
          isPlaying={isPlaying}
          onTogglePlay={handleTogglePlay}
          currentWindow={currentWindow}
          totalWindows={totalWindows}
          onSeek={handleSeek}
          onPrev={handlePrev}
          onNext={handleNext}
          onReset={handleReset}
          playbackSpeed={playbackSpeed}
          onChangeSpeed={setPlaybackSpeed}
          disabled={!selectedRunId}
        />

        {/* Sections D & E: 2-Column Responsive Layout */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Section D: Waveform Canvas Visualization (7 cols) */}
          <div className="lg:col-span-7">
            <WaveformChart
              waveformData={playbackData?.raw_waveform}
              channels={playbackData?.channels}
              summaryFeatures={playbackData?.summary_features}
              currentWindow={currentWindow}
            />
          </div>

          {/* Section E: Real-Time Model Inference & Verdict (5 cols) */}
          <div className="lg:col-span-5">
            <PredictionPanel
              prediction={playbackData?.model_prediction}
              groundTruth={playbackData?.ground_truth}
            />
          </div>
        </div>

        {/* Section F: Cumulative Run Diagnosis & Confusion History */}
        <CumulativeStats
          history={runHistory}
          totalWindowsInRun={totalWindows}
          groundTruth={playbackData?.ground_truth}
        />
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 bg-slate-950/60 py-4 px-6 text-center text-xs text-slate-500 font-mono">
        <div>
          Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest | MCA 3rd Sem Dissertation
        </div>
        <div className="text-[11px] text-slate-400 mt-1">
          Candidate: Asutosh Sahoo (Regd. No. 25240005) | Supervisor: Dr. Subasish Mohapatra | HBTA Benchmark (Protocol B)
        </div>
      </footer>

      {/* Section G: Benchmark Metrics Modal */}
      <BenchmarkModal
        isOpen={showBenchmarkModal}
        onClose={() => setShowBenchmarkModal(false)}
      />
    </div>
  );
}

