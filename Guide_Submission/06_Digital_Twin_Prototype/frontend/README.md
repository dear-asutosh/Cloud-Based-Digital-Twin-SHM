# Digital Twin Monitoring Dashboard (React + Vite)

**Framework:** React 18+  
**Build Tool:** Vite 5  
**Styling:** Tailwind CSS 3  
**Icons:** Lucide React  
**Port:** 5173  

---

## 1. Key Features

- **Protocol B Run Selector:** Switch seamlessly between all 10 held-out test runs, categorized into Undamaged Quiet baseline, Undamaged Operational (Train Crossing), and Damage States DS1 through DS8.
- **Telemetry Playback Engine:** Play, pause, step forward/backward, scrub timeline, and adjust speed (0.5x, 1x, 2x, 5x).
- **Vibration Waveform Visualizer:** Hardware-accelerated HTML5 Canvas displaying 500-sample time-series acceleration records ($f_s = 100\text{ Hz}$, 5.0s window) with interactive 16-channel switching.
- **Live Health Verdict & Inference:** Prominent `HEALTHY` (Green) and `INSPECTION REQUIRED` (Red) indicators, confidence bar, and measured backend latency.
- **Research Ground-Truth Audit:** Visually distinct verification panel identifying whether each window is a True Negative, True Positive, False Alarm (FP), or Missed Detection (FN).
- **Cumulative Majority-Voting Diagnosis:** Streaming window aggregation demonstrating how run-level voting overcomes localized operational false alarms.
- **Benchmark Modal:** Static verified historical dissertation results ($73.28\%$ Accuracy, $52.68\%$ F1, Confusion Matrix `[[50, 263], [103, 954]]`).

---

## 2. Execution

```bash
# Install dependencies
npm install

# Run local development server
npm run dev

# Or compile production bundle
npm run build
npm run preview
```

