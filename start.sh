#!/bin/bash

REPO="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$REPO/Development/backend"
FRONTEND="$REPO/Development/dashboard"

echo "========================================="
echo "  Cloud-Based Digital Twin SHM"
echo "  Starting Backend + Dashboard..."
echo "========================================="

# --- Backend ---
echo ""
echo "[1/2] Setting up backend..."
cd "$BACKEND"

# Verify telemetry artifact exists (excluded from git due to size)
if [ ! -f "protocol_b_test_telemetry.npz" ]; then
    echo "  ❌ Missing Development/backend/protocol_b_test_telemetry.npz"
    echo "     This file is excluded from Git due to size. Please place or regenerate it before starting."
    exit 1
fi

# Create venv if not already created
if [ ! -d "venv" ]; then
    echo "  Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate
pip install -r requirements.txt -q

echo "  Starting FastAPI backend on http://127.0.0.1:8000 ..."
python main.py &
BACKEND_PID=$!
deactivate

# Give backend a moment to start
sleep 2

# --- Frontend ---
echo ""
echo "[2/2] Starting React dashboard on http://localhost:5173 ..."
cd "$FRONTEND"

if [ ! -d "node_modules" ]; then
    echo "  Installing npm packages..."
    npm install -q
fi

npm run dev &
FRONTEND_PID=$!

echo ""
echo "========================================="
echo "  ✅ Backend  → http://127.0.0.1:8000"
echo "  ✅ Dashboard → http://localhost:5173"
echo ""
echo "  Press Ctrl+C to stop both servers."
echo "========================================="

# Wait and cleanly kill both on Ctrl+C
trap "echo ''; echo 'Stopping servers...'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit" INT
wait

