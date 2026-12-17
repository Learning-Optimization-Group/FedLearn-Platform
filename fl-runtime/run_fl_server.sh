#!/bin/bash
set -e # Exit immediately if a command fails.

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

echo "[WRAPPER-FL-SH] Script started."

# Resolve a writable log directory (never fail if /app/fl-runtime is read-only for UID 10001)
LOG_DIR="${FEDLEARN_LOG_DIR:-$([ -w "$SCRIPT_DIR" ] && echo "$SCRIPT_DIR" || echo /tmp)}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/fl_server_deep_debug.log"

# Clear the log file at the start of each run
echo "--- New server run starting at $(date) ---" > "$LOG_FILE"

echo "[WRAPPER-FL-SH] Activating Python virtual environment..."
# source /home/ec2-user/app/venv/bin/activate
echo "[WRAPPER-FL-SH] Environment activated."

echo "[WRAPPER-FL-SH] Executing fl_server.py with output to both console and log file"

# Change to script directory and execute fl_server.py
cd "$SCRIPT_DIR"
PYTHON="${FEDLEARN_PYTHON:-python3}"
"$PYTHON" fl_server.py "$@" 2>&1 | tee -a "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}  # Get exit code of python3, not tee
echo "[WRAPPER-FL-SH] Python script finished with exit code: $EXIT_CODE" | tee -a "$LOG_FILE"

# deactivate
exit $EXIT_CODE