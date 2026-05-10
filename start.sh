#!/bin/bash
# ClipAI Reframer — Mac & Linux launcher
cd "$(dirname "$0")"

echo ""
echo "  ClipAI Reframer"
echo "  ================"
echo ""

# Find Python 3
PY=""
command -v python3 &>/dev/null && PY=python3
if [ -z "$PY" ]; then
    command -v python &>/dev/null && PY=python
fi
if [ -z "$PY" ]; then
    echo "Python 3 not found."
    echo "  Mac:   brew install python"
    echo "  Linux: sudo apt install python3 python3-pip python3-tk"
    read -p "Press Enter to exit..."
    exit 1
fi

echo "Python: $($PY --version)"
echo ""

# Delegate everything to install.py — it handles deps, models, GUI launch,
# and (importantly) traps any exception so the terminal never closes
# silently on error. Pass through any args.
$PY install.py "$@"
exit_code=$?

# Hold the terminal open if running double-clicked from a file manager
# (some terminals close immediately on script exit).
if [ $exit_code -ne 0 ] && [ -t 0 ]; then
    echo ""
    echo "Exited with code $exit_code"
    read -p "Press Enter to close..."
fi
exit $exit_code
