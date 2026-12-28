#!/usr/bin/env sh
# Mazu 1-command installer for macOS and Linux
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/turgutino/Mazu/main/install.sh | sh

set -e

echo ""
echo "  Mazu Installer (macOS / Linux)"
echo "  =============================="

# 1. Locate Python 3.11+
PY_CMD=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>/dev/null; then
      PY_CMD="$candidate"
      VER=$("$candidate" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
      echo "  [ok] Found Python $VER ($candidate)"
      break
    fi
  fi
done

if [ -z "$PY_CMD" ]; then
  echo "  [!] Python 3.11+ is required. Install Python 3.11+ and re-run this command."
  exit 1
fi

# 2. Create isolated venv under ~/.mazu-app/.venv
INSTALL_ROOT="$HOME/.mazu-app"
VENV_DIR="$INSTALL_ROOT/.venv"
VENV_BIN="$VENV_DIR/bin"

if [ ! -x "$VENV_BIN/python" ]; then
  echo "  [..] Creating isolated environment in $VENV_DIR ..."
  mkdir -p "$INSTALL_ROOT"
  "$PY_CMD" -m venv "$VENV_DIR"
fi

# 3. Install / upgrade mazu (all providers + documents) and mazu-web
echo "  [..] Installing Mazu + mazu-web ..."
"$VENV_BIN/python" -m pip install --upgrade --quiet pip
"$VENV_BIN/python" -m pip install --upgrade "mazu[openai,gemini,documents]" mazu-web

# 4. Symlink mazu & mazu-web into ~/.local/bin
mkdir -p "$HOME/.local/bin"
ln -sf "$VENV_BIN/mazu" "$HOME/.local/bin/mazu"
ln -sf "$VENV_BIN/mazu-web" "$HOME/.local/bin/mazu-web"

echo ""
echo "  [ok] Mazu is installed and ready!"
echo "       Make sure ~/.local/bin is in your PATH, then run:"
echo "         mazu-web   (Browser UI)"
echo "         mazu chat  (Terminal CLI)"
echo ""

if [ -t 1 ]; then
  echo "  Launching mazu-web (Ctrl+C to stop)..."
  exec "$VENV_BIN/mazu-web"
fi
