#!/bin/sh
# envman installer for macOS and Linux.
#   curl -fsSL https://raw.githubusercontent.com/zch0726is-cmyk/Justin/main/install.sh | sh
#   sh install.sh [--no-ai] [--no-hook]        (from a checkout: installs that checkout)
# Installs into its own virtualenv (~/.local/share/envman/venv) and links ~/.local/bin/envman.
set -eu

WITH_AI=1
WITH_HOOK=1
for arg in "$@"; do
  case "$arg" in
    --no-ai) WITH_AI=0 ;;
    --no-hook) WITH_HOOK=0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR=$(cd "$(dirname "$0")" 2>/dev/null && pwd || echo "")
if [ -n "${ENVMAN_SOURCE:-}" ]; then
  SRC="$ENVMAN_SOURCE"
elif [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/pyproject.toml" ]; then
  SRC="$SCRIPT_DIR"
else
  SRC="git+https://github.com/zch0726is-cmyk/Justin"
fi

PY=""
for cand in python3.13 python3.12 python3.11 python3; do
  if command -v "$cand" >/dev/null 2>&1 &&
     "$cand" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
    PY=$(command -v "$cand"); break
  fi
done
if [ -z "$PY" ]; then
  echo "envman needs Python 3.11 or newer." >&2
  if [ "$(uname)" = "Darwin" ]; then
    echo "Install it with:  brew install python@3.13   (Homebrew: https://brew.sh)" >&2
  else
    echo "Install it with your package manager, e.g.  sudo apt install python3.12 python3.12-venv" >&2
  fi
  exit 1
fi

DATA="${XDG_DATA_HOME:-$HOME/.local/share}/envman"
BIN="$HOME/.local/bin"
echo "Using $PY"
"$PY" -m venv "$DATA/venv"
"$DATA/venv/bin/python" -m pip install --quiet --upgrade pip
EXTRA=""
[ "$WITH_AI" = 1 ] && EXTRA="[ai]"
case "$SRC" in
  git+*|http*) PKG="envman$EXTRA @ $SRC" ;;   # remote: name @ url
  *) PKG="$SRC$EXTRA" ;;                      # local checkout: path[extra]
esac
"$DATA/venv/bin/python" -m pip install --quiet --upgrade "$PKG"
mkdir -p "$BIN"
ln -sf "$DATA/venv/bin/envman" "$BIN/envman"
echo "Installed: $BIN/envman"

case ":$PATH:" in *":$BIN:"*) ;; *) echo "Note: add $BIN to your PATH." ;; esac

if [ "$WITH_HOOK" = 1 ]; then
  SH=$(basename "${SHELL:-sh}")
  case "$SH" in
    zsh) RC="$HOME/.zshrc"; LINE='case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH";; esac
eval "$(envman init zsh)"' ;;
    bash) RC="$HOME/.bashrc"; [ "$(uname)" = "Darwin" ] && RC="$HOME/.bash_profile"; LINE='case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH";; esac
eval "$(envman init bash)"' ;;
    fish) RC="$HOME/.config/fish/config.fish"; LINE='contains -- "$HOME/.local/bin" $PATH; or set -gx PATH "$HOME/.local/bin" $PATH
envman init fish | source' ;;
    *) RC="" ;;
  esac
  if [ -n "$RC" ]; then
    mkdir -p "$(dirname "$RC")"
    if ! grep -qs "envman init" "$RC"; then
      printf '\n# envman shell integration\n%s\n' "$LINE" >> "$RC"
      echo "Added shell integration to $RC (open a new terminal)."
    fi
  else
    echo "Unknown shell '$SH'; see 'envman init --help' to set up the hook."
  fi
fi

"$BIN/envman" doctor || true
