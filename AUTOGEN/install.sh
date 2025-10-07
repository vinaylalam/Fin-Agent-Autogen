#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "Creating virtual environment (.venv) ..."
python3 -m venv .venv
source .venv/bin/activate

echo "Upgrading pip ..."
python -m pip install --upgrade pip wheel setuptools

echo "Installing Python dependencies ..."
pip install -r requirements.txt

if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama not found. Attempting install (macOS Homebrew)..."
  if [[ "$(uname -s)" == "Darwin" ]]; then
    if ! command -v brew >/dev/null 2>&1; then
      echo "Homebrew not found. Please install from https://brew.sh and rerun install.sh"
      exit 1
    fi
    brew install ollama
  else
    echo "Please install Ollama from https://ollama.com/download and rerun install.sh"
    exit 1
  fi
fi

echo "Starting Ollama service (if not already running) ..."
if ! pgrep -f "ollama serve" >/dev/null 2>&1; then
  nohup ollama serve >/dev/null 2>&1 &
  sleep 2
fi

MODEL_TAG=${OLLAMA_MODEL:-llama3.1:8b}
echo "Pulling model: $MODEL_TAG ..."
ollama pull "$MODEL_TAG"

echo "All set. Activate venv with: source .venv/bin/activate"
echo "Run: python main.py"


