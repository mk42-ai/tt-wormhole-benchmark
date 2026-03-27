#!/bin/bash
# AIREV Qwen-0.8B-AgentJSON — Tenstorrent Wormhole Setup
# Run this ONCE on a fresh Wormhole Quiet Box to set up everything.

set -e

echo "============================================"
echo "  AIREV Wormhole Setup"
echo "============================================"

# 1. Install SFPI (requires sudo)
echo "[1/4] Installing SFPI compiler..."
if [ -f /opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++ ]; then
    echo "  SFPI already installed"
    /opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++ --version | head -1
else
    if [ -f ~/tt-metal/install_dependencies.sh ]; then
        sudo bash ~/tt-metal/install_dependencies.sh --sfpi
    else
        echo "  ERROR: tt-metal not found. Install SFPI manually."
        echo "  See: https://github.com/tenstorrent/sfpi"
        exit 1
    fi
fi

# 2. Install ttnn
echo "[2/4] Installing ttnn..."
pip3 install ttnn==0.67.0 2>/dev/null || pip3 install ttnn

# 3. Install dependencies
echo "[3/4] Installing Python dependencies..."
pip3 install torch safetensors huggingface_hub tokenizers

# 4. Download model
echo "[4/4] Downloading model..."
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('airev-ae/Qwen-0.8B-AgentJSON',
                  local_dir='$HOME/models/qwen-0.8b-agentjson',
                  local_dir_use_symlinks=False)
print('Model downloaded!')
"

echo ""
echo "============================================"
echo "  Setup complete! Run the benchmark with:"
echo "  python3 benchmark.py"
echo "============================================"
