#!/bin/bash
# Build llama-cpp-python with Ripple-65B Ricursive Architecture Support
#
# This script:
# 1. Downloads the ricursive architecture patch
# 2. Clones and patches llama.cpp
# 3. Builds llama.cpp with CUDA
# 4. Builds llama-cpp-python against patched llama.cpp
#
# Usage: bash scripts/build_ripple_support.sh

set -e  # Exit on error

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/llm_adapter/build-ricursive"

echo "================================"
echo "Ripple-65B Support Builder"
echo "================================"
echo "Project: $PROJECT_ROOT"
echo "Build: $BUILD_DIR"
echo ""

# Check prerequisites
if ! command -v nvcc &> /dev/null; then
    echo "✗ Error: CUDA toolkit not found (nvcc not in PATH)"
    echo "  Install CUDA toolkit or set PATH to include /usr/local/cuda/bin"
    exit 1
fi

if ! command -v cmake &> /dev/null; then
    echo "✗ Error: cmake not found"
    echo "  Install cmake: sudo apt install cmake"
    exit 1
fi

echo "✓ CUDA toolkit found: $(nvcc --version | grep release | awk '{print $5}')"
echo "✓ cmake found: $(cmake --version | head -1)"
echo ""

# Create build directory
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Step 1: Download the patch
echo "[1/5] Downloading ricursive architecture patch..."
if [ ! -f "ricursive-port.patch" ]; then
    curl -L "https://huggingface.co/AtomicChat/Ripple-65B-Preview-GGUF/resolve/main/ricursive-port.patch" -o ricursive-port.patch
    echo "✓ Patch downloaded"
else
    echo "✓ Patch already exists"
fi
echo ""

# Step 2: Clone llama.cpp
echo "[2/5] Cloning llama.cpp..."
if [ ! -d "llama.cpp" ]; then
    git clone https://github.com/ggerganov/llama.cpp
    echo "✓ llama.cpp cloned"
else
    echo "✓ llama.cpp already exists"
fi
echo ""

# Step 3: Apply patch
echo "[3/5] Applying ricursive architecture patch..."
cd llama.cpp

# Check if already patched
if grep -q "ricursive" src/llama-arch.cpp 2>/dev/null; then
    echo "✓ Patch already applied"
else
    patch -p1 < ../ricursive-port.patch
    echo "✓ Patch applied successfully"
fi
echo ""

# Step 4: Build llama.cpp with CUDA
echo "[4/5] Building llama.cpp with CUDA support (using CMake)..."
echo "  This will take 5-10 minutes..."

# Clean previous build
rm -rf build
mkdir -p build
cd build

# Configure with CMake
cmake .. \
  -DGGML_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90" \
  -DBUILD_SHARED_LIBS=ON

# Build with all cores
cmake --build . --config Release -j$(nproc)

echo "✓ llama.cpp built successfully"
cd ..
echo ""

# Step 5: Build llama-cpp-python
echo "[5/5] Building llama-cpp-python with patched llama.cpp..."
cd "$BUILD_DIR"

if [ ! -d "llama-cpp-python" ]; then
    git clone https://github.com/abetlen/llama-cpp-python
fi

cd llama-cpp-python

# Replace vendor llama.cpp with patched version
echo "  Copying patched llama.cpp to vendor..."
rm -rf vendor/llama.cpp
cp -r "$BUILD_DIR/llama.cpp" vendor/

# Build and install
echo "  Building llama-cpp-python (this will take 2-5 minutes)..."
CMAKE_ARGS="-DGGML_CUDA=on" pip install . --force-reinstall --no-cache-dir

echo ""
echo "================================"
echo "✓ Build Complete!"
echo "================================"
echo ""
echo "Next steps:"
echo "1. Test the installation:"
echo "   python3 -c 'from llama_cpp import Llama; print(\"✓ llama-cpp-python ready\")'"
echo ""
echo "2. Start Ripple-65B:"
echo "   LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py start"
echo ""
echo "3. Check logs:"
echo "   tail -f logs/llama_cpp_replica_0_ripple-65b-preview.log"
echo ""
