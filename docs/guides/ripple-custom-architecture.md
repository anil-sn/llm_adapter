# Running Ripple-65B with Custom Ricursive Architecture

This guide explains how to build llama-cpp-python with support for the Ripple-65B's custom "ricursive" architecture.

## Problem

Ripple-65B uses a brand-new experimental architecture not yet in llama.cpp mainline:
- **Architecture**: `ricursive` (recursive intelligence)
- **Features**: Dense sandwich (PeriNorm) blocks, per-head QK-norm, sigmoid attention gating, value residuals, sliding-window RoPE
- **Status**: Requires patched llama.cpp

## Solution: Build with Ricursive Patch

The model repository includes `ricursive-port.patch` which adds architecture support.

### Step 1: Download the Patch

```bash
cd ~/Coding/llm_adapter
curl -L "https://huggingface.co/AtomicChat/Ripple-65B-Preview-GGUF/resolve/main/ricursive-port.patch" -o ricursive-port.patch
```

### Step 2: Clone and Patch llama.cpp

```bash
# Clone llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp

# Apply the ricursive architecture patch
patch -p1 < ../ricursive-port.patch

# Verify the patch applied successfully
git status
```

### Step 3: Build llama.cpp with CUDA

```bash
# Clean build with CUDA support
make clean
make GGML_CUDA=1 -j$(nproc)

# Verify the build
./llama-cli --version
```

### Step 4: Build llama-cpp-python Against Patched Source

```bash
# Clone llama-cpp-python
cd ~/Coding/llm_adapter
git clone https://github.com/abetlen/llama-cpp-python
cd llama-cpp-python

# Replace the vendor llama.cpp with your patched version
rm -rf vendor/llama.cpp
cp -r ../llama.cpp vendor/

# Build llama-cpp-python with CUDA support
CMAKE_ARGS="-DGGML_CUDA=on" pip install . --force-reinstall --no-cache-dir
```

### Step 5: Verify Installation

```bash
# Test that ricursive architecture is recognized
python3 -c "
from llama_cpp import Llama
import sys

try:
    model = Llama(
        model_path='/data/shared/cache/huggingface/hub/models--AtomicChat--Ripple-65B-Preview-GGUF/snapshots/265a516b077309363590b9ca8e29d6d414050135/Ripple-65B-Preview-Q4_K_M.gguf',
        n_ctx=2048,
        n_gpu_layers=1,  # Load just 1 layer to test
        verbose=True
    )
    print('✓ Ricursive architecture loaded successfully!')
    sys.exit(0)
except Exception as e:
    print(f'✗ Error: {e}')
    sys.exit(1)
"
```

### Step 6: Start the Model

```bash
# Now start normally
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py start
```

## Alternative: Use UV for Isolated Build

If you want to keep the patched build isolated:

```bash
# Create a separate virtual environment
cd ~/Coding/llm_adapter
python3 -m venv .venv-ripple
source .venv-ripple/bin/activate

# Install base dependencies
pip install -r requirements.txt

# Build llama-cpp-python with patch
cd ~/Coding/llm_adapter/llama-cpp-python
CMAKE_ARGS="-DGGML_CUDA=on" pip install .

# Use this environment for Ripple
cd ~/Coding/llm_adapter
LLM_CONFIG=config/config-ripple-65b-gguf.yaml python scripts/setup/llm_manager.py start
```

## Patch Details

The `ricursive-port.patch` adds:

1. **Architecture Definition** (`src/conversion/ricursive.py`)
   - Tensor mappings for Q/K/V projections
   - Attention gate projection (`g_proj`)
   - Value residual lambda
   - Pre/post normalization layers
   - SwiGLU with clamping

2. **GGUF Metadata** 
   - `sliding_window`: 1024 tokens
   - `sliding_window_pattern`: Which layers use sliding attention
   - `embedding_scale`: 71.554176
   - `swiglu_clamp`: 20.0

3. **Model Architecture Enum**
   - Adds `LLM_ARCH_RICURSIVE` to supported architectures
   - Registers tensor graph construction

## Expected Build Time

- **llama.cpp compilation**: 5-10 minutes (CUDA)
- **llama-cpp-python build**: 2-5 minutes
- **Total**: ~15 minutes

## Troubleshooting

### Patch Fails to Apply

```bash
# Check patch format
file ricursive-port.patch

# Try with fuzz factor
patch -p1 --fuzz=3 < ricursive-port.patch

# Or manually inspect conflicts
patch -p1 --dry-run < ricursive-port.patch
```

### CUDA Compilation Errors

```bash
# Ensure CUDA toolkit is installed
nvcc --version

# Set CUDA path explicitly
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Rebuild
make clean
make GGML_CUDA=1
```

### Model Still Fails to Load

```bash
# Check llama.cpp can load it directly
./llama.cpp/llama-cli \
  -m /data/shared/cache/huggingface/hub/models--AtomicChat--Ripple-65B-Preview-GGUF/snapshots/*/Ripple-65B-Preview-Q4_K_M.gguf \
  -p "Hello" \
  -n 10 \
  -ngl -1

# Check logs for architecture detection
tail -100 logs/llama_cpp_replica_0_ripple-65b-preview.log | grep -i ricursive
```

## Alternative: Wait for Upstream Merge

The ricursive architecture may be merged into llama.cpp mainline soon. Monitor:

- [llama.cpp Issues](https://github.com/ggerganov/llama.cpp/issues)
- [llama.cpp Pull Requests](https://github.com/ggerganov/llama.cpp/pulls)

Once merged, simply update:
```bash
uv pip install --upgrade llama-cpp-python
```

## Use a Standard Model Instead

If you prefer not to build from source, use a well-supported model:

**Llama 3.1 70B** (~40GB Q4_K_M):
```bash
# Edit config/config-ripple-65b-gguf.yaml
model:
  id: "lmstudio-community/Meta-Llama-3.1-70B-Instruct-GGUF"
  filename: "Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf"
  served_model_name: "llama-3.1-70b"

# Download and run
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py download
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py start
```

## References

- [Ripple-65B Model Card](https://huggingface.co/AtomicChat/Ripple-65B-Preview-GGUF)
- [llama.cpp Documentation](https://github.com/ggerganov/llama.cpp)
- [llama-cpp-python Documentation](https://llama-cpp-python.readthedocs.io/)
