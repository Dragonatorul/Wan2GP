#!/usr/bin/env bash
set -euo pipefail

# ───────────────────────── helpers ─────────────────────────

detect_gpu_name() {
    nvidia-smi --query-gpu=name --format=csv,noheader,nounits | head -1
}

map_gpu_to_arch() {
    local name="$1"
    case "$name" in
    *"RTX 50"* | *"5090"* | *"5080"* | *"5070"*) echo "12.0" ;;
    *"H100"* | *"H800"*)                           echo "9.0"  ;;
    *"RTX 40"* | *"4090"* | *"4080"* | *"4070"* | *"4060"*) echo "8.9" ;;
    *"RTX 30"* | *"3090"* | *"3080"* | *"3070"* | *"3060"*) echo "8.6" ;;
    *"A100"* | *"A800"* | *"A40"*)                 echo "8.0"  ;;
    *"Tesla V100"*)                                 echo "7.0"  ;;
    *"RTX 20"* | *"2080"* | *"2070"* | *"2060"* | *"Titan RTX"*) echo "7.5" ;;
    *"GTX 16"* | *"1660"* | *"1650"*)              echo "7.5"  ;;
    *"GTX 10"* | *"1080"* | *"1070"* | *"1060"* | *"Tesla P100"*) echo "6.1" ;;
    *)
        echo "❌ Unknown GPU model: $name" >&2
        echo "Please update map_gpu_to_arch for this model." >&2
        exit 1
        ;;
    esac
}

get_gpu_vram() {
    local vram_mb
    vram_mb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    echo $((vram_mb / 1024))
}

map_gpu_to_profile() {
    local name="$1"
    local vram_gb="$2"

    # Profile 1: HighRAM_HighVRAM  - 48GB+ RAM, 24GB+ VRAM
    # Profile 2: HighRAM_LowVRAM   - 48GB+ RAM, 12GB+ VRAM
    # Profile 3: LowRAM_HighVRAM   - 32GB+ RAM, 24GB+ VRAM
    # Profile 4: LowRAM_LowVRAM    - 32GB+ RAM, 12GB+ VRAM  (default)
    # Profile 5: VeryLowRAM_LowVRAM- 16GB+ RAM, 10GB+ VRAM  (failsafe)

    case "$name" in
    *"RTX 50"* | *"5090"* | *"A100"* | *"A800"* | *"H100"* | *"H800"*)
        [ "$vram_gb" -ge 24 ] && echo "1" || echo "2" ;;
    *"RTX 40"* | *"4090"* | *"RTX 30"* | *"3090"*)
        [ "$vram_gb" -ge 24 ] && echo "3" || echo "2" ;;
    *"4080"* | *"4070"* | *"3080"* | *"3070"* | *"RTX 20"* | *"2080"* | *"2070"*)
        [ "$vram_gb" -ge 12 ] && echo "2" || echo "4" ;;
    *"4060"* | *"3060"* | *"2060"* | *"GTX 16"* | *"1660"* | *"1650"*)
        [ "$vram_gb" -ge 10 ] && echo "4" || echo "5" ;;
    *"GTX 10"* | *"1080"* | *"1070"* | *"1060"* | *"Tesla"*)
        echo "5" ;;
    *)
        echo "4" ;;
    esac
}

# ───────────────────────── main ────────────────────────────

echo "🔧 NVIDIA CUDA Setup Check:"

if ! command -v nvidia-smi &>/dev/null; then
    echo "❌ nvidia-smi not found. Install nvidia-utils from the CachyOS/Arch repos."
    exit 1
fi

DRIVER_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits | head -1)
echo "✅ NVIDIA Driver: $DRIVER_VERSION"

GPU_NAME=$(detect_gpu_name)
echo "🔍 Detected GPU: $GPU_NAME"

VRAM_GB=$(get_gpu_vram)
echo "🧠 Detected VRAM: ${VRAM_GB}GB"

CUDA_ARCH=$(map_gpu_to_arch "$GPU_NAME")
echo "🚀 Using CUDA architecture: $CUDA_ARCH"

PROFILE=$(map_gpu_to_profile "$GPU_NAME" "$VRAM_GB")
echo "⚙️  Selected profile: $PROFILE"

# Write .env so docker-compose picks up the dynamic values
ENV_FILE="$(dirname "$0")/.env"
cat > "$ENV_FILE" <<EOF
CUDA_ARCHITECTURES=${CUDA_ARCH}
WAN2GP_PROFILE=${PROFILE}
EOF
echo "📝 Wrote $ENV_FILE"

# Ensure NVIDIA container toolkit is active (CachyOS uses systemd, no apt)
if ! docker info 2>/dev/null | grep -q 'Runtimes:.*nvidia'; then
    echo "❌ NVIDIA Docker runtime not found."
    echo "   Install with: sudo pacman -S nvidia-container-toolkit"
    echo "   Then:         sudo nvidia-ctk runtime configure --runtime=docker"
    echo "                 sudo systemctl restart docker"
    exit 1
fi
echo "✅ NVIDIA Docker runtime found."

# Prepare host cache dirs
cache_dirs=(numba matplotlib huggingface torch)
for d in "${cache_dirs[@]}"; do
    mkdir -p "$HOME/.cache/$d"
    chmod 700 "$HOME/.cache/$d"
done

# Separate --no-cache (build flag) from remaining args (up flags)
BUILD_ARGS=(--build)
UP_ARGS=()
for arg in "$@"; do
    case "$arg" in
    --no-cache) BUILD_ARGS+=(--no-cache) ;;
    *)          UP_ARGS+=("$arg") ;;
    esac
done

docker compose -f "$(dirname "$0")/docker-compose.yml" up "${BUILD_ARGS[@]}" "${UP_ARGS[@]}"
