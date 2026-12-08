#!/usr/bin/env bash
# Intel XPU (Arc / Battlemage) 服务端环境配置与保存脚本。
# Server setup helper for Intel XPU GPUs (Linux x86_64).
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CACHE_DIR="$APP_DIR/.install-cache"
MODEL_DIR=${MODEL_PATH:-}
VENV_DIR=${VENV_DIR:-}

usage() {
    cat <<'EOF'
Usage: bash server/install_xpu.sh [--model-path /path/to/checkpoint] [--venv /path/to/venv]
用法：bash server/install_xpu.sh [--model-path /模型目录] [--venv /虚拟环境目录]
Configures launch.env for Intel XPU (Arc / Battlemage) and runs sash.check_install --smoke.
Requires a Python 3.13 venv with Intel XPU PyTorch, triton-xpu, and SASH Python dependencies installed.
EOF
}
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        --model-path) (($# >= 2)) || fail '--model-path needs a directory'; MODEL_DIR=$2; shift 2 ;;
        --venv) (($# >= 2)) || fail '--venv needs a directory'; VENV_DIR=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1 (use --help)" ;;
    esac
done
trap 'printf "Installation failed at line %s. Fix the error above and rerun install_xpu.sh.\n" "$LINENO" >&2' ERR

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Run this script on Linux x86_64.'
cd "$APP_DIR"
if [[ -f "$CACHE_DIR/launch.env" ]]; then
    # shellcheck disable=SC1091
    source "$CACHE_DIR/launch.env"
    MODEL_DIR=${MODEL_DIR:-${LUMINE_MODEL_PATH:-}}
    VENV_DIR=${VENV_DIR:-${LUMINE_VENV_DIR:-}}
    ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-${LUMINE_ONEAPI_DEVICE_SELECTOR:-}}
fi
VENV_DIR=${VENV_DIR:-$APP_DIR/.venv}
if [[ -z "$MODEL_DIR" ]]; then
    [[ -t 0 ]] || fail 'Supply --model-path /path/to/Lumine-2/checkpoint.'
    read -r -p '模型目录 / Local Lumine 2 checkpoint directory (Linux path): ' MODEL_DIR
fi
[[ -f "$MODEL_DIR/config.json" ]] || fail "No config.json in '$MODEL_DIR'. Download the complete Lumine 2 checkpoint first."
MODEL_DIR=$(cd -- "$MODEL_DIR" && pwd)

[[ -x "$VENV_DIR/bin/python" ]] || fail "Python venv not found at $VENV_DIR. Install PyTorch XPU + triton-xpu + SASH deps first."
VENV_DIR=$(cd -- "$VENV_DIR" && pwd)

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_DIR/xdg}"
export HF_HOME="${HF_HOME:-$CACHE_DIR/huggingface}"
export TMPDIR="${TMPDIR:-$CACHE_DIR/tmp}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$CACHE_DIR/torch-extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_DIR/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$CACHE_DIR/cuda}"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TMPDIR" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"

# Ensure Triton Intel XPU JIT can link libze_loader and include level_zero/ze_api.h without sudo.
if [[ ! -e "$VENV_DIR/lib/libze_loader.so" && -e /usr/lib/x86_64-linux-gnu/libze_loader.so.1 ]]; then
    mkdir -p "$VENV_DIR/lib"
    ln -sf /usr/lib/x86_64-linux-gnu/libze_loader.so.1 "$VENV_DIR/lib/libze_loader.so"
fi
if [[ ! -f /usr/include/level_zero/ze_api.h && ! -f "$VENV_DIR/include/level_zero/ze_api.h" ]]; then
    if command -v apt-get >/dev/null 2>&1 && command -v dpkg-deb >/dev/null 2>&1; then
        mkdir -p "$CACHE_DIR/libze-dev" "$VENV_DIR/include"
        if (cd "$CACHE_DIR/libze-dev" && apt-get download libze-dev >/dev/null 2>&1) && compgen -G "$CACHE_DIR/libze-dev/libze-dev_*.deb" >/dev/null; then
            (cd "$CACHE_DIR/libze-dev" && dpkg-deb -x libze-dev_*.deb extracted)
            cp -a "$CACHE_DIR/libze-dev/extracted/usr/include/level_zero" "$VENV_DIR/include/"
        fi
    fi
fi

if [[ -n "${ONEAPI_DEVICE_SELECTOR:-}" ]]; then
    export ONEAPI_DEVICE_SELECTOR
fi
export PYTHONPATH="$APP_DIR${PYTHONPATH:+:$PYTHONPATH}"

printf '\n[1/2] 验证 Intel XPU GPU 与 SASH 内核 / Verifying Intel XPU GPU and SASH kernels\n'
"$VENV_DIR/bin/python" -m sash.check_install --smoke

printf '\n[2/2] 保存启动配置 / Saving launch configuration\n'
mkdir -p "$CACHE_DIR"
umask 077
tmp_env="$CACHE_DIR/launch.env.tmp"
{
    printf 'LUMINE_MODEL_PATH=%q\n' "$MODEL_DIR"
    printf 'LUMINE_VENV_DIR=%q\n' "$VENV_DIR"
    if [[ -n "${ONEAPI_DEVICE_SELECTOR:-}" ]]; then
        printf 'LUMINE_ONEAPI_DEVICE_SELECTOR=%q\n' "$ONEAPI_DEVICE_SELECTOR"
    fi
} > "$tmp_env"
mv -f "$tmp_env" "$CACHE_DIR/launch.env"

printf '\nIntel XPU 服务端配置完成 / Intel XPU server setup complete!\n'
printf '下一步 / Next: bash start.sh --idle-reset-secs 3600 (from server/).\n'
