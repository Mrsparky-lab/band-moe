# usage: source find_nvcc.sh ARCH    sets NVCC to the first compiler that knows compute_ARCH: the one install.sh put
# into the active environment, then any other (an older one may come first in PATH)
if [ -z "$NVCC" ]; then
    for c in "$VIRTUAL_ENV"/lib/python3*/site-packages/nvidia/cu13/bin/nvcc "$CUDA_HOME/bin/nvcc" "$(command -v nvcc)" \
             $(ls -d /usr/local/cuda*/bin/nvcc 2>/dev/null | sort -rV) /opt/cuda/bin/nvcc; do
        if [ -x "$c" ] && "$c" --list-gpu-arch 2>/dev/null | grep -qx "compute_$1"; then NVCC=$c; break; fi
    done
fi
[ -n "$NVCC" ] || { echo "no nvcc found that supports architecture $1: run install.sh, or set NVCC=/path/to/nvcc"; exit 1; }
