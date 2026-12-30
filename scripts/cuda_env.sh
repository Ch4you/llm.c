# Environment setup for machines whose CUDA toolkit ships little more than nvcc,
# with cuBLAS, NVTX and cuDNN installed as Python packages. Source it, do not run it:
#
#   source scripts/cuda_env.sh
#
# Only what nvcc cannot already find is added, so it is a no-op on a full install.
# Overrides: CUDA_PIP_ROOT  .../site-packages/nvidia to take the libraries from
#            CUDA_LIBS_DIR  where symlinks and the stub header go (default ~/cuda-libs)

cuda_env_setup() {
    local libs=${CUDA_LIBS_DIR:-$HOME/cuda-libs}
    local tmp pip="" d h n
    tmp=$(mktemp -d) || return 1

    # CUDA 12 packages use nvidia/<name>/, the CUDA 13 ones use nvidia/cu13/ and are skipped
    for d in ${CUDA_PIP_ROOT:-} ${CONDA_PREFIX:-/opt/conda}/lib/python*/site-packages/nvidia \
             /opt/conda/lib/python*/site-packages/nvidia; do
        if [ -f "$d/cublas/include/cublas_v2.h" ]; then pip=$d; break; fi
    done

    _has_header() {
        printf '#include <%s>\n' "$1" > "$tmp/h.cu"
        nvcc -E "$tmp/h.cu" -o "$tmp/h.i" > /dev/null 2>&1
    }
    _has_lib() {
        printf 'int main() { return 0; }\n' > "$tmp/l.cu"
        nvcc "$tmp/l.cu" -l"$1" -o "$tmp/l.out" > /dev/null 2>&1
    }
    _add_include() {
        export CPATH="$1${CPATH:+:$CPATH}"
        echo "cuda_env: headers from $1"
    }
    _link_lib() {
        # the linker wants an unversioned file name: name, path of the versioned library
        mkdir -p "$libs"
        ln -sf "$2" "$libs/lib$1.so"
        case ":${LIBRARY_PATH:-}:" in
            *":$libs:"*) ;;
            *) export LIBRARY_PATH="$libs${LIBRARY_PATH:+:$LIBRARY_PATH}" ;;
        esac
        echo "cuda_env: lib$1 from $2"
    }
    _use_pip_libs() {
        # package directory, library names
        local dir=$1 so
        shift
        export LD_LIBRARY_PATH="$dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        for n in "$@"; do
            so=$(ls "$dir/lib$n.so."* 2>/dev/null | head -n 1)
            if [ -n "$so" ]; then _link_lib "$n" "$so"; fi
        done
    }

    if [ -n "$pip" ]; then
        _has_header cublas_v2.h || _add_include "$pip/cublas/include"
        _has_header nvtx3/nvToolsExt.h || _add_include "$pip/nvtx/include"
        _has_lib cublas || _use_pip_libs "$pip/cublas/lib" cublas cublasLt
        if [ -f "$pip/cudnn/include/cudnn.h" ]; then
            _has_header cudnn.h || _add_include "$pip/cudnn/include"
            _has_lib cudnn || _use_pip_libs "$pip/cudnn/lib" cudnn
        fi
    fi

    # only declares the two profiler calls, the implementation is in the CUDA runtime
    if ! _has_header cuda_profiler_api.h; then
        mkdir -p "$libs/include"
        printf '%s\n' '#pragma once' '#include <cuda_runtime_api.h>' \
            'extern "C" cudaError_t CUDARTAPI cudaProfilerStart(void);' \
            'extern "C" cudaError_t CUDARTAPI cudaProfilerStop(void);' \
            > "$libs/include/cuda_profiler_api.h"
        _add_include "$libs/include"
    fi

    # cudnn-frontend needs nvrtc.h. Link just that file: the directories that carry a copy
    # (e.g. inside tensorflow) hold a whole set of headers that must not shadow the toolkit
    if [ -n "$pip" ] && ! _has_header nvrtc.h; then
        d=$(find "${pip%/nvidia}" -name nvrtc.h -not -path '*/cu13/*' 2>/dev/null | head -n 1)
        if [ -n "$d" ]; then
            mkdir -p "$libs/include"
            ln -sf "$d" "$libs/include/nvrtc.h"
            echo "cuda_env: nvrtc.h from $d"
            _has_header nvrtc.h || _add_include "$libs/include"
        else
            echo "cuda_env: MISSING header nvrtc.h (needed for USE_CUDNN=1)"
        fi
    fi

    # the cudnn-frontend headers call NVRTC but the Makefile only links -lcudnn.
    # nvcc appends NVCC_APPEND_FLAGS to every command, so the Makefile stays untouched
    if [ -n "$pip" ] && [ -f "$pip/cudnn/include/cudnn.h" ]; then
        _has_lib nvrtc || _use_pip_libs "$pip/cuda_nvrtc/lib" nvrtc
        case " ${NVCC_APPEND_FLAGS:-} " in
            *" -lnvrtc "*) ;;
            *) export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:+$NVCC_APPEND_FLAGS }-lnvrtc"
               echo "cuda_env: NVCC_APPEND_FLAGS=$NVCC_APPEND_FLAGS" ;;
        esac
    fi

    # NVML ships with the driver
    if ! _has_lib nvidia-ml; then
        d=$(ldconfig -p 2>/dev/null | awk '/libnvidia-ml\.so\.1/ { print $NF; exit }')
        if [ -n "$d" ]; then _link_lib nvidia-ml "$d"; fi
    fi

    # libraries linked through $libs by an earlier run also need their directory at run time
    for n in cublas cublasLt cudnn nvrtc; do
        [ -L "$libs/lib$n.so" ] || continue
        d=$(dirname "$(readlink "$libs/lib$n.so")")
        case ":${LD_LIBRARY_PATH:-}:" in
            *":$d:"*) ;;
            *) export LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
        esac
    done

    # report everything that is still missing in one go
    for h in cublas_v2.h cublasLt.h nvtx3/nvToolsExt.h nvtx3/nvToolsExtCudaRt.h cuda_profiler_api.h \
             cuda_bf16.h cooperative_groups.h cooperative_groups/reduce.h cooperative_groups/scan.h; do
        _has_header "$h" || echo "cuda_env: MISSING header $h"
    done
    for n in cublas cublasLt nvidia-ml; do
        _has_lib "$n" || echo "cuda_env: MISSING library $n"
    done

    rm -rf "$tmp"
    unset -f _has_header _has_lib _add_include _link_lib _use_pip_libs
}

cuda_env_setup
