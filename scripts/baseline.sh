#!/usr/bin/env bash
# Measure GPT-2 124M training performance so changes can be compared against it.
#
#   ./scripts/baseline.sh [all|test|train|profile|kernel]
#
#   test     correctness tests test_gpt2cu and test_gpt2fp32cu ("overall okay: 1")
#   train    end-to-end step time: BF16, BF16 + cuDNN, FP32
#   profile  per-kernel breakdown with ncu (nsys if ncu fails): BF16, BF16 + cuDNN
#   kernel   standalone benchmarks: attention forward/backward, matmul forward/backward
#
# Environment overrides:
#   LABEL=baseline              name of the result directory prefix
#   STEPS=100                   training steps per BF16 configuration (FP32 runs one epoch)
#   WARMUP=10                   steps dropped before taking the median
#   GPU_COMPUTE_CAPABILITY=90   passed to both Makefiles
#   OMP_NUM_THREADS             CPU reference in the kernel benchmarks, default all cores
#
# Results go to results/<LABEL>_<timestamp>/.

set -u -o pipefail

STAGE=${1:-all}
case "$STAGE" in
    all|test|train|profile|kernel) ;;
    *) echo "usage: $0 [all|test|train|profile|kernel]" >&2; exit 2 ;;
esac

LABEL=${LABEL:-baseline}
STEPS=${STEPS:-100}
WARMUP=${WARMUP:-10}
export GPU_COMPUTE_CAPABILITY=${GPU_COMPUTE_CAPABILITY:-90}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(nproc 2>/dev/null || echo 8)}

cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)

for tool in nvcc nvidia-smi make python3; do
    command -v "$tool" >/dev/null 2>&1 || { echo "error: $tool not found on PATH" >&2; exit 1; }
done

OUT="$ROOT/results/${LABEL}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT" || exit 1
# keep the large profiler reports out of git, the text files can be committed
printf '*.ncu-rep\n*.nsys-rep\n*.qdstrm\n*.sqlite\n' > "$ROOT/results/.gitignore"
SUMMARY="$OUT/summary.txt"

note() { echo "$*" | tee -a "$SUMMARY"; }

# ---------------------------------------------------------------------------
# environment

# add cuBLAS etc. from the Python packages if the toolkit lacks them
# (redirect, not a pipe: a pipe would lose the exported variables)
. scripts/cuda_env.sh > "$OUT/cuda_env.txt" 2>&1
cat "$OUT/cuda_env.txt"
grep MISSING "$OUT/cuda_env.txt" >> "$SUMMARY"

{
    date
    hostname
    echo "stage=$STAGE steps=$STEPS warmup=$WARMUP arch=$GPU_COMPUTE_CAPABILITY"
    echo "--- commit"; git rev-parse HEAD; git status --short
    echo "CPATH=${CPATH:-}"
    echo "LIBRARY_PATH=${LIBRARY_PATH:-}"
    echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
    echo "NVCC_APPEND_FLAGS=${NVCC_APPEND_FLAGS:-}"
    echo "--- nvidia-smi"; nvidia-smi -L; nvidia-smi
    echo "--- nvcc"; nvcc --version
} > "$OUT/env.txt" 2>&1

note "results: $OUT"
note "commit:  $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

# ---------------------------------------------------------------------------
# data

DATA_FILES=(
    gpt2_124M.bin
    gpt2_124M_bf16.bin
    gpt2_124M_debug_state.bin
    gpt2_tokenizer.bin
    dev/data/tinyshakespeare/tiny_shakespeare_train.bin
    dev/data/tinyshakespeare/tiny_shakespeare_val.bin
)

missing_data() {
    local f
    for f in "${DATA_FILES[@]}"; do
        # a failed download leaves an empty file or a short error page
        if [ ! -f "$f" ] || [ "$(wc -c < "$f")" -lt 10000 ]; then
            echo "$f"
        fi
    done
}

if [ "$STAGE" != kernel ] && [ -n "$(missing_data)" ]; then
    echo "downloading starter pack..."
    ./dev/download_starter_pack.sh
    if [ -n "$(missing_data)" ]; then
        echo "error: these files are still missing or truncated:" >&2
        missing_data >&2
        echo "if this node has no internet access, run ./dev/download_starter_pack.sh on the login node" >&2
        exit 1
    fi
fi

# ---------------------------------------------------------------------------
# correctness

run_test() {
    # name, make target
    local name=$1 target=$2
    local log="$OUT/test_$name.txt"

    echo "== test $name: building"
    if ! make -B "$target" NO_MULTI_GPU=1 USE_CUDNN=0 > "$OUT/build_test_$name.txt" 2>&1; then
        note "test $name: BUILD FAILED (see build_test_$name.txt)"
        return
    fi
    echo "== test $name: running"
    "./$target" > "$log" 2>&1
    if grep -q '^overall okay: 1' "$log"; then
        note "test $name: PASS (overall okay: 1)"
    else
        note "test $name: FAILED (see test_$name.txt)"
    fi
}

if [ "$STAGE" = all ] || [ "$STAGE" = test ]; then
    note ""
    run_test bf16 test_gpt2cu
    run_test fp32 test_gpt2fp32cu
fi

# ---------------------------------------------------------------------------
# end-to-end training

# median, min and max of the numbers on stdin
spread() {
    sort -n | awk '{ a[NR] = $1 }
        END {
            if (NR == 0) { print "n/a"; exit }
            m = (NR % 2) ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2
            printf "%.2f (min %.2f, max %.2f, %d steps)\n", m, a[1], a[NR], NR
        }'
}

# print "loss ms tok/s" for every training step after warmup
# the BF16 and FP32 trainers use different log formats
step_values() {
    awk -v warm="$WARMUP" '
        # train_gpt2.cu: step    0/100 | loss 3.2 (..)| norm ..| lr ..| 12.3 ms | ..MFU | 4000 tok/s
        /^step +[0-9]+\/[0-9]+ \|/ {
            split($0, col, "|")
            split(col[1], head, /[ \/]+/)
            if (head[2] + 0 < warm) next
            sub(/^ *loss /, "", col[2])
            print col[2] + 0, col[5] + 0, col[7] + 0
        }
        # train_gpt2_fp32.cu: step    1/73: train loss 3.2 (12.3 ms, 4000 tok/s), counted from 1
        /^step +[0-9]+\/[0-9]+: train loss/ {
            line = $0
            sub(/^step +/, "", line)
            if (line + 0 <= warm) next
            match(line, /train loss [0-9.]+/); loss = substr(line, RSTART + 11, RLENGTH - 11)
            match(line, /\([0-9.]+ ms/);       ms = substr(line, RSTART + 1, RLENGTH - 4)
            match(line, /[0-9]+ tok\/s/);      toks = substr(line, RSTART, RLENGTH - 6)
            print loss + 0, ms + 0, toks + 0
        }' "$1"
}

run_train() {
    # name, make target, USE_CUDNN value, program arguments...
    local name=$1 target=$2 cudnn=$3
    shift 3
    local log="$OUT/train_$name.txt"

    echo "== train $name: building"
    if ! make -B "$target" NO_MULTI_GPU=1 USE_CUDNN="$cudnn" > "$OUT/build_train_$name.txt" 2>&1; then
        note "train $name: BUILD FAILED (see build_train_$name.txt)"
        return
    fi
    echo "== train $name: running"
    if ! "./$target" "$@" > "$log" 2>&1; then
        note "train $name: RUN FAILED (see train_$name.txt)"
        return
    fi
    local ms toks loss
    ms=$(step_values "$log" | awk '{ print $2 }' | spread)
    toks=$(step_values "$log" | awk '{ print $3 }' | spread)
    loss=$(step_values "$log" | awk '{ print $1 }' | tail -n 1)
    note "train $name:"
    note "    ms/step  median $ms"
    note "    tok/s    median $toks"
    note "    last loss ${loss:-n/a}"
    grep -E '^allocat' "$log" | sed 's/^/    /' >> "$SUMMARY"
}

if [ "$STAGE" = all ] || [ "$STAGE" = train ]; then
    note ""
    # -s 0 turns sampling off and -x limits the number of steps
    run_train bf16       train_gpt2cu 0 -x "$STEPS" -s 0 -v 1000000
    run_train bf16_cudnn train_gpt2cu 1 -x "$STEPS" -s 0 -v 1000000
    # the FP32 trainer has no -x (it runs one epoch) and divides by -s, so sampling
    # is pushed out of the way and made one token long instead
    run_train fp32       train_gpt2fp32cu 0 -v 1000000 -m 1 -s 1000000 -g 1
fi

# ---------------------------------------------------------------------------
# per-kernel profile

run_profile() {
    # name, USE_CUDNN value
    local name=$1 cudnn=$2
    local script="$OUT/profile_$name.py"
    local log="$OUT/profile_$name.txt"

    # profile_gpt2cu.py hard-codes USE_CUDNN=1 and may call sudo, so run a patched copy:
    # force a rebuild with the requested setting, never ask for a sudo password, and do not
    # try to lock the GPU clocks, which is not allowed on a MIG slice
    sed -e 's/\["make", "profile_gpt2cu"/["make", "-B", "profile_gpt2cu"/' \
        -e "s/\"USE_CUDNN=1\"\])/\"USE_CUDNN=$cudnn\"])/" \
        -e 's/options = subprocess.check_output(\["modprobe".*/options = "NVreg_RestrictProfilingToAdminUsers=0"/' \
        -e 's/cmd = \[NCU, "--set", "full",/cmd = [NCU, "--clock-control", "none", "--set", "full",/' \
        profile_gpt2cu.py > "$script"
    if ! grep -q "\"USE_CUDNN=$cudnn\"" "$script" || ! grep -q '"make", "-B"' "$script" ||
       grep -q '"modprobe"' "$script" || ! grep -q '"--clock-control", "none"' "$script"; then
        note "profile $name: could not patch profile_gpt2cu.py"
        return
    fi

    echo "== profile $name: ncu (this takes a while)"
    rm -f profile.ncu-rep
    if python3 "$script" > "$log" 2>&1; then
        mv -f profile.ncu-rep "$OUT/profile_$name.ncu-rep"
        note "profile $name: ok (profile_$name.txt)"
        sed -n '/^Kernel type summaries:/,$p' "$log" >> "$SUMMARY"
        return
    fi
    [ -f profile.ncu-rep ] && mv -f profile.ncu-rep "$OUT/profile_$name.ncu-rep"

    if ! command -v nsys >/dev/null 2>&1; then
        note "profile $name: ncu FAILED and nsys not found (see profile_$name.txt)"
        return
    fi
    echo "== profile $name: ncu failed, trying nsys"
    if make -B profile_gpt2cu NO_MULTI_GPU=1 USE_CUDNN="$cudnn" > "$OUT/build_profile_$name.txt" 2>&1 &&
       nsys profile --stats=true -o "$OUT/nsys_$name" ./profile_gpt2cu > "$OUT/nsys_$name.txt" 2>&1; then
        # nsys times cover one layer only, ncu's script is what scales them to 12
        note "profile $name: ncu FAILED, nsys ok (nsys_$name.txt, 1 layer)"
    else
        note "profile $name: FAILED (see profile_$name.txt, nsys_$name.txt)"
    fi
}

if [ "$STAGE" = all ] || [ "$STAGE" = profile ]; then
    note ""
    run_profile bf16 0
    run_profile bf16_cudnn 1
fi

# ---------------------------------------------------------------------------
# standalone kernel benchmarks
# note: only attention_forward 5 uses the low precision type, the others are FP32.
# BF16 matmul and attention backward times come from the profile stage.

run_bench() {
    # program, version, description
    local prog=$1 v=$2 desc=$3
    local log="$OUT/kernel_${prog}_v$v.txt"

    echo "== kernel: $prog version $v"
    if ! (cd dev/cuda && make -B "$prog") > "$OUT/build_kernel_$prog.txt" 2>&1; then
        note "$prog: BUILD FAILED (see build_kernel_$prog.txt)"
        return
    fi
    if (cd dev/cuda && "./$prog" "$v") > "$log" 2>&1; then
        note "$prog version $v, $desc:"
    else
        note "$prog version $v: FAILED (see kernel_${prog}_v$v.txt)"
    fi
    grep -E '^((sqrt_)?block_size|time )' "$log" | sed 's/^/    /' >> "$SUMMARY"
}

if [ "$STAGE" = all ] || [ "$STAGE" = kernel ]; then
    note ""
    run_bench attention_forward  2 "existing naive flash attention, FP32, B=8 T=1024"
    run_bench attention_forward  4 "cuBLAS + softmax, FP32, B=8 T=1024"
    run_bench attention_forward  5 "cuBLAS + softmax, low precision, B=8 T=1024"
    run_bench attention_backward 8 "current in-place softmax backward, FP32, B=4 T=1024"
    run_bench matmul_forward     3 "cuBLASLt, FP32, B=32 T=1024"
    run_bench matmul_backward    1 "FP32, B=8 T=1024"
fi

echo
echo "================ summary ($SUMMARY)"
cat "$SUMMARY"
