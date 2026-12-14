#!/usr/bin/env bash
# Train the stage B U-Nets one after another, for example overnight in tmux.
# Every run uses the VQ-VAE of exp-vq-b (copied, never retrained).
#
#   bash configs/experiments/stage_b/run.sh --tmux            u-l, u-m, u-s and u-xs in a tmux session
#   bash configs/experiments/stage_b/run.sh u-m u-s           the chosen runs, in this terminal
#   bash configs/experiments/stage_b/run.sh --dry-run         print the commands only
#
# A finished run is skipped and an interrupted run resumes, so starting it again is safe.
# A failed run does not stop the others.
#
# Environment variables:
#   SUFFIX     added to every run name, for smoke tests (SUFFIX=-smoke)
#   EPOCHS     replaces the LDM epochs in the YAML files (200)
#   VQ_SOURCE  run whose VQ-VAE is copied (default exp-vq-b)

set -u
cd "$(dirname "$0")/../../.."

here=configs/experiments/stage_b
logs=outputs/_experiments/stage_b
session=stage-b
source_run="${VQ_SOURCE:-exp-vq-b}"
default_runs="u-l u-m u-s u-xs"

use_tmux=0
dry_run=0
runs=()
for arg in "$@"; do
    case "$arg" in
        --tmux) use_tmux=1 ;;
        --dry-run) dry_run=1 ;;
        -*) echo "unknown option: $arg" >&2; exit 2 ;;
        *) runs+=("$arg") ;;
    esac
done
[ ${#runs[@]} -eq 0 ] && read -r -a runs <<< "$default_runs"

for id in "${runs[@]}"; do
    if [ ! -f "$here/$id.yaml" ]; then
        echo "no such run: $id (looked for $here/$id.yaml)" >&2
        exit 2
    fi
done

if [ ! -d "outputs/$source_run/vqvae/model" ]; then
    echo "no trained VQ-VAE in outputs/$source_run/vqvae/model" >&2
    exit 1
fi

if [ "$use_tmux" -eq 1 ]; then
    if tmux has-session -t "$session" 2> /dev/null; then
        echo "tmux session '$session' already exists: tmux attach -t $session" >&2
        exit 1
    fi
    tmux new-session -d -s "$session" \
        -e "SUFFIX=${SUFFIX:-}" -e "EPOCHS=${EPOCHS:-}" -e "VQ_SOURCE=$source_run" \
        "bash $0 ${runs[*]}; echo; echo 'Finished. Press Enter to close.'; read"
    echo "Started in tmux. Attach with: tmux attach -t $session"
    exit 0
fi

mkdir -p "$logs"
table="$logs/runs.tsv"
[ -f "$table" ] || printf 'finished\trun\tstatus\tseconds\tvram_mib\tresumed\n' > "$table"

for id in "${runs[@]}"; do
    name="exp-unet-${id#u-}${SUFFIX:-}"
    done_file="outputs/$name/.stage_b_done"
    if [ -f "$done_file" ]; then
        echo "[$name] already finished, skipping"
        continue
    fi

    flags=(--name "$name")
    resumed=0
    if [ -f "outputs/$name/ldm/last.ckpt" ]; then
        flags+=(--ldm.resume)
        resumed=1
    fi
    [ -n "${EPOCHS:-}" ] && flags+=(--ldm.epochs "$EPOCHS")
    command=(uv run hanzigen train-ldm --config "$here/$id.yaml" "${flags[@]}")

    # Give the run its own copy of the VQ-VAE, its record and the train/val split.
    echo "[$name] copy the VQ-VAE and the split from $source_run"
    echo "[$name] ${command[*]}"
    [ "$dry_run" -eq 1 ] && continue
    mkdir -p "outputs/$name/vqvae" "outputs/$name/splits"
    [ -d "outputs/$name/vqvae/model" ] || cp -r "outputs/$source_run/vqvae/model" "outputs/$name/vqvae/model"
    [ -f "outputs/$name/vqvae/config.yaml" ] || cp "outputs/$source_run/vqvae/config.yaml" "outputs/$name/vqvae/config.yaml"
    for file in train.txt val.txt; do
        [ -f "outputs/$name/splits/$file" ] || cp "outputs/$source_run/splits/$file" "outputs/$name/splits/$file"
    done

    # GPU memory in use before the run, and the highest value seen while it runs.
    gpu_used() { nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; }
    baseline=$(gpu_used)
    samples=$(mktemp)
    ( while true; do gpu_used >> "$samples"; sleep 5; done ) &
    sampler=$!

    started=$(date +%s)
    "${command[@]}" > "$logs/$name.log" 2>&1
    code=$?
    seconds=$(( $(date +%s) - started ))

    kill "$sampler" 2> /dev/null
    wait "$sampler" 2> /dev/null
    peak=$(sort -n "$samples" | tail -1)
    rm -f "$samples"
    vram=$(( ${peak:-0} - ${baseline:-0} ))

    if [ "$code" -eq 0 ]; then
        status=ok
        touch "$done_file"
    else
        status="failed($code)"
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$(date -Iseconds)" "$name" "$status" "$seconds" "$vram" "$resumed" >> "$table"
    echo "[$name] $status in ${seconds}s, about ${vram} MiB of GPU memory; log: $logs/$name.log"
done

[ "$dry_run" -eq 1 ] && exit 0
names=()
for id in "${runs[@]}"; do names+=("exp-unet-${id#u-}${SUFFIX:-}"); done
MLFLOW_DISABLE_AGENT_HINT=1 uv run python "$here/summarize.py" "${names[@]}" | tee "$logs/summary.md"
