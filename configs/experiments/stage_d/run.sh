#!/usr/bin/env bash
# Stage D: the hyperparameter experiments on U-L, one after another, unattended.
# Every run trains, then is evaluated (885 validation glyphs, raw weights and both
# moving averages), then the next run starts. At the end analyze.py writes the report.
#
#   bash configs/experiments/stage_d/run.sh --tmux        the whole queue, in a tmux session
#   bash configs/experiments/stage_d/run.sh --dry-run     print the commands only
#   bash configs/experiments/stage_d/run.sh lr3e4-s2027   chosen runs, in this terminal
#
# A finished run is skipped and an interrupted run resumes, so starting it again is
# safe. A failed run does not stop the others. Run ids are the names of the YAML files
# next to this script.
#
# Environment variables:
#   SUFFIX       added to every run name, for smoke tests (SUFFIX=-smoke)
#   EPOCHS       replaces the LDM epochs of every run (EPOCHS=1 for a smoke test)
#   EVAL_LIMIT   evaluate only the first N validation glyphs (smoke test)
#   NO_EVAL=1    train only

set -u
cd "$(dirname "$0")/../../.."

here=configs/experiments/stage_d
logs=outputs/_experiments/stage_d
session=stage-d
# In priority order: if the time runs out, the last ones are the least important.
default_runs="lr3e4-s2027 lr1e3-s2027 lr3e4-s2028 lr1e3-s2028 lr3e4-s2029 lr1e3-s2029 \
vqa-s2027 vqc-s2027 g8-s2027 g8-s2028 ep100-s2027 lr3e3-s2027 ep400-s2027"
decays="0.999 0.9999"

vq_source() {
    case "$1" in
        vqa-*) echo exp-vq-a ;;
        vqc-*) echo exp-vq-c ;;
        *) echo exp-vq-b ;;
    esac
}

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
    source_run=$(vq_source "$id")
    if [ ! -d "outputs/$source_run/vqvae/model" ]; then
        echo "no trained VQ-VAE in outputs/$source_run/vqvae/model (needed by $id)" >&2
        exit 1
    fi
done

if [ "$use_tmux" -eq 1 ]; then
    if tmux has-session -t "$session" 2> /dev/null; then
        echo "tmux session '$session' already exists: tmux attach -t $session" >&2
        exit 1
    fi
    tmux new-session -d -s "$session" \
        -e "SUFFIX=${SUFFIX:-}" -e "EPOCHS=${EPOCHS:-}" \
        -e "EVAL_LIMIT=${EVAL_LIMIT:-}" -e "NO_EVAL=${NO_EVAL:-}" \
        "bash $0 ${runs[*]}; echo; echo 'Finished. Press Enter to close.'; read"
    echo "Started in tmux. Attach with: tmux attach -t $session"
    exit 0
fi

mkdir -p "$logs/eval"
table="$logs/runs.tsv"
[ -f "$table" ] || printf 'finished\trun\tstatus\tseconds\tvram_mib\tresumed\n' > "$table"
export MLFLOW_DISABLE_AGENT_HINT=1

names=()
for id in "${runs[@]}"; do
    name="exp-d-${id}${SUFFIX:-}"
    names+=("$name")
    source_run=$(vq_source "$id")
    done_file="outputs/$name/.stage_d_done"

    if [ ! -f "$done_file" ]; then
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
        if [ "$dry_run" -eq 0 ]; then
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
        fi
    else
        echo "[$name] already trained, skipping"
    fi

    # Evaluate the raw best model and the best of each moving average.
    if [ -f "$done_file" ] && [ -z "${NO_EVAL:-}" ] && [ ! -f "$logs/eval/$name/.done" ]; then
        specs=("$name")
        for decay in $decays; do specs+=("$name@$decay"); done
        eval_flags=(--seeds 1 --out "$logs/eval/$name")
        [ -n "${EVAL_LIMIT:-}" ] && eval_flags+=(--limit "$EVAL_LIMIT")
        echo "[$name] evaluate: ${specs[*]}"
        if [ "$dry_run" -eq 0 ]; then
            mkdir -p "$logs/eval/$name"
            if uv run python configs/experiments/stage_b/evaluate.py "${eval_flags[@]}" "${specs[@]}" \
                > "$logs/eval/$name/evaluate.log" 2>&1; then
                touch "$logs/eval/$name/.done"
            else
                echo "[$name] evaluation failed; see $logs/eval/$name/evaluate.log"
            fi
        fi
    fi
done

[ "$dry_run" -eq 1 ] && exit 0
if [ -z "${NO_EVAL:-}" ] && [ -z "${SUFFIX:-}" ]; then
    uv run python "$here/analyze.py" 2>&1 | tee "$logs/analyze.log"
fi
