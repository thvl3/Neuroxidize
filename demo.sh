#!/usr/bin/env bash
# Neuroxidize demo runner.
#   ./demo.sh                  — fresh demo-tuned run, 4x speed
#   ./demo.sh bake             — pre-bake checkpoints at gens 1, 50, 500, 5000
#   ./demo.sh gen 500          — open the gen-500 checkpoint at 4x speed
#   ./demo.sh latest           — open the highest-numbered checkpoint
set -euo pipefail

cd "$(dirname "$0")"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints}"
START_SPEED="${START_SPEED:-4}"

case "${1:-run}" in
  bake)
    echo "baking checkpoints to $CHECKPOINT_DIR ..."
    cargo run --release --bin headless -- \
      --demo \
      --ticks 5000000 \
      --until-gen 5000 \
      --checkpoint-gens 1,50,500,5000 \
      --checkpoint-dir "$CHECKPOINT_DIR"
    ;;
  gen)
    target="${2:?usage: demo.sh gen <N>}"
    file=$(printf "%s/gen_%05d.bin" "$CHECKPOINT_DIR" "$target")
    if [[ ! -f "$file" ]]; then
      echo "no checkpoint at $file — run: ./demo.sh bake" >&2
      exit 1
    fi
    exec cargo run --release -- --load "$file" --demo --speed "$START_SPEED"
    ;;
  latest)
    file=$(ls "$CHECKPOINT_DIR"/gen_*.bin 2>/dev/null | sort | tail -1)
    if [[ -z "$file" ]]; then
      echo "no checkpoints in $CHECKPOINT_DIR — run: ./demo.sh bake" >&2
      exit 1
    fi
    echo "loading $file"
    exec cargo run --release -- --load "$file" --demo --speed "$START_SPEED"
    ;;
  run|"")
    exec cargo run --release -- --demo --speed "$START_SPEED"
    ;;
  *)
    echo "usage: $0 [bake|gen <N>|latest|run]" >&2
    exit 2
    ;;
esac
