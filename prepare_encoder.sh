#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
rev=ed25f3a31f01632728cabb09d1542f84ab7b0056
base="https://huggingface.co/facebook/dinov2-small/resolve/$rev"
d=assets/dinov2-small
mkdir -p "$d"
for f in config.json preprocessor_config.json model.safetensors; do
  if [[ ! -s "$d/$f" ]]; then
    curl -fLsS --retry 2 "$base/$f" -o "$d/$f.part"
    mv "$d/$f.part" "$d/$f"
  fi
done
printf '%s\n' "$rev" > "$d/upstream_revision.txt"
