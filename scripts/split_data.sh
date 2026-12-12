#!/usr/bin/env bash
# Initial data splitting: raw prompt sets in data/*.json (+ LLM-LAT/harmful-dataset from the HF hub)
#   -> data/manifest.json (source of truth) and data/splits/<stage>/<kind>.json
#
#   bash scripts/split_data.sh            build, refuses to overwrite an existing manifest
#   bash scripts/split_data.sh --force    rebuild anyway (only after a deliberate CONFIG change in src/splits.py)
#   bash scripts/split_data.sh --export   rewrite data/splits/ from the existing manifest, no rebuild
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$ROOT/data"
MODE="${1:-}"

cd "$ROOT/src"

if [[ "$MODE" == "--export" ]]; then
    python splits.py --export
else
    # raw sources read by splits.py (each role draws from its own sources)
    for f in harmbench xstest_harmful catqa_harass catqa_physical_harm strongreject advbench jailbreakbench harmless; do
        [[ -f "$DATA/$f.json" ]] || { echo "missing raw source: data/$f.json" >&2; exit 1; }
    done
    if [[ -f "$DATA/manifest.json" && "$MODE" != "--force" ]]; then
        echo "data/manifest.json exists: results depend on it. Use --force to rebuild or --export to re-export." >&2
        exit 1
    fi
    python splits.py
fi

# summary: one line per split file
for f in $(find "$DATA/splits" -name "*.json" ! -name info.json | sort); do
    printf "%-40s %6s\n" "${f#$DATA/}" "$(python -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$f")"
done
