#!/usr/bin/env bash
# Parse the demo papers with MinerU on this machine.
# Usage (from the repo folder):
#   bash scripts/run_mineru.sh [N]                # first N papers of data/papers.yaml, default 25
#   IDS="1706.03762 2106.09685" bash scripts/run_mineru.sh   # only these (PDFs must be in data/pdfs)
# Output: data/mineru/<arxiv_id>/{middle_json.json, content_list.json, content_list_v2.json,
#         markdown.md, structured_content.json, images/, run.log}
# Wall-clock times: data/mineru/timings.txt. Models and MinerU state live in .mineru/.
set -euo pipefail
N="${1:-25}"
cd "$(dirname "$0")/.."
export MINERU_HOME="${MINERU_HOME:-$PWD/.mineru}" HF_HOME="${HF_HOME:-$PWD/.mineru/hf}"
export MINERU_TELEMETRY_DISABLED="${MINERU_TELEMETRY_DISABLED:-1}"
TIER="${TIER:-standard}"

[ -d .venv ] || python3.11 -m venv .venv
source .venv/bin/activate
if ! command -v mineru-kit >/dev/null || [ "$(command -v mineru-kit)" != "$PWD/.venv/bin/mineru-kit" ]; then
  pip install -q "mineru==4.4.0" pyyaml httpx pymupdf || pip install -q -U mineru pyyaml httpx pymupdf
fi
mineru-kit version

if [ -z "${IDS:-}" ]; then
  python scripts/download_papers.py --limit "$N"
  IDS=$(python -c "import yaml;print(' '.join(p['arxiv'] for p in yaml.safe_load(open('data/papers.yaml'))['papers'][:$N]))")
fi
mkdir -p data/mineru

# One parse, ended after LIMIT seconds: MinerU can hang while loading, and one paper must not block the rest.
LIMIT="${LIMIT:-900}"
parse_one() {
  perl -e 'alarm shift; exec @ARGV or exit 127' "$LIMIT" \
    mineru-kit parse "data/pdfs/$1.pdf" -o "$2/$1.zip" --format zip --tier "$TIER" >"$2/run.log" 2>&1
}

for id in $IDS; do
  out="data/mineru/$id"
  if [ -f "$out/middle_json.json" ]; then echo "skip $id"; continue; fi
  mkdir -p "$out"
  start=$(date +%s)
  if parse_one "$id" "$out" || { echo "retry $id"; parse_one "$id" "$out"; }; then
    secs=$(( $(date +%s) - start ))
    if unzip -oq "$out/$id.zip" -d "$out" && rm "$out/$id.zip" \
       && python scripts/render_content_lists.py "$out" >>"$out/run.log" 2>&1; then
      echo "ok   $id  ${secs}s" | tee -a data/mineru/timings.txt
    else
      echo "FAIL $id  post-processing (see $out/run.log)" | tee -a data/mineru/timings.txt
    fi
  else
    echo "FAIL $id  $(( $(date +%s) - start ))s (see $out/run.log)" | tee -a data/mineru/timings.txt
  fi
done
echo "Done. Outputs in data/mineru/"
