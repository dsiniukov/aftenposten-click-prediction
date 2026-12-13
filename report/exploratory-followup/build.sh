#!/usr/bin/env bash
# Build the exploratory review draft (the v1.0 report plus the December 2026 follow-up). Not a release.
#
#   report/exploratory-followup/build.sh            compile report/build/exploratory-followup/report-exploratory-review.pdf
#   report/exploratory-followup/build.sh --sources  first regenerate tables/, generated/followup-numbers.tex and the
#                                                   follow-up figures from runs/followup (owner only; run ids in RUNS.env)
#
# Part I inputs the v1.0 report sources in report/ (checked against SHA256SUMS-v1.0, never regenerated here).
# Output goes to report/build/exploratory-followup/ (git-ignored). PYTHON defaults to python3 with the locked packages
# (requirements.lock; the figures also need requirements-figures.lock).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
py="${PYTHON:-python3}"
(cd "$here/.." && shasum -a 256 -c "$here/SHA256SUMS-v1.0" >/dev/null) \
  || { echo "report/ v1.0 sources differ from SHA256SUMS-v1.0" >&2; exit 1; }
if [[ "${1:-}" == "--sources" ]]; then
  # shellcheck disable=SC1091
  source "$here/RUNS.env"
  (cd "$repo" && PYTHONPATH=src "$py" scripts/followup_tables.py --tune-run "$TUNE_RUN" \
     --curve-run "$CURVE_RUN" --analyse-run "$ANALYSE_RUN" --audit-run "$AUDIT_RUN" \
     --reconstruct-run "$RECONSTRUCT_RUN" --pilot-run "$PILOT_RUN" --evaluate-run "$EVALUATE_RUN")
  (cd "$repo" && PYTHONPATH=src "$py" scripts/followup_figures.py)
fi
(cd "$repo" && PYTHONPATH=src "$py" scripts/followup_tables.py --check)
if ! command -v latexmk >/dev/null && [[ -d /Library/TeX/texbin ]]; then PATH="/Library/TeX/texbin:$PATH"; fi
export SOURCE_DATE_EPOCH=1796774400 FORCE_SOURCE_DATE=1
out="$repo/report/build/exploratory-followup"
mkdir -p "$out"
(cd "$here" && latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir="$out" \
   report-exploratory-review.tex)
echo "built report/build/exploratory-followup/report-exploratory-review.pdf"
