#!/bin/bash
# Build the report and slides (needs pdflatex + bibtex; figures come from ../docs/figures).
set -e
cd "$(dirname "$0")"
for doc in report slides; do
  [ -f "$doc.tex" ] || continue
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
  if grep -q '\\bibliography' "$doc.tex"; then bibtex "$doc" >/dev/null; fi
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
  echo "built $doc.pdf"
done
