#!/bin/bash
# Build report_v2.pdf and report_v2_diff.pdf (version 1 -> version 2, deletions struck out in red,
# additions underlined in blue). Needs pdflatex, bibtex and latexdiff (texlive).
set -e
cd "$(dirname "$0")"
latexdiff --type=UNDERLINE --math-markup=whole report.tex report_v2.tex > report_v2_diff.tex
# a tabular that gained a column: keep only the new column spec, latexdiff cannot mark it
python3 - <<'PY'
import re
p = "report_v2_diff.tex"
s = open(p).read()
s = re.sub(r"\\DIFdelbeginFL %DIFDELCMD < \\begin\{tabular\}\{[^}]*\}\n%DIFDELCMD < %%%\n"
           r"\\DIFdelendFL \\DIFaddbeginFL (\\begin\{tabular\}\{[^}]*\})\n\\DIFaddendFL ", r"\1\n", s)
# tables that grow wide because they show old and new numbers side by side: shrink to the page width
s = s.replace("\\begin{document}", "\\usepackage{adjustbox}\n\\begin{document}", 1)
s = re.sub(r"(\\begin\{tabular\}\{[^}]*\})", r"\\begin{adjustbox}{max width=\\linewidth}\1", s)
s = s.replace("\\end{tabular}", "\\end{tabular}\\end{adjustbox}")
open(p, "w").write(s)
PY
for doc in report_v2 report_v2_diff; do
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
  bibtex "$doc" >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
  echo "built $doc.pdf"
done
