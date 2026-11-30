#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex

rm -f main.aux main.blg main.log main.out
echo "Successfully compiled: main.pdf"
