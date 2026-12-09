#!/bin/sh
# Rebuild the report: tables/figures must exist (python make_report_assets.py in the repository root).
set -e
python3 fill_text.py "MUSK_NOAUG_R2=0.65--0.71" "MUSK_AUG_R2=0.88 for PCE-HDMR, 0.92 for EBM" "MUSK_Q2LOO=0.89" \
  "MUSK_Q2VAL=0.81" "MUSK_AUC=0.93 and 0.96 against 0.89" "MUSK_J10=0.60--0.71" \
  "FAIL_C2VAR=0.87 on MAGIC and 0.26 on Musk" "FAIL_CORR=0.8--1.0"
pdflatex -interaction=nonstopmode Amini_Ali.tex >/dev/null
bibtex Amini_Ali >/dev/null
pdflatex -interaction=nonstopmode Amini_Ali.tex >/dev/null
pdflatex -interaction=nonstopmode Amini_Ali.tex >/dev/null
echo "built Amini_Ali.pdf"
