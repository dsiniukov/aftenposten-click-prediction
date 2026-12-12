# Public research report. Run from the repository root as `make -C report <target>`.
#
#   make           compile build/aftenposten-click-prediction-report.pdf from the committed sources (TeX only)
#   make sources   regenerate generated/numbers.tex and figures/*.pdf from results/ (Python with the locked packages)
#   make check     regenerate the sources in a temporary directory and fail if they differ from the committed ones;
#                  then compile and compare the PDF with release/aftenposten-click-prediction-report-v1.0.pdf
#   make release   compile and copy the PDF to release/ (done once per report version, by the author)
#
# The build is deterministic for a fixed TeX Live release: no dates, a fixed trailer ID and no pdfTeX banner.
PYTHON ?= python3
LATEXMK ?= latexmk
NAME := aftenposten-click-prediction-report
RELEASE_PDF := ../release/$(NAME)-v1.0.pdf
export SOURCE_DATE_EPOCH := 1796774400
export FORCE_SOURCE_DATE := 1

.PHONY: all sources check release clean
all: build/$(NAME).pdf

build/$(NAME).pdf: report.tex generated/numbers.tex $(wildcard figures/*.pdf)
	@mkdir -p build
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build report.tex
	cp build/report.pdf $@

sources:
	cd .. && PYTHONPATH=src $(PYTHON) report/make_numbers.py
	cd .. && PYTHONPATH=src $(PYTHON) -m apc figures --profile print --out report/figures

check: build/$(NAME).pdf
	@rm -rf build/check && mkdir -p build/check/figures
	cd .. && PYTHONPATH=src $(PYTHON) -m apc figures --profile print --out report/build/check/figures >/dev/null
	cd .. && PYTHONPATH=src $(PYTHON) report/make_numbers.py --out report/build/check/numbers.tex >/dev/null
	cmp generated/numbers.tex build/check/numbers.tex
	@for f in figures/*.pdf; do cmp "$$f" "build/check/$$f" || exit 1; done
	@if [ -f $(RELEASE_PDF) ]; then cmp build/$(NAME).pdf $(RELEASE_PDF) && echo "report PDF matches $(RELEASE_PDF)"; \
	  else echo "no $(RELEASE_PDF) yet"; fi
	@echo "report sources match results/"

release: build/$(NAME).pdf
	cp build/$(NAME).pdf $(RELEASE_PDF)

clean:
	rm -rf build
