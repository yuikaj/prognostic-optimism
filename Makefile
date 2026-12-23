PY := .venv/bin/python
# Any interpreter from 3.9 up: `make install PYTHON=python3.12`
PYTHON ?= python3

.PHONY: help install data test test-published describe protocols random external clinical baseline luad audit figures all clean

help:
	@echo "  make install    create .venv and install the package"
	@echo "  make data       fetch both cohorts and build the aligned cache"
	@echo "  make test       run the test suite"
	@echo "  make test-published  recompute the external-validation intervals (needs data)"
	@echo "  make describe   cohort summary -> reports/00_cohorts.json"
	@echo "  make protocols  four-protocol comparison -> reports/01_protocols.json"
	@echo "  make random     random-signature null -> reports/02_random_signatures.json"
	@echo "  make external   both-direction external validation -> reports/03_external.json"
	@echo "  make clinical   calibration + net benefit -> reports/04_clinical_utility.json"
	@echo "  make baseline   signature vs the free clinical variables"
	@echo "  make luad       repeat the protocol ladder in a second cancer"
	@echo "  make audit      self-filling reporting checklist -> AUDIT.md"
	@echo "  make figures    redraw every figure from the result files"
	@echo "  make all        every experiment, then the figures"

install:
	$(PYTHON) -c 'import sys; sys.exit(sys.version_info < (3, 9) and "needs Python 3.9 or newer; try make install PYTHON=python3.12")'
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --quiet --upgrade pip
	$(PY) -m pip install --quiet -e ".[dev]"

# Roughly 1GB over the network and a minute of parsing. cBioPortal moved the
# datahub off S3; the old cbioportal-datahub.s3.amazonaws.com paths now return
# AccessDenied rather than a 404, which reads like a network fault and is not.
data:
	mkdir -p data/raw data/interim
	cd data/raw && for study in brca_tcga_pan_can_atlas_2018 brca_metabric; do \
	  test -f $$study.tar.gz || curl -fsSL -o $$study.tar.gz \
	    https://datahub.assets.cbioportal.org/$$study.tar.gz; \
	  tar -xzf $$study.tar.gz -C ../interim; \
	done
	$(PY) -c "from prognostic.data import cache_aligned; print(cache_aligned())"

test:
	$(PY) -m pytest -q

# Rebuilds the published external-validation intervals from the cohorts and
# compares every field. CPU only, no downloads; about fifteen minutes.
test-published:
	$(PY) -m pytest -q -m slow

describe:
	$(PY) scripts/00_describe_cohorts.py

protocols:
	$(PY) scripts/01_protocols.py

random:
	$(PY) scripts/02_random_signatures.py

external:
	$(PY) scripts/03_external.py

clinical:
	$(PY) scripts/04_clinical_utility.py

baseline:
	$(PY) scripts/06_clinical_baseline.py

# The second disease needs its own download and its own cache; it is analysed
# alone, on its own gene axis, so it is not part of the aligned pair.
luad:
	mkdir -p data/raw data/interim
	cd data/raw && test -f luad_tcga_pan_can_atlas_2018.tar.gz || curl -fsSL \
	  -o luad_tcga_pan_can_atlas_2018.tar.gz \
	  https://datahub.assets.cbioportal.org/luad_tcga_pan_can_atlas_2018.tar.gz
	tar -xzf data/raw/luad_tcga_pan_can_atlas_2018.tar.gz -C data/interim \
	  luad_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt \
	  luad_tcga_pan_can_atlas_2018/data_clinical_patient.txt
	$(PY) -c "from prognostic.data import cache_cohort; cache_cohort('luad')"
	$(PY) scripts/01_protocols.py --cohort luad
	$(PY) scripts/02_random_signatures.py --cohort luad

audit:
	$(PY) scripts/05_audit.py

figures:
	$(PY) scripts/make_figures.py

all: describe protocols random external clinical baseline luad audit figures

clean:
	rm -rf data/interim data/processed
