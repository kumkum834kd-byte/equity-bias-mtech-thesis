.PHONY: data test lint smoke case-us case-india case-smallcap all clean

data:
	python -m equity_bias_diagnostics.io fetch --all

test:
	pytest -xvs tests/

lint:
	ruff check equity_bias_diagnostics equity_bias_mitigation
	black --check equity_bias_diagnostics equity_bias_mitigation

smoke:
	python -c "from equity_bias_diagnostics.io import load_dataset; ds = load_dataset('us_large_cap', max_tickers=5, years=1); print(f'Smoke test OK: {len(ds.prices)} price rows')"

case-us:
	python case_study_us/01_baseline.py
	python case_study_us/02_bias_audit.py
	python case_study_us/03_mitigated.py
	python case_study_us/04_compare.py

case-india:
	python case_study_india/01_baseline.py
	python case_study_india/02_bias_audit.py
	python case_study_india/03_mitigated.py
	python case_study_india/04_compare.py

case-smallcap:
	python case_study_smallcap/01_baseline.py
	python case_study_smallcap/02_bias_audit.py
	python case_study_smallcap/03_mitigated.py
	python case_study_smallcap/04_compare.py
	python case_study_smallcap/05_drift.py

all: data test case-us case-india case-smallcap

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete 2>/dev/null; true
