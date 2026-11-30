.PHONY: ingest ask eval test verify clean

PYTHON ?= python
DATA ?=

ingest:
	$(PYTHON) ingest.py $(if $(DATA),--data "$(DATA)",)

ask:
	$(PYTHON) ask.py --question "$(Q)"

eval:
	$(PYTHON) eval.py

test:
	$(PYTHON) -m pytest -q

verify:
	$(PYTHON) tools/verify.py

clean:
	$(PYTHON) -c "import shutil; shutil.rmtree('index', ignore_errors=True)"

