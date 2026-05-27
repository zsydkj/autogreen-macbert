.PHONY: install test demo

install:
	pip install -e .
	pip install -r requirements.txt

test:
	pytest -q

demo:
	python scripts/run_demo.py --config configs/default.yaml --output-dir outputs/demo
