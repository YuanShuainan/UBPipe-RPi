.PHONY: test compile clean

test:
	python -m unittest discover -s tests -v

compile:
	python -m compileall -q tools tests

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete
