PY ?= python

.PHONY: data features benchmark robustness curve figures test all

data:               ## download the image dataset into data/ (~320 MB archive)
	$(PY) scripts/0_download_data.py

features:           ## shape features + the original course-project analysis (seconds)
	$(PY) scripts/1_features.py

benchmark:          ## all methods on 5 splits (about 10 minutes on a laptop CPU)
	$(PY) scripts/2_benchmark.py

robustness:         ## needs `benchmark` first for the CNN weights (a few minutes)
	$(PY) scripts/4_robustness.py

curve:              ## learning curves (about 30 minutes on CPU)
	$(PY) scripts/3_learning_curve.py

figures:
	$(PY) scripts/5_figures.py

test:
	$(PY) -m pytest -q tests

all: data test features benchmark robustness curve figures
