PY ?= python
.PHONY: test test-p1 test-p2 test-p3 test-p4 test-p5 smoke lint reproduce reproduce-p1 reproduce-p2 reproduce-p3 reproduce-p4 reproduce-p5

test:      ; $(PY) -m pytest -q
test-p1:   ; $(PY) -m pytest -q tests/test_p1_blocks.py
test-p2:   ; $(PY) -m pytest -q tests/test_p2_learning.py
test-p3:   ; $(PY) -m pytest -q tests/test_p3_approx.py
test-p4:   ; $(PY) -m pytest -q tests/test_p4_generalize.py
test-p5:   ; $(PY) -m pytest -q tests/test_p5_regularize.py
lint:      ; ruff check src tests scripts --select E,F,W --ignore E501,E731,E741,E702

SCRIPTS = p1_distribution_transformer p1_perceptron p2_losses_mle p2_erm_risk p3_approximation \
          p4_bias_variance p4_double_descent p4_random_labels p5_regularizers p5_grokking
smoke:
	@for s in $(SCRIPTS); do echo "== $$s"; $(PY) scripts/$$s.py --smoke || exit 1; done

# full experiments: everything runs on a laptop CPU (total ~1-2 h)
reproduce-p1: ; $(PY) scripts/p1_distribution_transformer.py --data circles && $(PY) scripts/p1_distribution_transformer.py --data spirals && $(PY) scripts/p1_perceptron.py
reproduce-p2: ; $(PY) scripts/p2_losses_mle.py && $(PY) scripts/p2_erm_risk.py
reproduce-p3: ; $(PY) scripts/p3_approximation.py
reproduce-p4: ; $(PY) scripts/p4_bias_variance.py && $(PY) scripts/p4_double_descent.py && $(PY) scripts/p4_random_labels.py
reproduce-p5: ; $(PY) scripts/p5_grokking.py && $(PY) scripts/p5_regularizers.py
reproduce: reproduce-p1 reproduce-p2 reproduce-p3 reproduce-p4 reproduce-p5
