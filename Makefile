PACKAGE         := laserbeamsize

PYLINT_TARGETS  := $(PACKAGE)/*.py tests/*.py .github/scripts/*.py docs/conf.py docs/images/*.py
RST_API_TARGETS := docs/analysis.rst docs/background.rst docs/display.rst docs/gaussian.rst docs/image_tools.rst docs/m2_display.rst docs/m2_fit.rst
PYREFLY_OPTS    := --error unnecessary-type-conversion
PYREFLY_TARGETS := $(PACKAGE) tests
WHEEL_TEST_DEPS := pytest imageio
EXTRA_LINTS     := pyrefly-check

include common.mk

## pyrefly-check  - Check types
.PHONY: pyrefly-check
pyrefly-check:
	$(RUN) pyrefly check $(PYREFLY_OPTS) $(PYREFLY_TARGETS)
