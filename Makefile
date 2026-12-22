PACKAGE         := laserbeamsize

PYLINT_TARGETS  := $(PACKAGE)/*.py tests/*.py .github/scripts/*.py docs/conf.py
RST_API_TARGETS := docs/analysis.rst docs/background.rst docs/display.rst docs/gaussian.rst docs/image_tools.rst docs/m2_display.rst docs/m2_fit.rst
PYREFLY_OPTS    := --error unnecessary-type-conversion
PYREFLY_TARGETS := $(PACKAGE) tests
WHEEL_TEST_DEPS := pytest imageio
EXTRA_RCHECKS   := release-check pyrefly-check
LITE_STAGE_HOOK := lite-images

include common.mk

## black          - Reformat files in place
.PHONY: black
black:
	$(RUN) black $(BLACK_TARGETS)

## lint           - Run ruff, black, pylint, and pyrefly
.PHONY: lint
lint: ruff-check black-check pylint-check pyrefly-check

## pyrefly-check  - Check types
.PHONY: pyrefly-check
pyrefly-check:
	$(RUN) pyrefly check $(PYREFLY_OPTS) $(PYREFLY_TARGETS)

## readme         - Remake images in readme
.PHONY: readme
readme:
	@cd docs/images && $(RUN) python run_notebook.py readme_images.ipynb

## release-check  - Check that the version is newer than every release
# standard library only, so --no-project avoids building an environment
.PHONY: release-check
release-check:
	@$(UV) run --no-project python .github/scripts/release_check.py

# the notebooks read these images
.PHONY: lite-images
lite-images:
	@mkdir -p "$(STAGE_DIR)/images"
	@cp docs/images/*.png docs/images/*.pgm docs/images/*.tif docs/images/*.npy "$(STAGE_DIR)/images/"
