PACKAGE         := laserbeamsize
GITHUB_USER     := scottprahl

PY_VERSION      ?= 3.14
UV              ?= uv
RUN             := $(UV) run --extra dev
RUN_DOCS        := $(UV) run --extra docs
RUN_LITE        := $(UV) run --extra lite
RM              ?= rm -f
RMR             ?= rm -rf

DOCS_DIR        := docs
HTML_DIR        := $(DOCS_DIR)/_build/html
OUT_ROOT        := _site
OUT_DIR         := $(OUT_ROOT)/$(PACKAGE)
STAGE_DIR       := .lite_src
DOIT_DB         := .jupyterlite.doit.db
LITE_CONFIG     := $(PACKAGE)/jupyter_lite_config.json

# --- GitHub Pages deploy config ---
PAGES_BRANCH    := gh-pages
WORKTREE        := .gh-pages
REMOTE          := origin

# --- server config (override on CLI if needed) ---
HOST            := 127.0.0.1
PORT            := 8000

# the wheel is tested on the oldest supported Python and on PY_VERSION
DIST_PYTHONS    := 3.11 $(PY_VERSION)
VERSION         := $(shell sed -n 's/^__version__ = "\(.*\)"/\1/p' $(PACKAGE)/__init__.py)
WHEEL           := dist/$(PACKAGE)-$(VERSION)-py3-none-any.whl
DIST_FILES      := $(WHEEL) dist/$(PACKAGE)-$(VERSION).tar.gz

PYTEST_OPTS     :=
SPHINX_OPTS     := -T -E -b html -d $(DOCS_DIR)/_build/doctrees -D language=en
PYLINT_TARGETS  := $(PACKAGE)/*.py tests/*.py .github/scripts/*.py docs/conf.py
BLACK_TARGETS   := $(PACKAGE) tests .github/scripts/*.py docs/conf.py
PYREFLY_OPTS    := --error unnecessary-type-conversion
PYREFLY_TARGETS := $(PACKAGE) tests
YAML_TARGETS    := .github/workflows/citation.yaml .github/workflows/pypi.yaml .github/workflows/test.yaml .readthedocs.yaml
RST_TARGETS     := README.rst CHANGELOG.rst $(DOCS_DIR)/index.rst $(DOCS_DIR)/changelog.rst $(wildcard $(DOCS_DIR)/jones-or-mueller.rst)
RST_AUTOMODULE_TARGETS := $(wildcard $(DOCS_DIR)/$(PACKAGE).rst) $(DOCS_DIR)/analysis.rst $(DOCS_DIR)/background.rst $(DOCS_DIR)/display.rst $(DOCS_DIR)/gaussian.rst $(DOCS_DIR)/image_tools.rst $(DOCS_DIR)/m2_display.rst $(DOCS_DIR)/m2_fit.rst

.PHONY: help
help:
	@echo "Build Targets:"
	@echo "  dist           - Build sdist+wheel locally"
	@echo "  html           - Build Sphinx HTML documentation"
	@echo "  lab            - Start jupyterlab"
	@echo "  readme         - Generate images used in README.rst"
	@echo "  venv           - Install dependencies with uv"
	@echo ""
	@echo "Test Targets:"
	@echo "  coverage       - Run pytest with package coverage reporting"
	@echo "  test           - Run pytest on python files"
	@echo "  note-test      - Test all notebooks for errors"
	@echo "  physverify     - Check results against references from the physics"
	@echo ""
	@echo "Lint Targets:"
	@echo "  lint           - Run ruff, black, pylint, and pyrefly checks"
	@echo "  black          - Reformat code in place with black"
	@echo "  black-check    - Verify formatting without changing files"
	@echo "  pylint-check   - Lint with pylint"
	@echo "  pyrefly-check  - Type-check package and tests"
	@echo "  ruff-check     - Lint all .py and .ipynb files"
	@echo ""
	@echo "Packaging Targets:"
	@echo "  rcheck         - Distribution release checks"
	@echo "  release-check  - Check that the version and changelog are ready"
	@echo "  dist-check     - Check package metadata and test the built wheel"
	@echo "  manifest-check - Validate MANIFEST"
	@echo "  pyroma-check   - Validate overall packaging"
	@echo "  rst-check      - Validate all RST files"
	@echo "  yaml-check     - Validate YAML files"
	@echo ""
	@echo "JupyterLite Targets:"
	@echo "  lite           - Build JupyterLite site into $(OUT_DIR)"
	@echo "  lite-serve     - Serve $(OUT_DIR) at http://$(HOST):$(PORT)"
	@echo "  lite-deploy    - Upload to github"
	@echo ""
	@echo "Clean Targets:"
	@echo "  clean          - Remove build caches and docs output"
	@echo "  lite-clean     - Remove JupyterLite outputs"
	@echo "  realclean      - clean + remove $(VENV)"

.PHONY: venv
venv:
	@$(UV) sync --python $(PY_VERSION) --extra dev --extra docs --extra lite

.PHONY: dist
dist:
	$(RUN) python -m build
	
.PHONY: test
test:
	$(RUN) pytest $(PYTEST_OPTS) tests --ignore=tests/test_all_notebooks.py

.PHONY: coverage
coverage:
	@$(RM) .coverage
	$(RUN) pytest $(PYTEST_OPTS) --cov --cov-report= --cov-fail-under=0 tests --ignore=tests/test_all_notebooks.py
	@$(RUN) coverage report
	@$(RUN) coverage html
	@echo "HTML report in htmlcov/index.html"

.PHONY: note-test
note-test:
	$(RUN) pytest --verbose tests/test_all_notebooks.py

.PHONY: physverify
physverify:
	$(RUN) --group dev pytest --verbose tests/test_physverify.py

.PHONY: html
html:
	@mkdir -p "$(HTML_DIR)"
	$(RUN_DOCS) sphinx-build $(SPHINX_OPTS) "$(DOCS_DIR)" "$(HTML_DIR)"
	@command -v open >/dev/null 2>&1 && open "$(HTML_DIR)/index.html" || true

.PHONY: lint
lint:
	@$(MAKE) ruff-check
	@$(MAKE) black-check
	@$(MAKE) pylint-check
	@$(MAKE) pyrefly-check
	@echo "✅ Lint checks complete"

.PHONY: black
black:
	$(RUN) black $(BLACK_TARGETS)

.PHONY: black-check
black-check:
	@$(RUN) black --check --diff $(BLACK_TARGETS)

.PHONY: pyrefly-check
pyrefly-check:
	$(RUN) pyrefly check $(PYREFLY_OPTS) $(PYREFLY_TARGETS)

.PHONY: pylint-check
pylint-check:
	@$(RUN) pylint $(PYLINT_TARGETS)

.PHONY: yaml-check
yaml-check:
	@$(RUN) yamllint $(YAML_TARGETS)

.PHONY: rst-check
rst-check:    ## Validate all RST files
	@$(RUN) rstcheck $(RST_TARGETS)
	@$(RUN) rstcheck --ignore-directives automodapi $(RST_AUTOMODULE_TARGETS)

.PHONY: ruff-check
ruff-check:
	$(RUN) ruff check

.PHONY: manifest-check
manifest-check:
	$(RUN) check-manifest

.PHONY: pyroma-check
pyroma-check:
	$(RUN) pyroma -d .

# Needs dist/ from `make dist` or `make lite`.  -P keeps the source directory off
# sys.path, so the tests import the installed wheel and not the working copy.
.PHONY: dist-check
dist-check:
	@test -f "$(WHEEL)" || { echo "❌ $(WHEEL) not found; run 'make dist' first"; exit 1; }
	$(RUN) twine check --strict $(DIST_FILES)
	@set -e; for v in $(DIST_PYTHONS); do \
	  echo "==> Testing $(WHEEL) with Python $$v"; \
	  $(UV) run --isolated --no-project --python $$v --with "$(WHEEL)" --with pytest --with imageio \
	    python -P -m pytest -q tests --ignore=tests/test_all_notebooks.py; \
	done

.PHONY: release-check
release-check:
	@$(UV) run --no-project python .github/scripts/release_check.py

# release-check is first so that a forgotten version or changelog date stops the
# run before realclean deletes .venv; after that, the fastest checks come first.
# `lite` also builds the sdist and wheel that dist-check tests.
.PHONY: rcheck
rcheck:
	@echo "Running all release checks..."
	@$(MAKE) release-check
	@$(MAKE) realclean
	@$(MAKE) venv
	@$(MAKE) lint
	@$(MAKE) yaml-check
	@$(MAKE) rst-check
	@$(MAKE) manifest-check
	@$(MAKE) pyroma-check
	@$(MAKE) coverage
	@$(MAKE) physverify
	@$(MAKE) html SPHINX_OPTS="$(SPHINX_OPTS) -W --keep-going"
	@$(MAKE) lite
	@$(MAKE) dist-check
	@$(MAKE) note-test
	@echo "✅ Release checks complete"

.PHONY: readme
readme:
	@echo "Creating readme images..."
	@cd docs/images && $(RUN) python run_notebook.py readme_images.ipynb

.PHONY: lite
lite: lite-clean $(LITE_CONFIG) dist
	@echo "==> Staging notebooks & images from docs -> $(STAGE_DIR)"
	@$(RMR) "$(STAGE_DIR)"; mkdir -p "$(STAGE_DIR)"
	/bin/cp docs/*.ipynb "$(STAGE_DIR)"
	$(RUN) python -m jupyter nbconvert --clear-output --inplace "$(STAGE_DIR)"/*.ipynb
	@mkdir -p "$(STAGE_DIR)/images"
	@/bin/cp "$(DOCS_DIR)"/images/*.png "$(STAGE_DIR)/images/"
	@/bin/cp "$(DOCS_DIR)"/images/*.pgm "$(STAGE_DIR)/images/"
	@/bin/cp "$(DOCS_DIR)"/images/*.tif "$(STAGE_DIR)/images/"
	@/bin/cp "$(DOCS_DIR)"/images/*.npy "$(STAGE_DIR)/images/"

	@echo "==> Building JupyterLite"
	@$(RUN_LITE) python -m jupyter lite build \
		--config="$(LITE_CONFIG)" \
		--contents="$(STAGE_DIR)" \
		--output-dir="$(OUT_DIR)"
	@touch "$(OUT_DIR)/.nojekyll"  # Adding .nojekyll for GitHub Pages

.PHONY: lite-serve
lite-serve:
	@test -d "$(OUT_DIR)" || { echo "❌ run 'make lite' first"; exit 1; }
	@echo "Serving at"
	@echo "   http://$(HOST):$(PORT)/$(PACKAGE)/?disableCache=1"
	@echo ""
	$(RUN) python -m http.server -d "$(OUT_ROOT)" --bind $(HOST) $(PORT)

.PHONY: lite-deploy
lite-deploy: 
	@echo "==> Sanity check"
	@test -d "$(OUT_DIR)" || { echo "❌ Run 'make lite' first"; exit 1; }

	@echo "==> Ensure $(PAGES_BRANCH) branch exists"
	@if ! git show-ref --verify --quiet refs/heads/$(PAGES_BRANCH); then \
	  CURRENT=$$(git branch --show-current); \
	  git switch --orphan $(PAGES_BRANCH); \
	  git commit --allow-empty -m "Initialize $(PAGES_BRANCH)"; \
	  git switch $$CURRENT; \
	fi

	@echo "==> Setup deployment worktree"
	@git worktree remove "$(WORKTREE)" --force 2>/dev/null || true
	@git worktree prune || true
	@$(RMR) "$(WORKTREE)"
	@git worktree add "$(WORKTREE)" "$(PAGES_BRANCH)"
	@git -C "$(WORKTREE)" pull "$(REMOTE)" "$(PAGES_BRANCH)" 2>/dev/null || true

	@echo "==> Deploy $(OUT_DIR) -> $(WORKTREE)"
	@rsync -a --delete --exclude ".git*" "$(OUT_DIR)/" "$(WORKTREE)/"
	@touch "$(WORKTREE)/.nojekyll"
	@date -u +"%Y-%m-%d %H:%M:%S UTC" > "$(WORKTREE)/.pages-ping"

	@echo "==> Commit & push"
	@cd "$(WORKTREE)" && \
	  git add -A && \
	  if git diff --quiet --cached; then \
	    echo "✅ No changes to deploy"; \
	  else \
	    git commit -m "Deploy $$(date -u +'%Y-%m-%d %H:%M:%S UTC')" && \
	    git push "$(REMOTE)" "$(PAGES_BRANCH)" && \
	    echo "✅ Deployed to https://$(GITHUB_USER).github.io/$(PACKAGE)/"; \
	  fi

.PHONY: lab
lab:
	@echo "==> Launching JupyterLab with uv-managed environment"
	$(RUN) python -m jupyter lab --ServerApp.root_dir="$(CURDIR)"

.PHONY: lite-clean
lite-clean:
	@echo "==> Cleaning JupyterLite build artifacts"
	@$(RMR) "$(STAGE_DIR)"
	@$(RMR) "$(OUT_ROOT)"
	@$(RMR) "$(DOIT_DB)"
	@$(RMR) .cache dist $(PACKAGE).egg-info

.PHONY: clean
clean: lite-clean
	@echo "==> Cleaning build artifacts"	
	@find . -name '__pycache__' -type d -exec $(RMR) {} +
	@find . -name '.DS_Store' -type f -delete
	@find . -name '.ipynb_checkpoints' -type d -prune -exec $(RMR) {} +
	@find . -name '.pytest_cache' -type d -prune -exec $(RMR) {} +
	@$(RM) .coverage
	@$(RMR) htmlcov
	@$(RMR) .ruff_cache
	@$(RMR) docs/api
	@$(RMR) docs/_build


.PHONY: realclean
realclean: clean
	@echo "==> Deep cleaning: removing venv and deployment worktree"
	@git worktree remove "$(WORKTREE)" --force 2>/dev/null || true
	@git worktree prune || true
	$(RMR) "$(WORKTREE)"
	$(RMR) .venv
	@$(RM) uv.lock
