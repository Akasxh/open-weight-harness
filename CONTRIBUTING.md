# Contributing to Open Weight Harness

Build from a clean checkout with Python 3.12. Use a fresh private working directory for generated runs. Keep user data, weights, operator records, private display streams and environment files out of commits and issues. Submit a small synthetic example when reporting a bug. Include the command, platform, package versions, expected decision and observed decision.

## Run the checks

The quick path installs the core and skips optional adapters.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -e .
python -B -m unittest discover -s studio/tests
python -B -m studio.evaluations.check_review
```

To run all Python checks in a fresh environment, install `uv pip install -e '.[all]'` instead and run both commands above plus `python -B -m unittest discover -s tests`. The latter checks the optional Pythia adapter against a substitute backend. The [review fixture](studio/evaluations/README.md) has ten known answers across 18 synthetic runs. No checkpoint download or provider key is required. The tests may bind temporary loopback ports.

## Reproduce the release dependencies

The release includes two hashed dependency lists for CPython 3.12. [Core](docs/environments/core-312.txt) has the two runtime dependencies. [Full](docs/environments/apple-silicon-312.txt) captures the Apple Silicon environment, including optional adapters. Use these commands from a clean source directory for the full set.

```sh
uv venv --python 3.12 .release-env
. .release-env/bin/activate
uv pip install --require-hashes --only-binary :all: -r docs/environments/apple-silicon-312.txt
uv pip install --no-deps .
uv pip check
python -B -m unittest discover -s studio/tests
python -B -m unittest discover -s tests
python -B -m studio.evaluations.check_review
```

This pins runtime dependencies. The build backend version is specified in [pyproject.toml](pyproject.toml). Other platforms may need a different resolution. Linux and non-Apple GPU configurations did not receive the same release qualification.

## Verify the distribution

Run `uv build --python .venv/bin/python` at the repository root. In a separate environment, install the wheel and run the [quickstart](README.md) **outside** the checkout. A source tree on the import path can hide missing assets. Verify the printed version, inspect the saved report and compare the original host digest with the independent check. For the browser desk run `owh desk fresh-desk` and open `fresh-desk/Start.html`. Build the standalone zip from the source root with `python -B -m tools.pack_desk dist` after `uv build`. It contains the same desk files plus `LICENSE`. Choose a new destination if the archive already exists.

Build the optional offline replay ZIP with `python -B -m tools.pack_replays dist` from the release root. It runs only the built-in scripted examples in fresh temporary folders. It verifies the saved tutorial decision and packages a start page, two reports and the license. It never reads a supplied display folder. Open the extracted **Start.html** and try all seven links offline. Verify that the protected loss selects `row-002` in the first trial and that the second trial retains it.

Use the published `SHA256SUMS` for downloaded files. Fresh replay builds have new run IDs, timestamps, timing measurements and digests. Compare the scripted decisions and case transitions across builds.

## Review conventions

- Keep the immutable starting weights. A failed or interrupted temporary edit must restore the correct parent. Include a failure-path test.
- Test behavior separately from patch integrity. Show which targets improved and which protected answers broke. Keep failed attempts visible.
- Keep the operator's raw files out of the client. Distinguish a saved edit, an abstention and a failed check. Treat a missing observation differently from a zero.
- Keep examples local by default. Document any extra dependency, model revision, memory requirement or network use.
- Test a change to the shared dashboard shell in both the normal and multi-run viewers. Review the actual HTML, JavaScript and CSS diffs before updating the asset digests in `wsp_studio/parallel.py`.
- Separate deterministic fixture results from evidence about a real editor. Performance claims need a matched comparison, explicit costs and independent verification.
