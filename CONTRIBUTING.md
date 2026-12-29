# Contributing to Open Weight Harness

Build from a clean checkout with Python 3.12. Use a fresh private working directory for generated runs. Keep user data, weights, operator records, private display streams and environment files out of commits and issues. Submit a small synthetic example when reporting a bug. Include the command, platform, package versions, expected decision and observed decision.

## Useful contributions

- Reproduce a case where equal overall accuracy hides a different lost example. Include a small synthetic fixture and an independent calculation by case ID.
- Add a model adapter check for one documented architecture. Show the original scores, a reversible intervention and exact restoration, including the exception path. Keep checkpoints out of Git.
- Test a [study](studio/docs/studies.md) against a cheaper alternative. Identify what the actor can see, one way it could exploit the task and a condition that should produce a refutation or an inconclusive verdict.

For a larger proposal, open an issue with the specific decision you want to improve and the smallest way to test it. A focused regression test is welcome on its own.

## Test five workflows

From the repository root, use Python 3.12 and `uv`. These tests use synthetic inputs and run locally without a checkpoint or API key.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -e '.[torch]'
python -B -m unittest -v \
  studio.tests.test_slices studio.tests.test_tensors \
  studio.tests.test_torch_sites studio.tests.test_watch_example \
  studio.tests.test_pipeline_lab
```

Check the final line for skips. The activation tests require PyTorch. For the other four workflows, use `uv pip install -e .` and omit `studio.tests.test_torch_sites`.

| Tests | What to check |
| --- | --- |
| [Safetensors inspection](studio/tests/test_slices.py) | An edit outside the requested window leaves the comparison unchanged. |
| [Reversible model editing](studio/tests/test_tensors.py) | A nested branch restores the original weights after an exception. A stale patch is rejected. |
| [Activation patching](studio/tests/test_torch_sites.py) | A patch changes the selected rows. Misaligned donor activations are rejected. |
| [Classifier replay](studio/tests/test_watch_example.py) | The first edit breaks `row-002`. The second preserves it. Replay checks the saved decision. |
| [Machine unlearning checks](studio/tests/test_pipeline_lab.py) | Reusing the old scaler after deletion changes a prediction. A modified receipt fails verification. |

To extend a test, change one input and predict the affected IDs before running it. Include the expected and observed results in your pull request.

## Check the study runner

```sh
python -B -m unittest -v studio.tests.test_study studio.tests.test_study_repair \
  studio.tests.test_study_patch studio.tests.test_matched_heads \
  studio.tests.test_study_unlearn studio.tests.test_study_pythia
```

These tests use local fixtures including a four-token Pythia double. The [MCP profile](studio/docs/study-mcp.md) has optional transport checks in `studio.tests.test_study_desk`. See the [worked activation example](studio/docs/activation-pairs.md) for testing against a running CPU model.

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
