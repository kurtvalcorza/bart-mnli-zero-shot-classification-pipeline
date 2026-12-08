# Release verification

`tutorials/bart_zero_shot_classification_colab.ipynb` (`E2E`, **standalone** carrier) is a **release candidate**
until the exact notebook revision has executed top-to-bottom in a clean supported runtime. Unit tests, JSON
validation, code-cell compilation, the generator parity checks and `tools/validate_release_assets.py` are necessary
checks but are **not** runtime evidence under DIMER Notebook Specification 2.2 (REL8). This file is the durable
release-gate record for the notebook.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no persisted outputs or
  execution counts; no unresolved placeholder markers; every code cell is preceded by an explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `E2E` profile, the notebook-spec version
  and the standalone carrier; `metadata.dimer` declares that profile, spec `2.2`, a §3.3 pedagogical mode,
  `standalone: true` and `generated_from` (repository, revision, module SHA-256, generator);
- the standalone carrier (ST1–ST8, PAR1–PAR4): no clone, repository install or repository import on the primary
  path; one cell per carried module (`pipeline.py`, `samples.py`, `metrics.py`), each equal to its source after the
  generator's documented rewrites; the inline `MANIFEST` equal to the committed 7-entry snapshot manifest and the
  inline `PINS` equal to the `pyproject.toml` runtime pins; the notebook byte-identical (on LF) to
  `tools/build_notebook.py` output for its recorded revision; the isolated-environment install cell (managed
  CPython, `uv` wheel checked by size and SHA-256, the carried hash-locked lock installed with `--require-hashes
  --only-binary :all:`, Linux x86_64 check) and the executor-only stale-import guard; `NOTEBOOK_SOURCE` recorded in
  exports; no bare `assert` in learner cells; the review-fix markers (re-runs reload the pretrained model, the BYOD
  token budget and upload guards, the set C activity, Troubleshooting and Glossary) and no stale install or BYOD
  text;
- `MODEL_ID`/`MODEL_REVISION` bound only in the carried module cell (and repeated in the inline manifest, which the
  notebook asserts against the module before fetching), the revision a 40-hex immutable commit, and the same
  identity string in `README.md`, `MODEL_CARD.md` and `docs/WEIGHTS.md` with no stray revisions (the pinned corpus
  commit is the one allowed second hash);
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`,
  `BARTZeroShotClassificationPipeline.from_pretrained(weights_dir=...)`, `fetch_corpus` from the pinned cache path,
  `read_corpus` + `build_sample_dataset(seed=SPLIT_SEED)` / `load_byod_dataset`, `validate_dataset` per split,
  `label_names`, `check_split_disjoint`, `write_dataset_csv`, `validate_inputs` with the duplicate-label refusal
  probe, the text-hypothesis pair with its three NLI logits, `pipe.classify` with the sanity checks in both score
  modes, `majority_baseline` fitted on the training labels, `pipe.evaluate` on the pretrained model and on the
  validation and test splits after adaptation with the confusion matrices, `paired_changes` between the pretrained and
  adapted models, the category-wording activity (a freshly loaded pretrained pipeline, description sets A and B,
  paired changes), `pipe.adapt` with its explicit hyperparameters and template, `evaluation_report` and `pipe.evaluate`
  on the unseen messages, `pipe.save_artifact` with the classification setup,
  `BARTZeroShotClassificationPipeline.from_artifact` and the full-test reload-parity assertion, and the
  provenance fields `weight_format`, `weight_sha256` and the `corpus` block), the seven expected `outputs/` paths, the
  learner-facing statements (an entailment-derived softmax is not a calibrated probability, the argmax rule,
  adaptation with gold labels, the entailment and contradiction pairs, the majority baseline, macro-F1, no dispersion
  estimate, pairs above the token ceiling rejected not truncated, named exclusions, the CC BY 4.0 corpus licence)
  and the gated-off BYOD default; forbidden patterns (credential-in-URL, any `git clone` / `github.com` / repository
  import on the primary path, a mutable `revision='main'`, direct `from transformers import` / `AutoTokenizer` /
  `BartForSequenceClassification` / `softmax(` / `from huggingface_hub import` / `urllib.request` / `safetensors` /
  `torch.optim` / `.backward(` / `pipe._model` use **outside the carried module cells**, `trust_remote_code=True`,
  `pickle.load`, `torch.load(` without `weights_only=True`, `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no document makes an
  unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter (`model_card_spec: "1.1"`), single H1, the 19 required headings in order, and the
  immutable provenance section.

CI also runs `ruff check src tests tools`, `tools/build_notebook.py --check`, and the offline unit suite
(`tests/test_pipeline.py`, `tests/test_adaptation.py`, `tests/test_role_helpers.py`, `tests/test_import_boundary.py`,
`tests/test_notebook_parity.py`; injected NLI backend and corpus fetcher, temporary manifests, no weights —
`tests/test_model_backed.py` is skipped without the snapshot). These are source/provenance and unit checks. They are
**not** execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab CPU runtime (CUDA used automatically when present) | The runtime the tutorial is written for; a clean top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel or equivalent fresh container | Fresh CPU or GPU container, Python 3.12 image; the committed notebook executed verbatim in a fresh interpreter with a `google.colab` shim and **no repository checkout** (the notebook is standalone) | Reproducible clean-room executor of the same class; promotion evidence |
| Local harness (pre-flight only) | Workstation, sequential cell executor with a `google.colab` shim, pre-staged pins | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and **not** promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new CPU or CUDA runtime (Colab, or a fresh-container executor above) with
   **no repository checkout**, an empty Hugging Face cache, and no pre-staged files under the working-directory
   snapshot `weights/bart-large-mnli/` or the corpus cache `weights/banking77/` (the standalone path writes the
   manifest itself, stages the missing files from the Hub, and fetches the two pinned Banking77 files from the
   project repository, so neither directory may be seeded);
3. run the notebook top-to-bottom without editing implementation cells (form parameters at their defaults:
   `USE_BYOD = False`, `SPLIT_SEED = 42`, `TEMPLATE = 'This customer message is about {}.'`, `MULTI_LABEL = False`,
   `EPOCHS = 2`, `LEARNING_RATE = 2e-5`, `BATCH_SIZE = 16`, `TRAINABLE_DECODER_LAYERS = 2`);
4. verify that Section 1 reports `NOTEBOOK_SOURCE.repository_revision` equal to the revision recorded in
   `metadata.dimer.generated_from` and that the installed core package versions equal the inline `PINS`
   (= `pyproject.toml`): `torch==2.14.0`, `transformers==5.20.2`, `tokenizers==0.23.3`, `huggingface-hub==1.32.0`,
   `safetensors==0.8.0`, `numpy==2.5.3`. Since 2026-09-27 Section 1 installs the pins into a separate `uv`
   environment (`dimer_isolated_env/`) and routes every later code cell to one persistent Python process in it, so
   no restart is expected; since the 2026-10-03 review fixes that environment uses a managed CPython 3.12.12 and the
   hash-locked `tutorials/requirements-colab.lock.txt` (47 packages), and the runtime is Linux x86_64 only: the kernel's pre-imported packages (Colab
   imports NumPy and `cuda-bindings` before the first cell) are never replaced. Confirm the router cell prints
   `Every later code cell now runs in …dimer_isolated_env/bin/python` and the runtime record reports the pinned
   versions;
5. verify every default-path stage completes:
   - locked runtime installed into the isolated environment (the install cell prints `isolated_python` 3.12.12 and
     `locked_packages` 47; the runtime record reports the pinned versions);
   - the three carried module cells execute (defining `BARTZeroShotClassificationPipeline`, `verify_snapshot`,
     `stage_missing_files`, `validate_inputs`, `evaluation_report`, `accuracy`, `fetch_corpus`, `read_corpus`,
     `filter_records`, `build_sample_dataset`, `validate_dataset`, `label_names`, `check_split_disjoint`,
     `split_dataset`, `load_byod_dataset`, `write_dataset_csv`, `classification_metrics`, `majority_baseline`,
     `LABEL_SET` and the ceilings) with no import of the repository package;
   - the inline manifest asserted against the module's constants, then `stage_missing_files(WEIGHTS_DIR,
     allow_download=True)` reporting `['model.safetensors']` (and any other absent entry) fetched from
     `facebook/bart-large-mnli` at the immutable revision, and `verify_snapshot` returning its dict (7 files);
     `from_pretrained(weights_dir=WEIGHTS_DIR)` loading from the verified directory with `source` `local-snapshot`;
   - Section 4: `fetch_corpus` fetching the two pinned files (839,073 / 239,961 bytes) from
     `raw.githubusercontent.com` into `weights/banking77/`, 10,003 + 3,080 raw rows read, and the balanced seeded
     draw of 400 / 100 / 200 records (40 / 10 / 20 per intent) with `check_split_disjoint` reporting no shared
     message and the three dataset digests `25a4a21e…` / `ab2f1c0a…` / `fe46d678…`; the ten label phrases printed;
     `outputs/…_train.csv` written; the four dataset refusal probes each raising `ValueError`;
   - Section 5: the ceilings (`MAX_TEXT_CHARS` 8000, `MAX_TEXT_TOKENS` 1024, `MAX_LABELS` 32, `MAX_LABEL_CHARS` 100)
     and both decision rules surfaced; `validate_inputs` writing `outputs/…_input_manifest.json` (verdict `accepted`,
     one recorded rejection finding from the duplicate-label probe); `pipe.classify` on the three synthetic sentences
     with every sanity check `True` in both score modes (the card-pass smoke gave `travel` 0.9939 on the first);
   - Section 5 also shows one training message against two hypotheses with entailment, neutral and contradiction
     logits, and its ranked single-label scores over the ten descriptions;
   - Section 6: the majority baseline **fitted on the training labels** (all ten tie at 40; the alphabetically first,
     `ATM support`, is used; accuracy 10.0, macro-F1 1.82) and the pretrained zero-shot model's test score (accuracy
     ≈ 82.50, macro-F1 ≈ 81.39 on CPU float32; `ATM support` and `card arrival` the weakest descriptions), the
     per-class table with support and undefined-precision notes, the longest scored pair (60 tokens on the sample)
     and the confusion matrix; the comparison with the baseline is printed, not asserted;
   - Section 7: `pipe.adapt` printing epoch 0 as the pretrained model, 34,646,019 trainable of 407,344,131
     parameters, 2 pairs per record, and a two-epoch history (validation accuracy ≈ 84.00 → 96.00 → 98.00 in the
     recorded runs; `best_epoch` 2);
   - Section 8: the three-way comparison on the same 200 test messages with per-class F1 for all three systems, the
     adapted confusion matrix and the list of categories whose F1 fell (none in the recorded runs), and
     `outputs/…_evaluation_report.json` written; the improvement is printed, not asserted, so a negative result is
     recorded rather than stopping the run;
   - Section 9: paired changes between the pretrained and adapted models (30 corrected, 1 new error, 164 unchanged
     correct, 3 unchanged incorrect, 2 changed incorrect in the recorded runs) with up to three examples per group in
     test-split order;
   - Section 10: the category-wording activity on a freshly loaded, verified pretrained pipeline over the 100
     validation messages — description sets A and B side by side, accuracy / macro-F1 per set (84.0 / 82.61 and
     82.0 / 82.38 in the recorded runs), 17 changed predictions (7 correct→incorrect, 5 incorrect→correct, 5 to a
     different wrong category) — and `outputs/…_description_activity.json` naming the description sets and the
     checkpoint;
   - Section 11: ten unseen training-file messages (one per intent) classified with `evaluation_report` returning
     `sample-sanity` and `pipe.evaluate` returning `measured-small-sample`, `outputs/…_predictions.csv` written;
     `pipe.save_artifact` writing `outputs/…_adapter/{adapter.safetensors,manifest.json}` (56 tensors, about 139 MB)
     with the category IDs, descriptions, template and scoring configuration in its metadata, and
     `BARTZeroShotClassificationPipeline.from_artifact` rescoring all 200 test messages with identical predictions,
     score differences within 1e-5 and identical metrics (the cell raises a named error otherwise; this is a new pipeline object built
     from the saved files in the same kernel process); `outputs/…_result.json` written with `NOTEBOOK_SOURCE`, the
     model identity and licence, the snapshot block (`weight_format`, `weight_sha256`), the `corpus` block with the
     label set, the inference-contract items, the classification setup, the comparison, the paired changes, the
     wording-activity summary, the artifact digest, the reload parity, the runtime versions and device;
6. verify the exports exist and the interpretation section matches the observed path;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, Transformers, device), the model
   identifier and immutable revision, whether the model cache, the weights directory and the corpus cache were clean,
   outcome, produced outputs, the observed metrics (as observations, not a benchmark) and any warning or applicable
   `SHOULD` deviation in the tables below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release (REL11).

## Manual clean-runtime evidence

| Notebook | Commit / notebook blob | Date (UTC) | Executor | Outcome |
|---|---|---|---|---|
| `bart_zero_shot_classification_colab.ipynb` (`E2E`) | `5ecf2f2` / `f85282d2` | 2026-09-19 | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-bart-zero-shot-classification` v2; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`) | **PASSED** — 11/11 code cells ok (1 restart after install cell); 18 files, 1633 MB staged from the Hub into a clean cache; comparison {accuracy: {majority: 10, frozen: 82.5, adapted: 96}, macro_f1: {majority: 1.82, frozen: 81.39, adapted: 95.96}, delta_vs_frozen: {accuracy: 13.5, macro_f1: 14.57}, per_label_f1: {ATM support: {frozen: 33.3, adapted: 95.2}, a declined card payment: {frozen: 86.4, adapted: 97.6}, a failed top-up: {frozen: 88.9, adapted: 95}, a lost or stolen card: {frozen: 85, adapted: 90}, a transfer not received by the recipient: {frozen: 73.1, adapted: 94.7}, card arrival: {frozen: 58.3, adapted: 89.5}, changing the PIN: {frozen: 100, adapted: 100}, closing the account: {frozen: 100, adapted: 100}, the age limit: {frozen: 88.9, adapted: 97.6}, the exchange rate: {frozen: 100, adapted: 100}}}; reload parity {identical_labels: 8, of: 8}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-bart-zero-shot-classification/v2/evidence/` in the workspace |
| `bart_zero_shot_classification_colab.ipynb` (`E2E`) | `2559a76` / `9c599285` | 2026-09-19 | Local pre-flight harness (Windows, CPython 3.12.10, CPU, `google.colab` shim, pins pre-installed) | PASS — pre-flight only, **not** promotion evidence |
| `bart_zero_shot_classification_colab.ipynb` (`TASK-INFERENCE`, superseded) | `34098a7` / `f8a761ce5419` | 2026-09-14 | Kaggle CPU (`kurtvalcorza/dimer-nb2-bart-zero-shot-classification` v1) | PASS — 8/8 cells ok (1 restart after install cell), 4 outputs verified; evidence for the earlier inference-only notebook, not for the `E2E` blob |

## Recorded executions

Notebook identity is the Git blob id of `tutorials/bart_zero_shot_classification_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/bart_zero_shot_classification_colab.ipynb`). Wall times are the sum of per-cell
times reported by the executor and include the model download where it occurred; they are measurements for the
stated runtime, not general estimates.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-12-08 (00:34:10 UTC start) | `0f74604285c8794c0dc6d9a7f57f68ababd0ae06` (branch `deps/transformers-5.20.2`, unpushed; transformers 5.20.2 / huggingface-hub 1.32.0 / tokenizers 0.23.3 lock) / `03062b3c7f8376eaeced1ea5f1ed3bf0b870248e` | Colab CLI 0.8.0 sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-bart-0f74604-88df`), via the workspace `colab-cli-serial-test-suite`; not a browser `Run all`; cell order from `exec.log` (cells 1..15 in order); the branch was unpushed, so the suite was fed the committed bytes from `git cat-file` and its Git-blob check passed; input unchanged | Default settings only, no overrides; no DAT20 refusal run of this blob | 282.6 s | **One pass, no restart, 0 errors**; 15/15 code cells; VM released (`stop_verified`); the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`. Every printed line equals the 2026-11-02 default run of blob `1a77f97b` apart from timings, the carried source revision and the locked-package count (47 → 60); record in "Hosted Colab T4 run of blob `03062b3c` (2026-12-08)" below; evidence [`execution-evidence/2026-12-08-0f74604/`](execution-evidence/2026-12-08-0f74604/) |
| 2026-10-03 | `ee128d2df43d817d3eee8044c75a519e81db742e` / `7c6a436ff20dee4beb4a3ec3b9cd35472ea35e4c` (review-fix version; history since the DAT20 refusal fix) | Colab CLI sequential execution (`colab exec -f`), fresh VM, Tesla T4 (`gpu: T4`, device `cuda:0`); not a browser `Run all`, so the saved notebook has no execution counts; cell order is taken from `exec.log` (cells 1..15 in sequence) | Default settings only (`USE_BYOD = False`, set C activity not configured, every other form parameter at its default); no repository checkout; empty Hugging Face cache (all 7 snapshot files fetched) | 245.9 s | **one pass, no restart, 0 errors**; 15/15 code cells (cells 4-6 are carried module definitions with no output by design); executed code-cell sources identical to the blob; metrics below; [retained evidence](verification/2026-10-03-colab-t4/) |
| 2026-09-27 | `6141d4f` / blob `f652fd671322` (the executed file's 33 cells equal this blob; uploaded file sha256 `6676ec05ba40…`) | Google Colab, **T4** runtime; kernel Python 3.13.15; isolated environment `/content/dimer_isolated_env` (`torch 2.14.0+cu130`, `transformers 4.57.6`, `cuda:0`) | Default sample path, `Run all` with no restart: pins installed into the isolated environment, every later cell routed to its worker; snapshot staged from the Hub and verified (7 files); Banking77 fetched; refusal probes; inference contract; baseline and pretrained model; two-epoch adaptation; comparison; paired changes; wording activity; export and reload | — (pretrained test 13.9 s, adaptation 48.1 s) | **PASSED** — 15/15 code cells, execution counts 1–15, no errors. Test accuracy / macro-F1: majority (fitted on training labels) 10.0 / 1.82, pretrained 82.5 / 81.39, adapted 96.0 / 95.96 (best epoch 2; no category's F1 fell). The adapted figure differs from the CPU pre-flights (97.0 / 96.99) and equals the 2026-09-19 Kaggle T4 run, consistent with GPU non-determinism in training. Paired changes: 28 corrected, 1 new error, 164 unchanged correct, 2 unchanged incorrect, 5 changed incorrect. Wording activity (pretrained, validation): set A 84.0 / 82.61, set B 82.0 / 82.38; 17 changed (7 correct→incorrect, 5 incorrect→correct, 5 to another wrong category). Reload parity 200/200, max score difference 0.0, identical metrics |
| 2026-09-27 | This branch (isolated runtime; file sha256 `77a3a4b9359a…`, blob `f652fd671322`) | Local pre-flight in a real Jupyter kernel (Linux container, CPU; `nbclient` + `ipykernel` on managed CPython 3.12.12 with **NumPy 2.1.3 imported by an IPython startup file before the first cell**, as Colab does; `DIMER_NOTEBOOK_CI_PREINSTALLED` unset; no `uv` on PATH, so the notebook installed `uv==0.8.17` with pip; the worker's pins resolved from the PyTorch CPU index, `torch 2.14.0+cpu`; fresh working directory) | Default sample path, `Run all`: install cell created `dimer_isolated_env/` from the kernel's Python and installed the pins; router cell started the worker; all 13 routed cells ran in it with the kernel's NumPy untouched | 769 s | PASS — pre-flight only, **not** promotion evidence. 15/15 code cells, execution counts 1–15, no errors; runtime record `torch 2.14.0+cpu`, `transformers 4.57.6`, Python 3.12.12. Figures identical to the previous pre-flight: test accuracy / macro-F1 majority 10.0 / 1.82, pretrained 82.5 / 81.39, adapted 97.0 / 96.99; paired changes 30 corrected, 1 new error; wording activity A 84.0 / 82.61, B 82.0 / 82.38, 17 changed; reload parity 200/200, max score difference 0.0 |
| 2026-09-27 | `4864c5a` / blob `1ab5e1f6a8ba` (the executed file's 29 cells equal this blob) | Google Colab, **T4** runtime | Default `Run all` | — | **FAILED** in Section 1 (execution count 1; no later cell ran): `RuntimeError: Core dependencies changed while older modules were loaded: cuda-bindings: loaded=12.9.7, installed=13.4.3; numpy: loaded=2.1.3, installed=2.5.3`. Colab imports these before the first cell, so the in-kernel pinned install could not take effect without a restart, which DIMER Notebook Specification 2.2 §5 does not allow. Fixed by the isolated runtime (row above) |
| 2026-09-27 | `3fc7850` / `1ab5e1f6a8ba` (guided upgrade; file sha256 `89668a2c617d…`) | Local pre-flight harness (Linux container, CPython 3.12.12, CPU float32, `torch 2.14.0+cpu` from the PyTorch CPU index (the pinned version; not the `+cu130` wheel), `transformers 4.57.6`; pins pre-installed with `DIMER_NOTEBOOK_CI_PREINSTALLED=1`; fresh working directory with no pre-staged snapshot or corpus cache; every code cell executed in order in one fresh interpreter) | Default sample path, all 13 code cells: snapshot staged from the Hub and verified; Banking77 fetched and verified (400 / 100 / 200, digests `25a4a21e…` / `ab2f1c0a…` / `fe46d678…`); four refusal probes each rejected by its own check; text-hypothesis pair; inference contract; baseline and pretrained model; two-epoch adaptation; three-way comparison; paired changes; wording activity; export and reload | 784 s (pretrained test 89 s, adaptation 320 s, comparison 165 s, wording activity 96 s, export and reload 97 s) | PASS — pre-flight only, **not** promotion evidence. Test accuracy / macro-F1: majority (fitted on training labels) 10.0 / 1.82, pretrained 82.5 / 81.39, adapted 97.0 / 96.99 (best epoch 2; validation 84 → 96 → 98); no category's F1 fell. Paired changes: 30 corrected, 1 new error, 164 unchanged correct, 3 unchanged incorrect, 2 changed incorrect. Wording activity (pretrained, validation): set A 84.0 / 82.61, set B 82.0 / 82.38; 17 of 100 predictions changed (7 correct→incorrect, 5 incorrect→correct, 5 to another wrong category). Reload parity 200/200 identical, max score difference 0.0, identical metrics; adapter 138,590,612 bytes, 56 tensors, 10 categories recorded in its metadata. The model-backed unit tests (`tests/test_model_backed.py`) passed 5/5 against the snapshot this run staged. An earlier run of the preceding revision (file sha256 `f48bd1707d6c…`) gave the same figures and exposed the refusal-probe defect fixed in this blob |
| 2026-09-19 | `5ecf2f2` / `f85282d2` | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-bart-zero-shot-classification` v2; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`) | Default sample path, `Run all` from a fresh interpreter with an empty Hugging Face cache and no repository checkout (blob SHA-1 verified against GitHub before execution) | 325.3 s | **PASSED** — 11/11 code cells ok (1 restart after install cell); 18 files, 1633 MB staged from the Hub into a clean cache; comparison {accuracy: {majority: 10, frozen: 82.5, adapted: 96}, macro_f1: {majority: 1.82, frozen: 81.39, adapted: 95.96}, delta_vs_frozen: {accuracy: 13.5, macro_f1: 14.57}, per_label_f1: {ATM support: {frozen: 33.3, adapted: 95.2}, a declined card payment: {frozen: 86.4, adapted: 97.6}, a failed top-up: {frozen: 88.9, adapted: 95}, a lost or stolen card: {frozen: 85, adapted: 90}, a transfer not received by the recipient: {frozen: 73.1, adapted: 94.7}, card arrival: {frozen: 58.3, adapted: 89.5}, changing the PIN: {frozen: 100, adapted: 100}, closing the account: {frozen: 100, adapted: 100}, the age limit: {frozen: 88.9, adapted: 97.6}, the exchange rate: {frozen: 100, adapted: 100}}}; reload parity {identical_labels: 8, of: 8}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-bart-zero-shot-classification/v2/evidence/` in the workspace |
| 2026-09-19 | `2559a76` / `9c599285` | Local pre-flight harness (Windows, CPython 3.12.10, CPU float32, `torch 2.14.0+cu130` with `CUDA_VISIBLE_DEVICES=-1`, `transformers 4.57.6`) | Default sample path (install skipped, pins pre-installed → three carried modules → inline manifest assert → `stage_missing_files` fetched 0 of 7 entries because the snapshot was pre-staged → `verify_snapshot` 7 files → `from_pretrained` on CPU → `fetch_corpus` served from the pre-staged cache after its digest checks → 10,003 + 3,080 rows read, 400 / 100 / 200 balanced records drawn with `check_split_disjoint` clean and digests `25a4a21e…` / `ab2f1c0a…` / `fe46d678…` → four dataset refusals → input manifest + duplicate-label refusal probe → three synthetic sentences classified in both score modes with every sanity check `True` → majority baseline → frozen evaluation → `adapt` → validation + test evaluation → ten unseen messages → adapter export → reload parity) | 342.1 s | **PASSED** — 11/11 code cells; majority accuracy 10.0 / macro-F1 1.82; frozen zero-shot test 82.5 / 81.39 (54.2 s; per-label F1 from 33.3 on `ATM support` to 100 on three phrases); `adapt` 34,646,019 of 407,344,131 params, 800 pairs from 400 messages, 2 epochs, 192.6 s, validation accuracy 84.0 → 96.0 → 98.0 (`best_epoch` 2, train loss 0.289 → 0.167); **adapted test accuracy 97.0 / macro-F1 96.99 (Δ +14.5 / +15.6; every per-label F1 ≥ 92.3)**; ten unseen messages `sample-sanity` accuracy 0.8, `measured-small-sample`; adapter 138,590,612 B / 56 tensors, SHA-256 `30e53f03…`; reload parity 8/8; six exports written. Pre-flight; hosted clean-runtime run still required |
| 2026-09-14 | `34098a7` / `f8a761ce5419` (`TASK-INFERENCE`, superseded) | Kaggle CPU (`kurtvalcorza/dimer-nb2-bart-zero-shot-classification` v1) | Default sample path of the inference-only notebook: three synthetic sentences, `stage_missing_files` fetching `model.safetensors` from the Hub, `verify_snapshot`, `classify` in both modes, `sample-sanity` report | 280.7 s | **PASSED** — 8/8 code cells (1 restart after the install cell), 4 outputs verified, 1632 MB staged; does not cover the `E2E` blob |

### Hosted Colab T4 run (2026-10-03)

Printed by the run: kernel Python 3.13.15; isolated environment `/content/dimer_isolated_env`, Python 3.12.12, 47
locked packages, setup 58 s; runtime record torch `2.14.0+cu130`, transformers `4.57.6`, `cuda: True`; `NOTEBOOK_SOURCE`
`49a5548fba393aba08670b1c133b8f995caf7bd6` (the generator stamp in `metadata.dimer.generated_from.revision`, parent of
the run commit), generator `build_notebook.py/2.1`, notebook spec 2.2; snapshot `facebook/bart-large-mnli@d7645e12` 7
files fetched (1,632,153,123 bytes), `verified_files: 7`, device `cuda:0`, `source: local-snapshot`; Banking77 10,003 +
3,080 raw rows, splits 400 / 100 / 200 (40 / 10 / 20 per intent), digests `25a4a21e…` / `ab2f1c0a…` / `fe46d678…`,
longest pair 85 tokens and 0 training records cut at 256; four dataset refusal probes rejected; the text-hypothesis
pair (entailment 3.08 for the reference description) and the three synthetic sentences classified as expected in
both score modes (`travel` 0.9939); majority baseline (fitted on training labels, `ATM support`) 10.0 / 1.82;
pretrained test accuracy / macro-F1 82.5 / 81.39 (12.8 s), longest scored pair 60 tokens; `adapt` 34,646,019 of
407,344,131 parameters, 2 pairs per record, validation accuracy 84.0 → 94.0 → 98.0 (train loss 0.3126 → 0.179),
`best_epoch` 2, 42.7 s; **adapted test 96.0 / 95.96** (Δ vs pretrained +13.5 / +14.57), no category's F1 fell
(`ATM support` 33.3 → 95.2); paired changes 28 corrected, 1 new error, 164 unchanged correct, 2 unchanged incorrect,
5 changed incorrect; wording activity (pretrained, validation) set A 84.0 / 82.61, set B 82.0 / 82.38, 17 changed
(7 correct→incorrect, 5 incorrect→correct, 5 to another wrong category), set C not run; ten unseen messages
`sample-sanity` accuracy 0.9, `measured-small-sample` macro-F1 86.67; adapter 56 tensors, 138,590,612 bytes,
SHA-256 `ef40c537…`, 10 categories recorded; reload parity 200/200 identical, max score difference 0.0, identical
metrics; 7 output entries written. The comparison and paired-change figures equal the 2026-09-27 Colab T4 run of the
previous blob. These are sample-sanity observations on a 200-message sample, not benchmark claims.

| File | SHA-256 |
|---|---|
| `bart_zero_shot_classification_colab_ee128d2_colab-cli-t4_output.ipynb` | `cdf825bd521267725bcde66ac9148e9b73ca8983c94a84b3b0f0d2fd8620fba6` |
| `run_summary.json` | `0be7a5ed35735ce6a2fc73d73836bdaf6de8a27fdd099f1a89b3ed1eda114f19` |
| `exec.log` | `47446084047a08fd076ba27b96ebe09f5d0f2178adc51303f6442c09bafd1027` |

Not exercised by this run: the BYOD positive and negative runs, the optional-experiment re-run, the set C wording
activity, and an equivalent Kaggle run.

## Notebook review fixes (2026-10-03)

The 2026-10-02 review (`docs/reviews/2026-10-02-notebook-review/`, ZSC-M1..M2, ZSC-m1..m5) was fixed in the
generator, the carried `pipeline.py` / `samples.py` and the validator; see `tutorials/README.md` for the list. The
regenerated notebook is a new blob (its hosted Colab T4 run of 2026-10-03 is recorded above): the 2026-09-27 Colab T4 PASS above belongs to blob
`f652fd671322` and does not qualify it. Offline checks only (not clean-runtime evidence): unit and regression
tests, including a tiny randomly initialised stand-in model that runs the notebook's own cells through the
default BYOD pass and both prescribed re-runs, and a local real-weights CPU probe (Windows, `torch 2.13.0+cpu`,
`transformers 4.57.6`, not the pinned torch; install skipped with `DIMER_NOTEBOOK_CI_PREINSTALLED=1`; the cells
executed verbatim from the regenerated notebook) of Sections 1-6 and the Section 10 activity: snapshot staged from
the Hub and verified, Banking77 digests `25a4a21e…` / `ab2f1c0a…` / `fe46d678…`, token budget longest pair 85
tokens and 0 training messages cut, majority 10.0 / 1.82 and pretrained 82.5 / 81.39 (identical to the recorded
runs), wording activity A 84.0 / 82.61 and B 82.0 / 82.38 with 17 changed (identical), and a learner change
(`atm_support` → "a problem using a cash machine") scoring set C 89.0 / 88.97, that category's F1 33.3 → 84.2,
7 predictions changed (6 incorrect→correct, 1 correct→incorrect). The new install path (managed Python, hash-locked manylinux wheels) has since executed
in the hosted Colab T4 run recorded above (2026-10-03). Before promotion: a hosted Colab T4 `Run all` of the new blob covering the default path, a BYOD
positive and negative run, an optional-experiment re-run and the set C activity.

### Hosted Colab T4 runs of blob `90ff8e07` (2026-10-26)

These runs executed the PR head `45afae5d999ce05a92df7f525177ff0335bc87a8`, notebook `tutorials/bart_zero_shot_classification_colab.ipynb` blob `90ff8e07bcad11c396f8a6c1a9d0a4b0a21e7433`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session (not a browser `Run all`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**Default path (2026-10-26 17:18:18 UTC start).** Default settings, no overrides; session `suite-bart-45afae5-88df`; wall 264.2 s (`wall_s`); `code_cells` 15, `executed_cells` 12, 0 errors. Retained evidence: [`docs/verification/2026-10-26-colab-t4/`](verification/2026-10-26-colab-t4/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 7, 'revision': 'd7645e127eaf1aefc7862fd59a17a5aa8558b8ce'}
{'majority_baseline': {'accuracy': 10.0, 'macro_f1': 1.82, 'n': 200, 'rule': "majority class ('ATM support' for every item)", 'fitted_on': 'training labels', 'tie_rule': '10 labels share the top training count 40; the alphabetically first is used'}}
{'pretrained_test': {'accuracy': 82.5, 'macro_f1': 81.39, 'n': 200, 'n_labels': 10, 'verdict': 'measured', 'model_state': 'pretrained (not adapted)'}, 'seconds': 14.1}
{'accuracy': {'majority': 10.0, 'pretrained': 82.5, 'adapted': 96.0}}
{'macro_f1': {'majority': 1.82, 'pretrained': 81.39, 'adapted': 95.96}}
{'trainable_parameters': 34646019, 'total_parameters': 407344131, 'pairs_per_record': 2, 'best_epoch': 2, 'selection': 'highest validation accuracy', 'seconds': 48.9}
{'paired_counts': {'corrected': 28, 'new_error': 1, 'unchanged_correct': 164, 'unchanged_incorrect': 2, 'changed_incorrect_to_incorrect': 5}, 'changed_predictions': 34}
{'reload_parity': {'identical_labels': 200, 'of': 200, 'max_score_difference': 0.0, 'score_tolerance': 1e-05, 'metrics_identical': True, 'boundary': 'new pipeline object built from the saved files in this kernel process'}, 'reloaded_best_epoch': 2}
```

**DAT20 refusal record (2026-10-26, blob `90ff8e07`).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data/california_housing_test.csv'` (the run copy differs from the blob in exactly those 2 source lines). The suite cut the run copy right after the refusing cell `bart_zero_shot_classification-17`, dropping 15 cells (7 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `578f109ae5ba08a8a93514af194b33d501219d89e292f0eba5e70ac3a8788016` (Git blob `55d7544a`), equal to the summary's `run_copy_sha256`. The cut copy's earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no traceback, and its output holds exactly one `Refused:` line:

```text
Refused: california_housing_test.csv: CSV is missing columns ['id', 'label', 'text']. Fix the file, then select this cell and choose Runtime → Run after.
```

This run says nothing about the 15 cut cells, which did not run in it. Session `suite-bart-45afae5-88df`, wall 144.9 s. Retained evidence: [`docs/verification/2026-10-26-colab-t4-refusal/`](verification/2026-10-26-colab-t4-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/verification/2026-10-26-colab-t4/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `bart_zero_shot_classification_colab_45afae5_colab-cli-t4_default.ipynb` | `2b5bcf0e2261ea193f55b06336681c288085db99664e332aa8cdc61b4d83b53d` | `2b5bcf0e2261ea193f55b06336681c288085db99664e332aa8cdc61b4d83b53d` (unchanged, no local path) |
| `exec.log` | `4ed8d6d8b7f768e636c569945460f43e75d5813607086ee8f4ca3ada5b897938` | `10ba46d9f7cd43615925ed225dfe2679abc57d8b05b7d83f706105dbab1981a2` (2 local-path replacements) |
| `run_summary.json` | `82d13b9083653b1e0c08f04b1447bfb11002259d5f5e91193febd2cd8d5d41e2` | `82d13b9083653b1e0c08f04b1447bfb11002259d5f5e91193febd2cd8d5d41e2` (unchanged, no local path) |

| File (under `docs/verification/2026-10-26-colab-t4-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `bart_zero_shot_classification_colab_45afae5_colab-cli-t4_refusal.ipynb` | `842cffa1d43fca991a91516d24ce7d626a39fe72f9be2b82d006f71c8bc53063` | `842cffa1d43fca991a91516d24ce7d626a39fe72f9be2b82d006f71c8bc53063` (unchanged, no local path) |
| `exec.log` | `9fdbf9e0552cb26e9778b89d9dd623ec5f6156a984923dbf72977e65091fa8be` | `e283aa88127641e052a18075cd63e011342d8f245bcaec10f68048c748fcbffa` (2 local-path replacements) |
| `run_summary.json` | `a7f315ad68ec8b1c10ed90e82c5177d7a74c2083f5ea247be51e4497d76ffe5d` | `a7f315ad68ec8b1c10ed90e82c5177d7a74c2083f5ea247be51e4497d76ffe5d` (unchanged, no local path) |
| `run_copy.ipynb` | `578f109ae5ba08a8a93514af194b33d501219d89e292f0eba5e70ac3a8788016` | `578f109ae5ba08a8a93514af194b33d501219d89e292f0eba5e70ac3a8788016` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12) and a browser `Run all` of the interactive journeys (REL2).

### Hosted Colab T4 runs of blob `1a77f97b` (2026-11-02)

These runs executed `main` at `b6de72d0dcbfe316beec7a2ce42f82284311ea1c`, notebook `tutorials/bart_zero_shot_classification_colab.ipynb` blob `1a77f97b9f93f38a7528dbb76e38b1759e24ef40`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-11-02 12:50:27 UTC start). Default settings, no overrides; session `suite-bart-b6de72d-88df`; wall 294.9 s (`wall_s`); `code_cells` 15, all logged in order by `exec.log` (`executed_cells` 12: the cells that printed output); 0 errors. Retained evidence: [`verification/2026-11-02-colab-t4/`](verification/2026-11-02-colab-t4/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 7, 'revision': 'd7645e127eaf1aefc7862fd59a17a5aa8558b8ce'}
{'majority_baseline': {'accuracy': 10.0, 'macro_f1': 1.82, 'n': 200, 'rule': "majority class ('ATM support' for every item)", 'fitted_on': 'training labels', 'tie_rule': '10 labels share the top training count 40; the alphabetically first is used'}}
{'pretrained_test': {'accuracy': 82.5, 'macro_f1': 81.39, 'n': 200, 'n_labels': 10, 'verdict': 'measured', 'model_state': 'pretrained (not adapted)'}, 'seconds': 13.3}
{'accuracy': {'majority': 10.0, 'pretrained': 82.5, 'adapted': 96.0}}
{'macro_f1': {'majority': 1.82, 'pretrained': 81.39, 'adapted': 95.96}}
{'trainable_parameters': 34646019, 'total_parameters': 407344131, 'pairs_per_record': 2, 'best_epoch': 2, 'selection': 'highest validation accuracy', 'seconds': 44.6}
{'paired_counts': {'corrected': 28, 'new_error': 1, 'unchanged_correct': 164, 'unchanged_incorrect': 2, 'changed_incorrect_to_incorrect': 5}, 'changed_predictions': 34}
{'reload_parity': {'identical_labels': 200, 'of': 200, 'max_score_difference': 0.0, 'score_tolerance': 1e-05, 'metrics_identical': True, 'boundary': 'new pipeline object built from the saved files in this kernel process'}, 'reloaded_best_epoch': 2}
```

**Refused as designed** (DAT20 refusal record, 2026-11-02 13:09:06 UTC start, blob `1a77f97b`). Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data/california_housing_test.csv'`. The suite cut the run copy right after the refusing cell `bart_zero_shot_classification-17`, dropping 15 cells (7 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `71435cf477da9ba284b5c6e12e3caec29b07816ec8607983ac709059e8b51e16` (Git blob `2a68dce1`), equal to the summary's `run_copy_sha256`. Its 8 code cells were logged in order by `exec.log`; the earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no Python stack trace (its traceback is the single refusal line), and its output holds exactly one `Refused:` line:

```text
Refused: california_housing_test.csv: CSV is missing columns ['id', 'label', 'text']. Fix the file, then select this cell and choose Runtime → Run after.
```

This run says nothing about the 15 cut cells, which did not run in it. Session `suite-bart-b6de72d-88df`, wall 110.2 s. Retained evidence: [`verification/2026-11-02-colab-t4-refusal/`](verification/2026-11-02-colab-t4-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`, where present) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/verification/2026-11-02-colab-t4/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `bart_zero_shot_classification_colab_b6de72d_colab-cli-t4_default.ipynb` | `2fe9e293e155a1a9a26b20ff9e9cd66881cda9e68166227cb72ebf384a015542` | `2fe9e293e155a1a9a26b20ff9e9cd66881cda9e68166227cb72ebf384a015542` (unchanged, no local path) |
| `exec.log` | `7dc5e035e268ee375f2fcc61a0d4cf839289e675de23b3fbcb1b21975d3c8d5e` | `f2cba8848b64572cf9aa501216bac211312b8d03ecde96ec64c492a8e79d21f4` (2 local-path replacements) |
| `run_summary.json` | `c9b0f7505823cdbb284e177d2a3a10817b4f8c2f2310e9261cb26cd5699217e3` | `c9b0f7505823cdbb284e177d2a3a10817b4f8c2f2310e9261cb26cd5699217e3` (unchanged, no local path) |

| File (under `docs/verification/2026-11-02-colab-t4-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `bart_zero_shot_classification_colab_b6de72d_colab-cli-t4_refusal.ipynb` | `598310ce35774ade9d3e720cc76181dcccd6d64e3885251f63e66eab6e2e40de` | `598310ce35774ade9d3e720cc76181dcccd6d64e3885251f63e66eab6e2e40de` (unchanged, no local path) |
| `exec.log` | `2b0eb1cc4cf0c487a1f6dd26234ece33550fc4120eba4390dab67b4c1248dd5d` | `a9a6eb77d2768ed9532716357eb9a1c7b052b1995e68699a0bb5c6a295f2aac2` (2 local-path replacements) |
| `run_summary.json` | `3874f03b20f2c14c45840a72f5d69109a4fae3a2d07cdb870cf38f123fa57261` | `3874f03b20f2c14c45840a72f5d69109a4fae3a2d07cdb870cf38f123fa57261` (unchanged, no local path) |
| `run_copy.ipynb` | `71435cf477da9ba284b5c6e12e3caec29b07816ec8607983ac709059e8b51e16` | `71435cf477da9ba284b5c6e12e3caec29b07816ec8607983ac709059e8b51e16` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

### Hosted Colab T4 run of blob `03062b3c` (2026-12-08)

This run executed `0f74604285c8794c0dc6d9a7f57f68ababd0ae06` on branch `deps/transformers-5.20.2` (unpushed; the notebook was regenerated at `3752a84` for the transformers 5.20.2 / huggingface-hub 1.32.0 / tokenizers 0.23.3 lock), notebook `tutorials/bart_zero_shot_classification_colab.ipynb` blob `03062b3c7f8376eaeced1ea5f1ed3bf0b870248e`, with Colab CLI 0.8.0 (`colab exec -f`) on a fresh Colab Tesla T4 session via the workspace `colab-cli-serial-test-suite`: sequential CLI execution, not a browser `Run all`. The branch was unpushed, so the suite was fed the committed bytes from `git cat-file` and its Git-blob check passed. `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of the executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-12-08 00:34:10 UTC start). Default settings, no overrides; session `suite-bart-0f74604-88df`; wall 282.6 s (`wall_s`); `code_cells` 15, all logged in order by `exec.log` (`executed_cells` 12: the cells that printed output); 0 errors. No DAT20 refusal run was made on this blob. Retained evidence: [`execution-evidence/2026-12-08-0f74604/`](execution-evidence/2026-12-08-0f74604/).

Comparison with the 2026-11-02 default run of blob `1a77f97b` (printed lines of both executed notebooks, `difflib` after normalising timings, durations, progress-bar rates and paths; 159 lines then, 163 now): every printed line is equal, including every metric quoted in the 2026-11-02 record above (`verified_files` 7, majority 10.0 / 1.82, pretrained 82.5 / 81.39, adapted 96.0 / 95.96, `best_epoch` 2, paired counts 28 / 1 / 164 / 2 / 5, adapter 56 tensors / 138,590,612 bytes with the same SHA-256 prefix `ef40c5376046251d...`, reload parity 200 of 200), except two lines the lock change names: the carried source revision (`534af85` → `b15724f`) and `locked_packages` 47 → 60. New output lines under 5.20.2 / hub 1.32.0: the Hub's unauthenticated-request warning (1) and a `Loading weights` progress bar at each model load (3).

| File (under `docs/execution-evidence/2026-12-08-0f74604/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `bart_zero_shot_classification_colab_0f74604_colab-cli-t4.ipynb` | `67e4d7a7deaea8d816abc9ced6c5ad50f5783a7286bfb05a668f411c89a7407d` | `67e4d7a7deaea8d816abc9ced6c5ad50f5783a7286bfb05a668f411c89a7407d` (unchanged, no local path) |
| `exec.log` | `71838e0521efa7fb1ad8142b26a26c9595eef8f12208976e99661ab076a22d55` | `b432905bd07c7efbb3903365cf2038b3c01cab837239abf286b3bfce92837ebe` (2 local-path replacements, byte-wise to `<local-run-dir>`) |
| `run_summary.json` | `5c726d908cecfcdb9d3c6accb794ac9d0eec8eba525cfdbf4f7453c2f329cb9c` | `5c726d908cecfcdb9d3c6accb794ac9d0eec8eba525cfdbf4f7453c2f329cb9c` (unchanged, no local path) |

Not exercised by this run: the DAT20 refusal, an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; this run closes none of them.

## Current status

**Candidate (2026-12-08).** The current blob is `03062b3c` (branch `deps/transformers-5.20.2` at `0f74604`, regenerated at `3752a84` for the transformers 5.20.2 / huggingface-hub 1.32.0 / tokenizers 0.23.3 lock; not yet on `main`). Its default path passed on a hosted Colab Tesla T4 on 2026-12-08 (Colab CLI 0.8.0 `colab exec -f`, not a browser `Run all`; 15 code cells, exit 0, 0 errors, 282.6 s), and every printed metric equals the 2026-11-02 run of `1a77f97b`. No DAT20 refusal run was made on this blob. REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser `Run all`) stay open for it, as do the other gates named in the next paragraph.

**Previous blob (2026-11-02; history, REL14).** The blob `1a77f97b` (`main` at `b6de72d`, after the 2026-11 lock upgrades; history since the transformers 5.20.2 lock) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-02; 15 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-02; `USE_BYOD=True;BYOD_PATH=/content/sample_data/california_housing_test.csv`: exactly one `Refused:` line at cell `bart_zero_shot_classification-17`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `90ff8e07`, are history for it (REL14). REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser `Run all`) stay open for this blob. The notebook also stays Candidate pending a BYOD positive and negative run, an optional-experiment re-run and the set C activity, an equivalent Kaggle run, maintainer review of that evidence, review of the paraphrased description set B, and an exercised BYOD path.

**History (REL14).** The notebook was upgraded on 2026-09-27 into a guided curriculum unit (see "Guided upgrade, 2026-09-27" below). The earlier Release-grade evidence — blob `f85282d2` at `5ecf2f2`, clean Kaggle Tesla T4 run on 2026-09-19 — remains above as history and does not qualify the revised notebook. A clean Colab T4 `Run all` of the revised blob (`f652fd671322` at `6141d4f`) passed on 2026-09-27 and is recorded in the first row of the table above. The 2026-10-03 review fixes (section above) produced a new blob (`7c6a436f` at `ee128d2`), so that PASS no longer covered the then-current notebook; a hosted Colab T4 run of the new blob is recorded: default path, 15/15 code cells in one pass with no restart and 0 errors (Colab CLI sequential execution, not a browser `Run all`). That 2026-10-03 run is history for that blob. The local pre-flights of the revised notebook are recorded below it. The DAT20 refusal fix (2026-10-26, code commit `43d91eb`) produced a new blob (`90ff8e07`): the hosted runs of `7c6a436f` are history for it, and on 2026-10-26 its default path (15 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH=/content/sample_data/california_housing_test.csv`: exactly one `Refused:` line at cell `bart_zero_shot_classification-17`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`). The remaining gates then were REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys); earlier blobs' runs are history (REL14).
