# AI and ML Engineering Review

**Target roles:** Graduate/junior AI Engineer and ML Engineer  
**Review basis:** Repository documentation and code; no employer-specific job description was supplied.  
**Review date:** 2026-12-06

## 1. Executive Summary

PneumoDetect is an end-to-end chest X-ray pneumonia classification prototype. It combines a PyTorch ResNet-50 training pipeline, DICOM/image preprocessing, Grad-CAM visualization, a Flask upload and inference UI, Docker, GitHub Actions, and tests. That breadth is useful evidence for both junior AI and ML engineering roles.

The repository does not yet support its clinical-style performance presentation. Training uses RSNA `Target` labels directly (`1` for pneumonia), while the Flask app reads output index `0` as pneumonia. Missing or incompatible checkpoints silently leave the app serving random-weight predictions. The result page displays fixed AUC and sensitivity values, and the performance-review notebook explicitly calculates ROC/PR curves from random labels and scores. These are correctness and credibility issues to resolve before presenting the project as an evaluated model.

The project’s strongest next step is a small, reproducible ML path: explicitly define class order, fail closed when a checkpoint is unavailable, create patient-level split manifests, and generate metrics from a held-out split and identified checkpoint. Keep Flask and ResNet-50 for now; additional platform layers would not address the main gaps.

## 2. Project Context and Review Scope

The README describes a research and decision-support prototype that accepts PNG/JPG/DICOM chest images, applies a two-class ResNet-50, returns probabilities and a threshold label, and can generate Grad-CAM overlays. It explicitly says the tool is not a diagnostic device. The repository contains the corresponding code in `app/` and `src/`, plus notebooks, reports, tests, Docker configuration, and a CI workflow.

The local RSNA files were inspected only for counts and ID matching, not for image contents. The local subset has 2,000 DICOM images; `data/rsna_subset/stage_2_train_labels.csv` has 30,227 rows, of which 2,272 match those image IDs (2,000 unique IDs). Repeated rows are consistent with multiple bounding-box records per patient in the source labels. Data, image contents, and checkpoint behavior were not independently validated. The dataset files are local and are not tracked in Git.

No dependencies were installed and no network calls were made. The existing full test suite was not run because `tests/test_integration_pipeline.py` deletes every `saved_models/*.pt` file before training, which would remove the repository’s tracked checkpoints. The isolated test command and lint command outcomes are recorded in Section 7. No application code, tests, configuration, or data were changed.

## 3. Current Strengths

- **A coherent applied ML use case:** README describes the product, supported image formats, inference flow, and safe-use limitation (`README.md`, especially the “What This Project Does” and “Known Constraints” sections).
- **A reusable model and data layer:** `src/model.py` separates baseline and fine-tuned ResNet-50 construction; `src/data_loader.py` provides a dataset and balanced/unbalanced loaders.
- **A working application shape:** `app/app.py` has upload, prediction, and health routes; the result template shows probabilities, threshold, latency, and an optional Grad-CAM overlay.
- **Some meaningful testing and automation:** tests cover model setup, preprocessing, threshold behavior, data loaders, Grad-CAM, and Flask routes. `.github/workflows/ci.yml` defines lint, tests, coverage upload, and a Docker build/test job.
- **Explainability code is present and tested at the output level:** `src/gradcam.py` implements hooks, heatmap generation, and overlay creation. Preserve this as a visualization feature, while describing Grad-CAM as an exploratory saliency method rather than evidence of clinical reasoning or localization accuracy.
- **Deployment and setup are documented:** `README.md` gives a Python 3.11 setup, app run command, training commands, and Docker smoke flow. Preserve this reviewer path and make its claims match the actual evaluation evidence.

## 4. Readiness Assessment

| Area | Status | Evidence |
|---|---|---|
| Project purpose and scope | Demonstrated | README identifies the chest X-ray use case and states that the system is not diagnostic. |
| Application architecture | Partially demonstrated | Flask routes, model, data, and Grad-CAM modules exist, but `app/app.py` owns loading, preprocessing, inference, file persistence, and response rendering. |
| Code quality and maintainability | Partially demonstrated | Functions and modules exist, but class semantics and image preprocessing are duplicated/inconsistent across app, loader, and Grad-CAM paths. |
| Testing | Partially demonstrated | Broad test topics and CI exist, but upload test accepts either redirect or success for invalid image bytes; the integration training test deletes checkpoint files in the project tree. |
| Configuration and reproducibility | Partially demonstrated | `MODEL_PATH`, `PORT`, and `FLASK_DEBUG` are configurable; training has no seed, split manifest, validation loop, or saved run configuration. |
| Security and privacy | Missing for uploaded-image handling | Uploads are saved in Flask’s public static tree at `app/static/uploads/` and have no configured maximum request size or retention cleanup. The app has no authentication or private case store, consistent with a prototype but unsuitable for real patient data. |
| Reliability and operations | Partially demonstrated | Docker, CI, and `/health` exist; `/health` returns OK regardless of model availability, and inference can run with random weights after load failure. |
| AI service integration and inference contract | Partially demonstrated | The app loads a model and produces probabilities, but the output-class mapping conflicts with training labels and preprocessing paths differ. |
| AI output evaluation and safe-use evidence | Missing | Fixed UI metrics and synthetic notebook metrics are not tied to a held-out set/checkpoint. A disclaimer exists, but there is no validated operating point or failure analysis on held-out labels. |
| ML data validation and preprocessing | Partially demonstrated | Dataset matching and transforms exist, but missing files can become zero tensors, repeated patient rows remain repeated samples, and DICOM conversion differs by code path. |
| ML training and model selection | Partially demonstrated | Training, loss, optimizer, scheduler, checkpointing, and logs exist. The loop reports training accuracy and selects the best checkpoint using that same training accuracy. |
| ML evaluation and error analysis | Missing | No reproducible evaluation script or patient-level split is present. `notebooks/05_performance_review.ipynb` creates synthetic labels/scores; `notebooks/04_bias_analysis.ipynb` also uses synthetic labels. |
| Model packaging and deployment | Partially demonstrated | Checkpoints, Docker, and Flask deployment exist, but checkpoint metadata does not record class names, dataset/split identity, threshold selection, or evaluation provenance. |
| Monitoring, calibration, fairness, and uncertainty | Not applicable to a validated deployment; currently insufficient evidence | There is no validated model evaluation or production monitoring. Bias notebooks are explicit scaffolding with synthetic labels, so fairness conclusions cannot be drawn. |

## 5. Highest-Impact Improvements

### P0 — Make class order explicit and consistent

- **Evidence:** `src/data_loader.py:57` returns the `Target` value unchanged. `src/train.py:150-157` trains those integer labels directly with cross-entropy. RSNA labels in the local CSV use `1` for pneumonia. `app/app.py:200-206` instead treats output index `0` as pneumonia and index `1` as normal. `src/model.py` does not define or persist class names.
- **Impact:** The UI can display the opposite class probability and risk label from the one represented by the trained output. This is the primary correctness blocker.
- **Recommendation:** Establish one named mapping (for example, `0 = non-pneumonia`, `1 = pneumonia`) in a shared inference contract; use it for training, app output, Grad-CAM target selection, and documentation. Record the mapping with checkpoints and reject checkpoints without compatible metadata or an explicitly supplied mapping.
- **Verification:** Add a regression test with known logits and labels that checks both displayed probabilities and the risk decision. Add a checkpoint contract test and verify it against a small labeled fixture.
- **Effort:** Small to Medium.

### P0 — Fail closed when the model is unavailable and remove unsupported metrics

- **Evidence:** `app/app.py:65-84` logs a warning but returns a randomly initialized model when the checkpoint is absent or fails to load. `app/templates/result.html:80-83` always displays AUC 0.93 and sensitivity 0.89. `notebooks/05_performance_review.ipynb` creates random `y_true` and `y_score` values; `notebooks/04_bias_analysis.ipynb` assigns random labels for slice analysis. `notebooks/docs/performance_report_v1.md:30-36` presents metrics, including 99.8% accuracy, without a reproducible evaluation entry point or split/checkpoint identity.
- **Impact:** Users can receive predictions from random weights, while demo or synthetic outputs are presented as model performance. That undermines safe use and technical credibility.
- **Recommendation:** Make model-load failure prevent predictions and make readiness report model state. Remove fixed metric claims from the result page until each displayed metric is loaded from a versioned evaluation report. Clearly label notebook synthetic examples as demonstrations and remove them from model-performance claims.
- **Verification:** Test missing, corrupt, and valid checkpoints; assert that missing/corrupt checkpoints cannot produce a prediction. Render the result page with no evaluation report and confirm it does not show performance numbers. Regenerate any reported metric from real labels, a named split, and the exact checkpoint.
- **Effort:** Small to Medium.

### P0 — Keep uploaded medical images out of public static storage

- **Evidence:** `app/app.py:137-148` saves uploads under `app/static/uploads/`; Flask serves its static directory publicly. Uploaded images are then rendered from that same public location. There is no request size limit or cleanup policy in the app setup. DICOM files may carry identifying metadata.
- **Impact:** A public demo can expose uploaded images and leave them on disk. `secure_filename` reduces path traversal risk but does not make files private or prevent collisions.
- **Recommendation:** Treat uploads as potentially identifying. Enforce a small configured size limit, validate decoded content, store temporary files outside the static tree under generated non-guessable names, avoid retaining DICOM metadata unnecessarily, and clean up files after use. Keep the demo clearly unsuitable for real patient data unless access control and retention are designed.
- **Verification:** Add tests that reject oversized/invalid files, confirm uploaded content is not retrievable from a static URL, and confirm temporary files are removed on both success and error paths.
- **Effort:** Medium.

### P1 — Add a deterministic, patient-level evaluation path

- **Evidence:** `src/train.py:108-118` creates one loader; `src/train.py:138-199` reports training accuracy and selects `resnet50_best.pt` by training accuracy. There is no validation or test loop, split generator, or evaluation script in `src/`. `utility/subset_rsna.py:46-54` uses unseeded `random.sample` and retains all matching CSV rows. The local subset CSV contains 30,227 rows for 2,000 images, with 2,272 matching rows, so some patient IDs contribute multiple rows.
- **Impact:** Current training logs and notebook figures do not establish generalization. Row-level splitting could also put multiple records for one patient across splits.
- **Recommendation:** Add a deterministic patient-ID split manifest, validate that patient IDs do not cross splits, and add an evaluation entry point that loads one checkpoint and reports ROC-AUC, PR-AUC, sensitivity, specificity, confusion matrix, and threshold-specific metrics. Select checkpoints and thresholds using validation data; reserve test data for final reporting. Keep synthetic smoke data explicitly separate from research runs.
- **Verification:** Re-run split generation twice and compare manifests; assert patient disjointness and class counts; run evaluation on a small labeled fixture with hand-checkable expected metrics; record checkpoint and split IDs in the output.
- **Effort:** Medium to Large.

### P1 — Make data loading strict and preprocessing shared

- **Evidence:** `src/train.py:44-64` silently creates a fake CSV when the configured labels file is missing. `src/data_loader.py:35-45,67-79` keeps rows in fallback mode and returns zero tensors for missing files. DICOM normalization differs: `app/app.py:93-115` has a loader that applies slope/intercept, while `_perform_prediction` at `:165-178` bypasses it and min-max normalizes; `src/data_loader.py:71-79` reads raw pixel arrays; `src/gradcam.py:210-218` has another conversion path.
- **Impact:** A typo or incomplete dataset path can produce synthetic training behavior without a hard stop, and the same image can have different model inputs in training, inference, and explanation.
- **Recommendation:** Require explicit synthetic mode for tests, fail on missing/corrupt research inputs, and centralize image decoding, DICOM rescale/photometric handling, resizing, and normalization into a shared transform used by training, inference, and Grad-CAM. Document label-row aggregation for multiple bounding boxes per patient.
- **Verification:** Test missing files, corrupt images, DICOM rescale slope/intercept, MONOCHROME1 handling where supported, and parity of the shared transform across train and inference.
- **Effort:** Medium.

### P1 — Make training tests use isolated output paths

- **Evidence:** `tests/test_integration_pipeline.py:24-32` deletes all `saved_models/*.pt` files and CSVs under project-level report paths. `src/train.py:194-217` writes fixed checkpoint names and a root-level `training_summary.csv`.
- **Impact:** Running tests can delete tracked checkpoints and overwrite repository artefacts, making local review unsafe and CI behavior dependent on workspace contents.
- **Recommendation:** Add output-directory parameters to training and direct all test artifacts to `tmp_path`; remove project-root cleanup from tests. Keep production defaults documented, but make test outputs isolated by construction.
- **Verification:** Run the training smoke test from a checkout containing sentinel files under `saved_models/` and `reports/`; assert those files remain unchanged and all generated files are inside the test temporary directory.
- **Effort:** Small to Medium.

## 6. AI/ML Lifecycle Review

- **Data and labels:** The project uses RSNA `Target` labels and a local 2,000-image subset. The CSV has 30,227 rows and matching subset IDs produce 2,272 rows for 2,000 images; repeated IDs should be deliberately aggregated or sampled so one patient is not unintentionally overweighted. The current subset script samples without recording a seed or manifest.
- **Preprocessing:** Resize and ImageNet normalization are implemented, but DICOM processing is not one shared contract. Validate DICOM rescale and photometric interpretation consistently before comparing training and inference behavior.
- **Training:** ResNet-50 baseline and partial fine-tuning are reasonable starting points. Current model selection uses training accuracy only; there is no validation loop, seed control, or saved run configuration. Training should fail if real data is missing unless synthetic mode is explicitly selected.
- **Evaluation:** Notebook-generated random labels/scores and the static performance report cannot support performance claims. Real held-out metrics, threshold choice, class prevalence, and checkpoint identity are absent. Do not report fairness, calibration, or clinical effectiveness based on these artifacts.
- **Inference and artifacts:** The app loads a state dict without accompanying class mapping or evaluation metadata. It should return a stable contract including model version, ordered class names, probabilities, threshold, decision, and preprocessing version.
- **Explainability and error analysis:** Grad-CAM generation is implemented, but heatmap shape/range tests do not show that explanations are faithful or clinically meaningful. Once held-out predictions exist, review examples from true positives, true negatives, false positives, false negatives, and confident errors; describe Grad-CAM limitations.
- **Privacy and safe use:** The disclaimer is appropriate for a prototype. Publicly served upload files are not appropriate for sensitive clinical images; remove that exposure before inviting real user uploads. A validated clinical tool would also need governance and external validation beyond this repository’s current scope.

## 7. Testing and Verification

**Checks run:**

- `pytest tests/test_model_init.py tests/test_gradcam_module.py --no-cov` — could not collect tests because `conftest.py` imports `PIL`, which is not installed (`ModuleNotFoundError: No module named 'PIL'`).
- `flake8 src app tests --max-line-length=100` — could not run because `flake8` is not installed (`command not found`, exit 127).
- Full suite not run: `tests/test_integration_pipeline.py` deletes every checkpoint in `saved_models/` before execution. Docker build/test was not run.

**Recommended checks:**

- Add inference contract tests for class-index order, probabilities summing to one, threshold bounds, and exact threshold equality behavior. Extend `tests/test_threshold_logic.py` and `tests/test_flask_routes.py` with deterministic model fixtures.
- Replace the permissive invalid-image behavior in `tests/test_flask_routes.py:35-51` with explicit expected status and error message assertions.
- Refactor `tests/test_integration_pipeline.py` and `tests/test_train_module.py` to use only `tmp_path` outputs and test checkpoints without deleting project files.
- Proposed `tests/test_splits.py`: patient disjointness, deterministic output, duplicate label rows, and class balance checks.
- Proposed `tests/test_evaluation.py`: known predictions with expected confusion matrix, ROC-AUC/PR-AUC, sensitivity, and specificity.
- Proposed `tests/test_inference_preprocessing.py`: shared image transform behavior for PNG/JPG and representative DICOM metadata.
- Keep synthetic smoke tests for plumbing, but ensure they cannot generate or be mistaken for reportable performance.

## 8. Portfolio and Recruiter Presentation

- Add a short “reviewer path” near the top of README: setup, one command to run a small synthetic smoke test, where to find the model/evaluation contract, and what cannot be concluded from the prototype.
- Replace or clearly label the fixed dashboard metrics and the performance report claims. State the evaluation split, checkpoint, sample counts, and metric-generation command whenever real performance is published.
- Add a concise data card and model card as proposed files (`docs/data-card-rsna.md`, `docs/model-card.md`) describing RSNA provenance/access, label meaning, duplicate rows, cohort construction, intended use, known limitations, and non-clinical status.
- Add a simple architecture diagram showing upload validation → shared preprocessing → model/checkpoint contract → prediction response → optional Grad-CAM. Keep it aligned with implemented modules.
- Keep Docker and CI evidence, but clarify the coverage scope: the workflow command explicitly passes `--cov=src`, while `pytest.ini` also adds `--cov=app` and sets its own threshold through pytest’s default arguments. Document the effective measured scope and threshold unambiguously.
- Preserve the current small Flask interface and ResNet baseline while fixing correctness and reproducibility; a new backend or database is not needed to demonstrate the target-role skills currently missing.

## 9. Recommended Roadmap

1. **Correct and constrain inference (P0):** define class mapping; stop random-weight inference; remove hard-coded performance numbers; move uploads out of public static storage and add cleanup/size limits.
2. **Make the data path trustworthy (P1):** fail closed on missing/corrupt data, create one preprocessing implementation, and document/handle repeated patient rows.
3. **Add reproducible evaluation (P1):** create deterministic patient-level splits and a manifest, validation-based checkpoint selection, and an evaluation command that writes metrics with split/checkpoint metadata.
4. **Protect repository artifacts (P1):** route training outputs to configurable directories and refactor destructive tests to use `tmp_path`; then run the full test/lint/CI path in an environment with declared dependencies.
5. **Refresh research and portfolio documentation (P1/P2):** replace unsupported result claims, add data/model cards, and update README with a reviewer path and accurate limitations.

## 10. Draft GitHub Issues

```csv
Title,Body,Labels,Milestone
"P0: Define and test pneumonia class mapping","Use one explicit class order across training labels, checkpoint metadata, inference probabilities, threshold decisions, and Grad-CAM targets. Add regression tests that prove a known pneumonia logit maps to the displayed pneumonia probability and label.","priority:P0;bug;inference","Inference correctness"
"P0: Fail closed without a valid checkpoint and remove fixed metrics","Prevent prediction when MODEL_PATH is missing or cannot load. Remove fixed AUC/sensitivity values from the result page and synthetic notebook/report outputs from performance claims; only show metrics from a checkpoint-linked evaluation report.","priority:P0;reliability;documentation","Inference correctness"
"P0: Keep uploaded images private and temporary","Enforce upload size/content checks, store files outside Flask static serving under generated names, and clean them on success and error paths. Add tests proving uploads are not publicly retrievable and are removed after processing.","priority:P0;security;privacy","Safe upload handling"
"P1: Add deterministic patient-level splits and evaluation","Create a seeded split manifest by patient ID, assert patient disjointness, and add an evaluation command that reports held-out metrics with checkpoint and split identifiers. Use validation data for model selection and threshold analysis.","priority:P1;ml;reproducibility","Reproducible ML evaluation"
"P1: Unify preprocessing and make research data loading strict","Share image/DICOM decoding and normalization across training, inference, and Grad-CAM. Make missing/corrupt inputs fail in research mode, require explicit synthetic mode, and document how duplicate patient label rows are handled.","priority:P1;ml;data-quality","Reproducible ML evaluation"
"P1: Isolate training test artifacts","Add configurable training output paths and change training tests to use tmp_path. Remove project-level deletion of saved_models and report files; verify existing artifacts survive the test run.","priority:P1;testing;reliability","Engineering reliability"
```
