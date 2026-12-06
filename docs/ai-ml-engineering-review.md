# AI and ML Engineering Review

**Target roles:** Graduate/junior AI Engineer and ML Engineer  
**Review basis:** Repository documentation and code; no employer-specific job description was supplied.  
**Review date:** 2026-12-06

## 1. Executive Summary

PneumoDetect is an end-to-end chest X-ray classification prototype presented as pneumonia detection. It combines a PyTorch ResNet-50 training pipeline, DICOM/image preprocessing, Grad-CAM visualization, a Flask upload and inference UI, Docker, GitHub Actions, and tests. That breadth is useful evidence for both junior AI and ML engineering roles.

The repository does not yet support its clinical-style performance presentation. Training uses RSNA `Target` labels directly (`1` for lung opacity), while the Flask app reads output index `0` as pneumonia. The local detailed class file also shows that `Target=0` pools “Normal” and “No Lung Opacity / Not Normal”; the task should not be described as pneumonia diagnosis versus normal without a justified label definition. Missing or incompatible checkpoints silently leave the app serving random-weight predictions. The result page displays fixed AUC and sensitivity values, and the performance-review notebook explicitly calculates ROC/PR curves from random labels and scores. These are correctness and credibility issues to resolve before presenting the project as an evaluated model.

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
| Configuration and reproducibility | Partially demonstrated | `MODEL_PATH`, `PORT`, and `FLASK_DEBUG` are configurable; training has no seed, split manifest, validation loop, or saved run configuration. README's PyTorch troubleshooting note refers to `torch==2.2.2`, while `requirements.txt` declares a different platform-specific pin. |
| Security and privacy | Missing for uploaded-image handling | Uploads are saved in Flask’s public static tree at `app/static/uploads/` and have no configured maximum request size or retention cleanup. The app has no authentication or private case store, consistent with a prototype but unsuitable for real patient data. |
| Reliability and operations | Partially demonstrated | Docker, CI, and `/health` exist; `/health` returns OK regardless of model availability, and inference can run with random weights after load failure. |
| AI service integration and inference contract | Partially demonstrated | The app loads a model and produces probabilities, but the output-class mapping conflicts with training labels and preprocessing paths differ. |
| AI output evaluation and safe-use evidence | Missing | Fixed UI metrics and synthetic notebook metrics are not tied to a held-out set/checkpoint. A disclaimer exists, but there is no validated operating point or failure analysis on held-out labels. |
| ML data validation and preprocessing | Partially demonstrated | Dataset matching and transforms exist, but missing files can become zero tensors, repeated patient rows remain repeated samples, and DICOM conversion differs by code path. |
| ML training and model selection | Partially demonstrated | Training, loss, optimizer, scheduler, checkpointing, and logs exist. The loop reports training accuracy and selects the best checkpoint using that same training accuracy. |
| ML evaluation and error analysis | Missing | No reproducible evaluation script or patient-level split is present. `notebooks/05_performance_review.ipynb` creates synthetic labels/scores; `notebooks/04_bias_analysis.ipynb` also uses synthetic labels. |
| Model packaging and deployment | Partially demonstrated | Checkpoints, Docker, and Flask deployment exist, but checkpoint metadata does not record class names, dataset/split identity, threshold selection, or evaluation provenance. |
| Calibration and probability quality | Missing | The UI exposes probabilities and a threshold, but no held-out calibration analysis is present. |
| Fairness and production monitoring | Not applicable to the current prototype | Bias notebooks use synthetic labels, so fairness conclusions cannot be drawn; live monitoring would only apply after a validated deployment. |

## 5. Highest-Impact Improvements

### P0 — Define the task labels and make class order explicit

- **Evidence:** `src/data_loader.py:57` returns `Target` unchanged and `src/train.py:150-157` trains those values directly. The local RSNA detailed class file has 9,555 `Lung Opacity` rows, while `Target=0` covers both 8,851 `Normal` and 11,821 `No Lung Opacity / Not Normal` rows. `app/app.py:200-206` instead treats output index `0` as pneumonia and index `1` as normal. `src/model.py` does not define or persist class names.
- **Impact:** The UI can show the opposite class probability and risk label, and its “pneumonia” / “normal” names overstate what the RSNA target labels establish. This is the primary correctness blocker.
- **Recommendation:** Define the actual task and one named output mapping (for example, `0 = no lung opacity` for the combined target-zero group, `1 = lung opacity`). Use it in a shared inference contract, app output, Grad-CAM target selection, and documentation. Do not call these disease diagnoses unless the target definition and validation support that interpretation. Record the mapping with checkpoints and reject checkpoints without compatible metadata or an explicitly supplied mapping.
- **Verification:** Add a regression test with known logits and labels that checks displayed class names, probabilities, and the decision. Add a checkpoint contract test and verify it against a small labeled fixture.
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
- **Recommendation:** Add a deterministic patient-ID split manifest, validate that patient IDs do not cross splits, and add an evaluation entry point that loads one checkpoint and reports ROC-AUC, PR-AUC, sensitivity, specificity, confusion matrix, threshold-specific metrics, and calibration (at minimum a Brier score and reliability plot). Select checkpoints and operating thresholds using validation data; explain the false-negative/false-positive trade-off and reserve test data for final reporting. Keep synthetic smoke data explicitly separate from research runs.
- **Verification:** Re-run split generation twice and compare manifests; assert patient disjointness and class counts; run evaluation on a small labeled fixture with hand-checkable expected metrics and calibration output; record checkpoint and split IDs in the output.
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

- **Data and labels:** The project uses RSNA `Target` labels and a local 2,000-image subset. The detailed class file maps `Target=1` to `Lung Opacity`, but `Target=0` contains both `Normal` and `No Lung Opacity / Not Normal`; “pneumonia vs normal” therefore needs a more careful target definition. The subset CSV has 30,227 rows and matching image IDs produce 2,272 rows for 2,000 images; repeated IDs should be deliberately aggregated or sampled so one patient is not unintentionally overweighted. The current subset script samples without recording a seed or manifest.
- **Preprocessing:** Resize and ImageNet normalization are implemented, but DICOM processing is not one shared contract. Validate DICOM rescale and photometric interpretation consistently before comparing training and inference behavior.
- **Training:** ResNet-50 baseline and partial fine-tuning are reasonable starting points. Current model selection uses training accuracy only; there is no validation loop, seed control, or saved run configuration. Training should fail if real data is missing unless synthetic mode is explicitly selected.
- **Evaluation:** Notebook-generated random labels/scores and the static performance report cannot support performance claims. Real held-out metrics, threshold choice, class prevalence, calibration, and checkpoint identity are absent. Since the UI exposes probabilities and a configurable threshold, evaluate probability calibration and justify the operating point on validation data. Do not report fairness or clinical effectiveness based on current artifacts.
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
- `app/app.py:87` initializes the model at module import, and route tests import `app.app` directly. Use an app factory or injected/lazy model loader so tests can supply a deterministic fixture without loading a deployment checkpoint as an import side effect.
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
- Align the README's PyTorch troubleshooting/version note with the actual platform-specific pins in `requirements.txt`; verify the documented install command in the CI-supported environment.
- Add a simple architecture diagram showing upload validation → shared preprocessing → model/checkpoint contract → prediction response → optional Grad-CAM. Keep it aligned with implemented modules.
- Keep Docker and CI evidence, but clarify the coverage scope: the workflow command explicitly passes `--cov=src`, while `pytest.ini` also adds `--cov=app` and sets its own threshold through pytest’s default arguments. Document the effective measured scope and threshold unambiguously.
- Preserve the current small Flask interface and ResNet baseline while fixing correctness and reproducibility; a new backend or database is not needed to demonstrate the target-role skills currently missing.

## 9. Recommended Roadmap

1. **Correct and constrain inference (P0):** define class mapping; stop random-weight inference; remove hard-coded performance numbers; move uploads out of public static storage and add cleanup/size limits.
2. **Make the data path trustworthy (P1):** fail closed on missing/corrupt data, create one preprocessing implementation, and document/handle repeated patient rows.
3. **Add reproducible evaluation (P1):** create deterministic patient-level splits and a manifest, validation-based checkpoint selection and operating threshold, and an evaluation command that writes discrimination, calibration, and threshold metrics with split/checkpoint metadata.
4. **Protect repository artifacts (P1):** route training outputs to configurable directories and refactor destructive tests to use `tmp_path`; then run the full test/lint/CI path in an environment with declared dependencies.
5. **Refresh research and portfolio documentation (P1/P2):** replace unsupported result claims, add data/model cards, and update README with a reviewer path and accurate limitations.

## 10. Draft GitHub Issues

```csv
Title,Body,Labels,Milestone
"P1: Add Compose configuration for the PneumoDetect app","Add a root compose.yaml defining the app service, build context, port mapping, and required runtime settings so `docker compose up --build` works from the repository root. Document the command and verify the container starts and serves the app. Keep the service aligned with the existing Dockerfile.","priority:P1;docker;devex","Engineering reliability"
"P1: Unify deployment guidance for Render and Docker","Make Render and Docker the documented deployment targets. Align the README, Dockerfile, and Compose configuration on the startup command, port binding, model path, and health check; remove the standalone local deployment path while retaining only development setup needed to build/test. Verify the same container configuration works with Docker and Render's assigned port.","priority:P1;deployment;documentation;docker","Deployment readiness"
"P0: Define the RSNA target semantics and output class mapping","Use one explicit class order across training labels, checkpoint metadata, inference probabilities, threshold decisions, Grad-CAM targets, and UI labels. RSNA Target=1 is Lung Opacity and Target=0 combines Normal with No Lung Opacity / Not Normal; do not label outputs pneumonia/normal without a justified target definition. Add a regression test using known logits.","priority:P0;bug;inference","Inference correctness"
"P0: Fail safely when the model checkpoint is missing or incompatible","Replace the random-weight fallback with a clear unavailable-model response and prevent predictions when the configured checkpoint cannot load. Add tests for missing, corrupt, and valid checkpoints.","priority:P0;bug;reliability","Inference correctness"
"P0: Remove unsupported performance metrics from the dashboard","Remove fixed AUC and sensitivity values from the result template. Show checkpoint-linked metrics only when a real evaluation report exists; label synthetic notebook outputs as demos and exclude them from performance claims.","priority:P0;evaluation;documentation","Inference correctness"
"P0: Keep uploaded medical images private and temporary","Enforce upload size and content checks, store files outside Flask static serving under generated names, and clean them on success and error paths. Test that uploads are not publicly retrievable and are removed after processing.","priority:P0;security;privacy","Safe upload handling"
"P1: Create deterministic patient-level train, validation, and test splits","Add a seeded split generator and manifest keyed by patient ID, record class counts, and assert no patient crosses splits. Handle duplicate RSNA rows deliberately and keep each patient in one split.","priority:P1;data;reproducibility","Reproducible ML evaluation"
"P1: Add a reproducible evaluation command and report","Create src/evaluate.py to load a checkpoint and split manifest and write ROC-AUC, PR-AUC, sensitivity, specificity, PPV, NPV, confusion matrix, predictions, and checkpoint/split metadata. Generate reports only from real held-out labels.","priority:P1;evaluation;ml","Reproducible ML evaluation"
"P1: Add validation-based training and checkpoint selection","Add train and validation loaders, seed/config capture, and validation metrics. Select the best checkpoint by a documented validation metric rather than training accuracy, and write outputs under configurable run directories.","priority:P1;training;reproducibility","Reproducible ML evaluation"
"P1: Centralize preprocessing and make research data loading strict","Share image/DICOM decoding, rescale and photometric handling, resizing, and normalization across training, inference, and Grad-CAM. Fail on missing/corrupt research inputs, require explicit synthetic mode, and document duplicate label-row handling.","priority:P1;ml;data-quality","Reproducible ML evaluation"
"P1: Document RSNA provenance and label construction","Create docs/data-card-rsna.md with dataset source/access, intended use, exact local subset construction, class counts, Target semantics, duplicate patient rows, missing demographic metadata, limitations, and claims the labels do not support.","priority:P1;documentation;data","Research documentation"
"P1: Select and document an operating threshold on validation data","Generate threshold tables for sensitivity, specificity, PPV, and NPV; explain the false-negative/false-positive trade-off and select a dashboard default from validation data. Do not use the test set to tune the threshold.","priority:P1;evaluation;clinical-ai","Reproducible ML evaluation"
"P1: Evaluate probability calibration","Add Brier score and reliability-curve reporting for held-out predictions, with optional expected calibration error or temperature scaling only if useful. Document whether displayed probabilities are calibrated.","priority:P1;calibration;evaluation","Reproducible ML evaluation"
"P1: Add model card and research protocol","Create docs/model-card.md and docs/research-protocol.md covering intended and out-of-scope use, data and label definitions, model/training setup, evaluation design, limitations, safe use, and external validation needs.","priority:P1;documentation;responsible-ai","Research documentation"
"P1: Base bias and robustness analysis on held-out predictions","Replace synthetic labels in bias analysis with predictions and true labels from the held-out evaluation pipeline. Report sample counts and mark slices with insufficient class counts as not evaluable; do not claim demographic fairness without demographic metadata.","priority:P1;bias;evaluation","Reproducible ML evaluation"
"P1: Review Grad-CAM on held-out errors","Generate and review overlays for true positives, true negatives, false positives, false negatives, and confident errors. Record qualitative criteria and explain that Grad-CAM is not a clinical explanation or localization proof.","priority:P1;explainability;evaluation","Reproducible ML evaluation"
"P1: Isolate training test artifacts and avoid import-time model loading","Move training outputs to configurable temporary directories and remove tests that delete project-level checkpoints/reports. Refactor Flask initialization so route tests can inject a deterministic model without loading a deployment checkpoint at import time.","priority:P1;testing;reliability","Engineering reliability"
"P1: Define a shared inference contract for the Flask app","Add a reusable inference service that loads a versioned checkpoint and returns ordered class names, probabilities, threshold, decision, preprocessing version, latency, and optional Grad-CAM output. Make Flask routes call this service rather than duplicating model logic.","priority:P1;inference;architecture","Inference contract"
"P2: Add a lightweight experiment index","Record run ID, seed, data/split version, model configuration, checkpoint path, and evaluation report in a simple CSV or YAML index. Keep generated run artifacts under run-specific directories.","priority:P2;mlops;reproducibility","Research documentation"
"P2: Add a README reviewer quickstart","Add a concise research summary and reviewer path with setup, smoke test, training/evaluation commands, data/model card links, limitations, and a real metrics table only after reproducible results exist. Label screenshots as UI demos.","priority:P2;documentation;portfolio","Research documentation"
"P2: Refactor the Flask demo for modularity and testability","Introduce a Flask application factory with configuration injection and organize routes into blueprints as the app grows. Load or inject the model through an inference service instead of at module import, and add route tests using isolated configuration and deterministic model fixtures. Keep Flask; this issue does not require a Django migration.","priority:P2;flask;maintainability;testing","Engineering polish"
"P2: Load state-dict checkpoints with safer PyTorch settings","Pass weights_only=True to torch.load for model state-dict checkpoints, with a narrowly scoped compatibility path if a supported PyTorch version lacks the argument. Document that checkpoints must come from a trusted source and test loading the project checkpoint format.","priority:P2;security;ml","Engineering polish"
"P2: Run the deployed Flask app through Gunicorn","Use the existing Gunicorn dependency as the container start command for deployment, while retaining Flask's development server for local development. Verify the service binds to the configured port and the health route responds.","priority:P2;deployment;reliability","Deployment readiness"
"P2: Align PyTorch setup instructions with dependency pins","Reconcile the README troubleshooting note about torch==2.2.2 with the platform-specific versions in requirements.txt, then verify the documented install flow in the CI-supported environment.","priority:P2;documentation;dependencies","Engineering polish"
"P2: Store model checkpoints as release or LFS artifacts","Move large checkpoint distribution to Git LFS or versioned release assets, document how to obtain a checkpoint, and retain checksum/version metadata so repository clones do not depend on opaque local artifacts.","priority:P2;artifacts;maintainability","Engineering polish"
"P2: Scaffold a Django REST backend after ML hardening","Add a backend/ Django project with Django REST Framework, environment-based settings, health endpoint, and tests. Keep training/evaluation in src/ and call the shared inference service from backend services rather than duplicating model logic in views.","priority:P2;backend;django","Clinical platform extension"
"P2: Add metadata-only case and prediction records","Add PostgreSQL-backed case and prediction models for de-identified metadata, model version, probabilities, threshold, decision, latency, and optional Grad-CAM reference. Avoid storing patient identifiers or full medical images by default; add migrations and API tests.","priority:P2;database;privacy","Clinical platform extension"
"P2: Add a model registry with activation checks","Track checkpoint location, class mapping, dataset/split IDs, evaluation report, calibration status, threshold, and active state. Require a compatible active model before the prediction API can run.","priority:P2;model-registry;governance","Clinical platform extension"
"P2: Add audit events for platform actions","Record prediction creation, review decisions, threshold changes, model activation, and failed inference with actor, timestamp, action, object reference, and minimal metadata. Avoid logging image contents or patient identifiers.","priority:P2;audit;governance","Clinical platform extension"
"P2: Add a DRF prediction API backed by the shared inference service","Implement POST /api/predictions/ with image and optional threshold validation, call the shared inference contract, persist metadata-only results, and return probabilities, decision, model version, and controlled error responses. Test invalid images and unavailable models.","priority:P2;api;django","Clinical platform extension"
"P2: Add a reviewer workflow for cases and predictions","Create a case queue and detail view showing the uploaded demo image, prediction metadata, optional Grad-CAM, reviewer notes, and decision history. Use de-identified demo data and do not present the workflow as a validated clinical service.","priority:P2;backend;workflow","Clinical platform extension"
"P2: Add Docker Compose for the backend and PostgreSQL","Provide a local web/database stack with environment variables and health checks. Exclude RSNA datasets and generated outputs from the image by default and document the development workflow.","priority:P2;docker;postgres","Clinical platform extension"
```
