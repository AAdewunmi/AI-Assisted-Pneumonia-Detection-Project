# PneumoDetect AI/ML Research Assistant Improvement Review

Repository reviewed: `AI-Assisted-Pneumonia-Detection-Project`

Review lens: Graduate AI Research Assistant and Graduate ML Research Assistant readiness for a university research group, clinical AI lab, clinical machine learning lab, principal investigator, research supervisor, or technical hiring reviewer.

This review is based on a static scan of the repository structure, source code, tests, notebooks, reports, saved artefacts, Docker/CI files, and local dataset layout. It does not assume any clinical validation or external reviewer involvement beyond what is visible in the repository.

## 1. Executive Summary

PneumoDetect is a strong applied prototype: it combines a clinical imaging use case, PyTorch/ResNet50 transfer learning, Grad-CAM explainability, a Flask triage dashboard, Docker, CI, tests, deployment documentation, and initial bias/error analysis. For a graduate AI or ML research assistant application, it already shows useful practical range and initiative.

The current repository would not yet read as a rigorous clinical AI research project. The biggest issue is traceability: several performance claims are either hard-coded, synthetic, notebook-only, or not reproducibly connected to a fixed split and checkpoint. There is also a critical class-index inconsistency: training and evaluation use RSNA `Target` directly, where `1` means pneumonia, but the Flask app treats output index `0` as pneumonia. That can invert the displayed clinical decision.

A reviewer would likely see the project as promising but methodologically unfinished. The highest-impact work is not to add more features. It is to fix class semantics, separate demo artefacts from real evaluation, add deterministic patient-level splits, create a real evaluation script, document dataset provenance and limitations, and make all reported metrics reproducible from code.

With 2-3 focused pull requests, the project could become much more persuasive for Graduate AI Research Assistant and Graduate ML Research Assistant roles.

If the target is to make PneumoDetect look like a production clinical AI platform, Django, Django REST framework, and PostgreSQL become worthwhile additions. They should be added as a platform layer around the corrected ML core, not as a substitute for reproducible ML evaluation. The right sequence is: first fix class mapping, safe inference, splits, evaluation, calibration, and documentation; then add a Django/DRF backend for authenticated case review, prediction APIs, model registry, audit logs, and persistent clinical workflow records.

## 2. Current Research Strengths

- The repository has a clear healthcare AI direction: pneumonia risk triage from chest X-ray images.
- The ML component is central rather than decorative: `src/model.py`, `src/train.py`, `src/data_loader.py`, `src/gradcam.py`, saved ResNet50 checkpoints, notebooks, and training logs are all present.
- Transfer learning with ResNet50 is a defensible starting point for a small medical imaging project.
- Grad-CAM is implemented in reusable code and tested, which helps show explainability awareness.
- The Flask app demonstrates applied clinical AI thinking by exposing probability, thresholding, and optional Grad-CAM overlays.
- CI, Docker, pytest coverage, and deployment documentation show useful engineering discipline.
- The project includes early bias/error analysis material and safe-use disclaimers, which are relevant to clinical AI review.
- Tests cover preprocessing shape, model initialization, training smoke paths, Grad-CAM outputs, threshold logic, Flask route basics, and subset creation.
- Local data appears to include the RSNA Pneumonia Detection Challenge files and a 2,000-patient subset, which is a credible public-dataset foundation when properly documented.

## 3. Biggest Research Gaps

- P0 class-index mismatch: `src/train.py` trains on `Target` labels directly, where `1` is pneumonia, and `notebooks/02_train_resnet50.ipynb` evaluates `F.softmax(outputs, dim=1)[:, 1]` as the pneumonia probability. `app/app.py` instead labels index `0` as pneumonia and index `1` as normal. This can invert predictions in the deployed app.
- Hard-coded and synthetic metrics are mixed with real project presentation. `app/templates/result.html` displays AUC `0.93` and sensitivity `0.89` without loading a real evaluation report. `notebooks/05_performance_review.ipynb` generates ROC/PR curves from random `y_true` and `y_score`. `notebooks/04_bias_analysis.ipynb` uses random/synthetic labels for bias AUC.
- There is no reproducible research-grade split pipeline. The training code uses one loader and computes training accuracy, but no explicit train/validation/test split, patient-level split manifest, or leakage check.
- Dataset provenance is not clear enough for a clinical ML reviewer. The README states RSNA subset paths, but there is no data card, no download/licensing notes, no exact subset seed, no patient-level split description, and no explanation of duplicated rows from multiple pneumonia bounding boxes.
- Local subset labels are inconsistent with the subset image folder. `data/rsna_subset/stage_2_train_labels.csv` has all 30,227 RSNA label rows, while only 2,000 local subset patient IDs match images, producing 2,272 matched rows because some patients have multiple boxes.
- Model comparison is mostly asserted in notebooks/reports rather than driven by reproducible scripts. There is no clean `evaluate.py` that regenerates the reported tables from a checkpoint and split file.
- Calibration and operating-point selection are missing. The dashboard exposes a threshold slider, but the repository does not show threshold selection from validation data, sensitivity/specificity trade-off tables, calibration curves, Brier score, or temperature scaling.
- Preprocessing is duplicated and partly inconsistent across `src/data_loader.py`, `app/app.py`, `src/gradcam.py`, and notebooks. DICOM normalization differs between paths.
- The app silently falls back to random weights if the model checkpoint is missing or fails to load. That is unsafe and undermines clinical AI credibility.
- The current Flask app is useful as a demo, but it does not yet look like a production clinical AI platform. There is no authenticated reviewer workflow, database-backed case history, model registry, audit log, prediction record, or governance metadata store.
- Tests are useful but not yet research-reproducibility tests. Some tests mutate project-root artefacts, including deleting `saved_models/*.pt` in `tests/test_integration_pipeline.py`, which is risky for a repository with tracked model files.
- Documentation is scattered across README, `notebooks/docs/`, `reports/`, `issues/`, and notebooks. It lacks a concise research protocol, model card, data card, experiment index, and evaluation report generated from real labels.

## 4. AI and ML Research Readiness Assessment

Clinical AI framing: promising but under-specified. The README and syllabus explain clinician triage and safe-use intent, but the repository needs a tighter research question, clinical operating point rationale, false-negative framing, and clearer statement that this is not clinically validated.

ML problem definition: present but incomplete. Binary classification is clear, but class semantics must be fixed everywhere. The distinction between normal, no lung opacity/not normal, and lung opacity in RSNA should be documented because collapsing RSNA labels into `Target` has clinical meaning.

Dataset understanding: partial. The code uses RSNA files and labels, but there is no data card with source, license/access path, cohort size, class distribution after filtering, duplicate patient rows, bounding-box handling, train/validation/test split details, or limitations.

Preprocessing and augmentation: basic. Resize to 224x224 and ImageNet normalization are implemented. Augmentation is not currently a robust research pipeline. DICOM preprocessing should be centralized and consistent.

Modelling: good starting point. ResNet50 baseline and partial fine-tuning are implemented. The rationale for ImageNet transfer learning on X-rays should be written explicitly, along with known limitations.

Training and validation: weak for research readiness. `src/train.py` trains and logs training loss/accuracy, but there is no validation loop, early stopping, checkpoint selection on validation ROC-AUC or loss, seed control, split manifest, or metadata capture.

Evaluation: weak as currently presented. There are metric notebooks and figures, but real metrics are not reproducibly tied to real split labels and a checkpoint. Synthetic metrics must be clearly marked as demos and removed from research claims.

Explainability: useful but needs clinical quality control. Grad-CAM exists and is tested for shape/range, but the repository needs Grad-CAM review on true positives, false positives, false negatives, and high-confidence errors, with caveats about Grad-CAM limitations.

Bias and robustness: conceptually present, methodologically early. Image-derived slices are a good start, but synthetic labels and tiny uploaded-image samples cannot support fairness claims. The project should frame these as pipeline scaffolds until real labeled test data is used.

Reproducibility: mixed. CI and Docker are strengths. Research reproducibility is weaker because there are no fixed split manifests, experiment configs, seed handling, real evaluation script, or machine-readable experiment registry.

Safe-use awareness: present but basic. The disclaimer appears in the UI and README. It should be expanded into a model card, limitations section, failure-mode section, and governance language.

## 5. Role-Specific Fit Assessment

### Graduate AI Research Assistant Fit

The project demonstrates applied clinical AI awareness through a healthcare use case, Grad-CAM explainability, safe-use disclaimers, and initial bias/error analysis. It would appeal to a research group looking for a candidate who can build end-to-end prototypes and communicate model behavior.

The gap is research framing and clinical grounding. The repository needs a sharper research question, literature grounding, stronger limitations, clinically meaningful evaluation, and careful distinction between prototype evidence and clinical validity. Fixing unsupported metrics and adding model/data cards would substantially improve AI research assistant fit.

### Graduate ML Research Assistant Fit

The project demonstrates practical ML engineering: PyTorch datasets, transfer learning, training loops, checkpointing, tests, CI, Docker, and deployment. It shows enough ML work to be more than an app-only project.

The gap is methodological rigor. A Graduate ML Research Assistant reviewer will look for deterministic splits, leakage prevention, validation-based model selection, baselines, ablations, calibration, robust metrics, experiment tracking, and reproducible evaluation scripts. Those are the highest-value additions.

## 6. Highest-Impact Improvements

### P0: must fix before presenting the project professionally

1. Fix class-index semantics everywhere.
   - Make `class_names = ["non_pneumonia", "pneumonia"]` or equivalent explicit.
   - Update `app/app.py`, `app/templates/result.html`, tests, notebooks, and docs so pneumonia probability consistently uses output index `1` unless the checkpoint is retrained with a different mapping.

2. Remove or quarantine unsupported dashboard metrics.
   - Replace hard-coded AUC/sensitivity in `app/templates/result.html` with values loaded from a real evaluation JSON, or hide them until unavailable.
   - Mark synthetic notebook outputs as demos, not model performance evidence.

3. Add deterministic patient-level split manifests.
   - Create `src/splits.py` or `scripts/create_splits.py`.
   - Generate `data/metadata/splits.csv` or `splits/rsna_subset_seed42.csv` with patient IDs and split labels.
   - Ensure duplicate rows for the same `patientId` cannot cross splits.

4. Add a real evaluation script.
   - Create `src/evaluate.py` that loads a checkpoint, split manifest, and labels, then writes ROC-AUC, PR-AUC, sensitivity, specificity, confusion matrix, PPV, NPV, and threshold table to `reports/evaluation/`.

5. Stop silent random-weight inference.
   - In `app/app.py`, fail loudly or show a clear unavailable-model state if `MODEL_PATH` is missing or incompatible.
   - Never render clinical-style predictions from random weights.

6. Add dataset documentation.
   - Create `docs/data-card-rsna.md` with provenance, access instructions, label definitions, subset generation, class counts, duplicate patient-row handling, limitations, and allowed use.

7. Make tests non-destructive.
   - Refactor tests that delete or overwrite tracked `saved_models/`, `reports/`, or `training_summary.csv`.
   - Use `tmp_path` and dependency injection for training artefacts.

### P1: strong improvements that would make the project stand out

1. Add baseline and ablation comparisons.
   - Compare logistic regression or linear probe on frozen embeddings, ResNet50 frozen head, ResNet50 partially fine-tuned, class-weighted/focal loss, and balanced sampler.

2. Add validation-based threshold analysis.
   - Report candidate thresholds for high sensitivity, balanced Youden index, and high PPV/NPV.
   - Explain which operating point the dashboard defaults to and why.

3. Add calibration analysis.
   - Compute reliability curves, expected calibration error, Brier score, and optional temperature scaling.

4. Convert notebook-only analysis into scripts plus reports.
   - Keep notebooks for exploration, but make final metrics reproducible through Python modules.

5. Add model card and research protocol.
   - Create `docs/model-card.md` and `docs/research-protocol.md`.

6. Improve Grad-CAM review.
   - Generate true positive, true negative, false positive, false negative, and high-confidence-error panels.
   - Add caveats that Grad-CAM is not a clinical explanation or localization proof.

7. Add image-derived robustness checks on real labeled test data.
   - Brightness, contrast, resolution, aspect ratio, DICOM photometric interpretation, and perturbation sensitivity.

8. Add experiment tracking.
   - A simple `reports/experiments/experiment_index.csv` or YAML config files are enough.

9. Add a production clinical platform layer after the ML core is safe.
   - Scaffold Django and Django REST framework around `src/inference.py`.
   - Use PostgreSQL for prediction records, case metadata, model versions, reviewer notes, and audit events.
   - Keep research code in `src/`; do not bury training/evaluation inside web views.

### P2: optional polish that would improve research presentation

1. Add a 60-second reviewer path to the README.
2. Add architecture and ML pipeline diagrams.
3. Add badges only for checks that are actually configured and passing.
4. Use Git LFS, release assets, or external storage for model weights instead of ordinary Git tracking.
5. Add pre-commit hooks for formatting and linting.
6. Add a short demo GIF, but keep it separate from evaluation evidence.
7. Add a glossary for clinical and ML terms.
8. Retire the Flask UI after Django reaches parity, or keep it clearly labeled as a legacy demo.

## 7. File-Level Recommendations

`app/app.py`
- Fix class probability mapping. With current training labels, `pneumonia_prob` should come from index `1`, and `normal_or_non_pneumonia_prob` from index `0`.
- Remove comments saying index `0` is pneumonia unless the model is retrained and documented that way.
- Replace random-weight fallback with explicit failure or model-unavailable UI behavior.
- Reuse a shared preprocessing/inference helper instead of duplicating transform logic.
- Validate threshold input is within `[0, 1]`.

`app/templates/result.html`
- Remove hard-coded AUC `0.93` and sensitivity `0.89`.
- If performance metadata exists, show checkpoint ID, evaluation split, metric date, and threshold-specific values.
- Otherwise show "evaluation metrics unavailable for this checkpoint" rather than invented values.

`app/utils.py`
- Keep threshold helper, but add validation and tests for equality behavior (`probability == threshold`), invalid thresholds, and output contract.

`src/data_loader.py`
- Centralize image loading and DICOM normalization.
- Add a strict research mode that raises on missing/corrupt images instead of returning zero tensors.
- Preserve synthetic fallback only for tests and mark it clearly.
- Add train/eval transform builders: deterministic eval transforms and constrained train augmentations.
- Handle duplicate patient rows intentionally. For classification, consider one label row per patient or document how multi-box rows are aggregated.

`src/model.py`
- Add explicit `class_names` metadata and document output ordering.
- Consider returning a small metadata object or saving class names with checkpoints.
- Keep ResNet50 baseline and fine-tuned builders.

`src/train.py`
- Add split-aware training with train and validation loaders.
- Select best checkpoint by validation metric, not training accuracy.
- Log validation loss, ROC-AUC, PR-AUC, sensitivity, specificity, and threshold metrics.
- Add seed control, config saving, and output directory arguments.
- Avoid writing root-level `training_summary.csv` as the main artefact.

`src/evaluate.py` (new)
- Load checkpoint, split manifest, labels, and image folder.
- Compute clinical classification metrics and threshold table.
- Save `metrics.json`, `predictions.csv`, `confusion_matrix.png`, `roc_curve.png`, `pr_curve.png`, and `calibration_curve.png`.

`src/splits.py` or `scripts/create_splits.py` (new)
- Generate deterministic patient-level splits.
- Check that no `patientId` appears in more than one split.
- Store class counts by split.

`src/metrics.py` (new)
- Implement sensitivity, specificity, PPV, NPV, ROC-AUC, PR-AUC, confusion matrix, threshold tables, Brier score, and confidence intervals where feasible.

`src/calibration.py` (new)
- Add reliability binning, ECE, Brier score, and temperature scaling helpers.

`src/inference.py` (new)
- Centralize model loading, preprocessing, class mapping, probability output, and threshold decisions for both Flask and tests.
- Return a stable typed contract that the future Django API can persist: model version, class names, probabilities, threshold, decision, preprocessing version, inference time, and optional Grad-CAM path.

`backend/` (new Django platform layer)
- Add Django only after the ML inference contract is corrected and tested.
- Keep Django as the clinical workflow platform and keep `src/` as the ML/research engine.
- Suggested apps: `accounts`, `cases`, `predictions`, `models_registry`, `audit`, and `api`.
- Use Django REST framework for API endpoints and Django admin for internal review of cases, model versions, and audit events.

`backend/cases/` (new)
- Store uploaded case metadata, original filename, de-identified public dataset reference when applicable, upload timestamp, status, and reviewer assignment.
- Do not store real patient identifiers. For public RSNA examples, store dataset IDs only where licensing and privacy permit.

`backend/predictions/` (new)
- Store prediction outputs: case, model version, pneumonia probability, non-pneumonia probability, threshold, decision, inference latency, Grad-CAM path, and raw metadata JSON.
- Add indexes on created time, decision, model version, and reviewer status.

`backend/models_registry/` (new)
- Store model name, version, checkpoint path or release URL, class mapping, training dataset version, split ID, selected threshold, evaluation report path, calibration status, and active/inactive flag.
- Require an active model version for prediction APIs.

`backend/audit/` (new)
- Log case creation, prediction generation, threshold changes, reviewer decisions, model activation, and failed inference attempts.
- Include actor, timestamp, action, object type, object ID, and metadata.

`backend/api/` or DRF routers (new)
- Add endpoints such as `POST /api/predictions/`, `GET /api/cases/`, `GET /api/models/active/`, `POST /api/cases/{id}/review/`, and `GET /api/health/`.
- Make the prediction endpoint call `src.inference`, then persist the returned contract.

`backend/templates/` or future frontend
- If keeping server-rendered Django pages, build reviewer workflows: case queue, case detail, original image, Grad-CAM overlay, prediction details, model metadata, reviewer notes, and audit trail.
- Avoid presenting the tool as a diagnostic device.

`src/gradcam.py`
- Use the shared preprocessing path.
- Allow target class selection, especially pneumonia class.
- Avoid all-one fallback heatmaps in research mode because they can mask invalid explanations.
- Add optional Grad-CAM quality metadata such as heatmap min, max, entropy, and lung-region overlap if segmentation masks are later added.

`src/analysis_cam.py`
- Merge with `src/gradcam.py` or make it a thin wrapper. Avoid two Grad-CAM pathways that can diverge.

`notebooks/05_performance_review.ipynb`
- Replace random `y_true` and `y_score` with outputs from `src/evaluate.py`.
- If synthetic data remains, title it "synthetic demo" and do not use its metrics in project claims.

`notebooks/04_bias_analysis.ipynb`
- Keep image-derived slice scaffolding, but clearly separate synthetic-label demos from real bias/error analysis.
- Use real labeled test predictions when available.

`notebooks/docs/performance_report_v1.md`
- Add evidence links to the exact script, split manifest, checkpoint hash, and prediction CSV used to produce each metric.
- Remove or caveat unsupported claims such as near-perfect accuracy unless fully reproducible.

`notebooks/docs/bias_analysis.md`
- Replace `None`/synthetic AUC values with either real labeled results or a statement that labeled bias analysis is pending.

`README.md`
- Add a research abstract, research question, dataset card link, model card link, reproducible commands, evaluation table, and limitations.
- State exactly which claims are measured from real test data and which are demo outputs.

`requirements.txt`
- Fix inconsistent PyTorch pins. The macOS x86_64 comment says 2.2.x, but the file pins `torch==2.12.0` with `torchvision==0.17.2`, which appears inconsistent.
- Consider a lockfile or separate CPU/GPU install notes.
- If adding the production platform layer, add pinned `Django`, `djangorestframework`, `psycopg`, `dj-database-url`, `whitenoise`, and a test database strategy.

`environment.yml`
- Remove the absolute `prefix`.
- Pin versions or state it is a loose conda environment.

`.gitignore`
- Revisit ignored-but-tracked files. `Dockerfile` and `.dockerignore` are tracked but also ignored.
- Decide whether model weights are tracked, Git LFS-managed, or release assets.

`.dockerignore`
- Exclude data folders, uploads, generated outputs, notebooks with embedded large images if not needed, and caches.
- Avoid copying `.env` or local datasets into production images.

`Dockerfile`
- Prefer `gunicorn` for production serving.
- Avoid copying all local generated artefacts and data into the image.
- Add a healthcheck if desired.

`docker-compose.yml` (new)
- Add services for `web` and `postgres` once Django/PostgreSQL are introduced.
- Use environment variables for database URL, model path, secret key, debug mode, allowed hosts, and media/static paths.
- Include a local development volume strategy that does not copy full RSNA data into containers by default.

`.github/workflows/ci.yml`
- Add non-destructive research smoke tests.
- Consider an evaluation smoke test on a tiny synthetic fixture and a Docker healthcheck.
- Avoid tests that mutate tracked artefacts.
- Add Django checks, migration checks, DRF API tests, and Docker Compose smoke tests once the platform layer exists.

`tests/`
- Preserve useful existing tests, but add split, leakage, metric, calibration, class-mapping, and strict-inference tests.
- Refactor root-writing tests to write under `tmp_path`.

`saved_models/`
- Add checkpoint metadata sidecars such as `resnet50_best.metadata.json` with class mapping, dataset version, split ID, training config, metric used for selection, and date.

`reports/`
- Separate real evaluation reports from synthetic/demo reports.
- Use stable names such as `reports/evaluation/rsna_subset_seed42_resnet50_best/`.

`data/`
- Keep ignored locally, but document exact expected structure.
- Add a small tracked metadata/sample fixture if licensing allows, not full medical images.

## 8. Research Framing Recommendations

Research question:
- "Can an ImageNet-pretrained ResNet50 classifier detect pneumonia-positive RSNA chest X-rays from a patient-level held-out test set, and how do sensitivity, calibration, and Grad-CAM localization behavior vary across image-quality slices?"

Project abstract:
- State the clinical problem, dataset, model family, evaluation design, explainability method, and limitations in 150-200 words.
- Avoid claiming diagnostic readiness.

Motivation:
- Emphasize triage support, workload pressure, false-negative risk, and the need for transparent evaluation.
- State that chest X-ray pneumonia detection is clinically consequential but label-noisy and dataset-shift-prone.

Clinical context:
- Clarify that pneumonia detection from radiographs is not equivalent to diagnosis.
- Explain false negatives, false positives, and why sensitivity/specificity trade-offs matter.

Related work:
- Add a short related-work section covering ResNet transfer learning, chest X-ray classification datasets, Grad-CAM, calibration, and model cards/data cards.
- Use the section to justify method choices, not to overclaim novelty.

Hypotheses:
- Example H1: class imbalance handling improves pneumonia sensitivity compared with the frozen-head baseline.
- Example H2: partial fine-tuning improves ROC-AUC but may worsen calibration without temperature scaling.
- Example H3: performance and confidence vary across image brightness/resolution slices.

Contribution statement:
- Frame the contribution as a reproducible applied clinical ML pipeline, not a new diagnostic model.
- Example contributions: deterministic RSNA subset pipeline, ResNet50 transfer-learning baseline, threshold-aware clinical metrics, Grad-CAM review workflow, and responsible AI documentation.

Limitations:
- Public dataset labels, no demographic fairness metadata, no external validation, no radiologist adjudication, no prospective clinical workflow validation, no regulatory clearance, and possible shortcut learning.

Future research:
- External validation, calibration, uncertainty estimation, multi-label diagnosis, report-label alignment, demographic subgroup analysis when metadata is available, and clinician-centered Grad-CAM review.

## 9. ML Pipeline Recommendations

Data ingestion:
- Create one data-ingestion path that validates CSV columns, image existence, DICOM readability, and patient ID matching.
- Emit a dataset summary JSON with row count, unique patients, class counts, missing images, duplicate patient rows, and image-format counts.

Preprocessing:
- Put DICOM normalization, grayscale-to-RGB conversion, resizing, tensor conversion, and ImageNet normalization in one shared module.
- Document why ImageNet normalization is used and test it.

Augmentation:
- Add train-only augmentations such as small rotations, mild translation, brightness/contrast jitter within clinically reasonable bounds, and horizontal flips only if clinically acceptable for the task.
- Keep validation/test transforms deterministic.

Train/test splitting:
- Split by patient ID, not row.
- Save split manifests and never infer splits from directory names alone.

Leakage prevention:
- Assert no patient ID appears across multiple splits.
- Ensure duplicate bounding-box rows remain within the same split.
- Prevent generated PNGs from being accidentally included in training if they are derived from test uploads.

Baseline modelling:
- Add a simple baseline: majority class, logistic regression on frozen CNN embeddings, or frozen ResNet50 linear head.
- Compare against balanced sampler, focal loss, and fine-tuning.

ResNet50 training:
- Keep frozen-head and fine-tuned variants.
- Add validation monitoring, early stopping, and checkpoint metadata.

Model comparison:
- Produce a single comparison table with model variant, split ID, checkpoint ID, ROC-AUC, PR-AUC, sensitivity, specificity, PPV, NPV, threshold, calibration score, and notes.

Hyperparameter tuning:
- Keep it small: learning rate, batch size, freeze strategy, class imbalance strategy, and augmentation on/off.
- Log every run.

Evaluation:
- Use held-out test data once after model selection.
- Report confidence intervals where feasible, especially for sensitivity and specificity.

Inference:
- Move inference into `src/inference.py` and make Flask call it.
- Return a typed structure: probabilities, predicted class, threshold, decision, class names, model metadata, and optional Grad-CAM path.

Artefact storage:
- Save checkpoints, metrics, configs, predictions, and figures under a run directory.
- Include a metadata JSON next to each checkpoint.

Explainability:
- Generate Grad-CAM for selected error categories and representative correct cases.
- Do not treat Grad-CAM as proof of clinical reasoning.

Calibration:
- Add calibration plots and optional temperature scaling.
- Show calibrated and uncalibrated probabilities if scaling is used.

Error analysis:
- Produce false-negative and false-positive tables with patient ID, probability, confidence bucket, image quality features, and Grad-CAM path.

## 10. Experimental Design Recommendations

Train/validation/test splitting:
- Use deterministic stratified patient-level splits, such as 70/15/15 or 80/10/10.
- Store the random seed and split file.

Leakage prevention:
- Enforce no patient overlap across splits.
- Treat multiple RSNA rows for one patient as one patient-level unit.

Baselines:
- Include majority-class baseline, frozen ResNet50 head, balanced sampler, focal loss, and partial fine-tuning.

Ablation studies:
- Compare no augmentation vs constrained augmentation.
- Compare class imbalance strategies.
- Compare frozen vs layer4 fine-tuning vs layer3/layer4 fine-tuning.
- Compare uncalibrated vs calibrated probabilities.

Threshold analysis:
- Use validation data to choose candidate thresholds.
- Report sensitivity/specificity trade-offs and lock the selected threshold before test evaluation.

Calibration:
- Report Brier score, reliability curve, ECE, and confidence buckets.
- Add temperature scaling fitted on validation data only.

Robustness checks:
- Brightness, contrast, resolution, mild rotation, resizing strategy, and DICOM photometric interpretation.
- Use perturbations carefully and label them as robustness probes, not clinical validation.

Statistical reporting:
- Add bootstrap confidence intervals for ROC-AUC, PR-AUC, sensitivity, and specificity.
- Report sample counts for each slice.

Random seeds:
- Set Python, NumPy, PyTorch, and DataLoader seeds.
- Log seed values with each run.

Dataset versioning:
- Create a dataset manifest with file hashes or at least patient ID lists and source CSV checksum.

Model selection:
- Select checkpoint by validation ROC-AUC, PR-AUC, or clinically chosen sensitivity-specificity criterion.
- Do not select by training accuracy.

Experiment tracking:
- A lightweight CSV/YAML registry is sufficient.
- Include run ID, git commit, data split, config, checkpoint path, metrics path, and notes.

Experiment documentation:
- Add a short `reports/experiments/README.md` explaining how to reproduce each reported result.

## 11. Clinical AI Evaluation Recommendations

Sensitivity and specificity:
- Report both at the selected operating threshold.
- Emphasize sensitivity for missed pneumonia risk, but do not ignore false positives.

ROC-AUC and PR-AUC:
- Include both. PR-AUC is important with class imbalance.

Confusion matrices:
- Show raw counts and normalized percentages.
- Include threshold used.

False negatives:
- Create a false-negative review table.
- Include Grad-CAM, probability, image quality, and whether the case has subtle or multifocal opacity if such annotation is available.

False positives:
- Review whether false positives focus on non-lung artifacts, borders, medical devices, or non-pneumonia abnormalities.

Predictive values:
- Report PPV and NPV for the test set, with a note that these depend on dataset prevalence.

Confidence buckets:
- Bucket predictions by confidence and report error rate/calibration per bucket.

Brightness slices:
- Compute metrics by low/mid/high brightness on real labeled test data.

Resolution slices:
- Compute metrics by pixel count or original DICOM resolution.

Image-derived slices:
- Include contrast, aspect ratio, photometric interpretation, and possibly view position if DICOM metadata is reliable.

Grad-CAM review:
- Include examples for TP, TN, FP, FN, and high-confidence errors.
- Add a statement that Grad-CAM requires clinical review and can be misleading.

Clinical interpretation:
- Link metrics to triage workflow, not diagnosis.
- State what action a "High Risk" output should and should not imply.

## 12. Error, Bias, Explainability, and Robustness Recommendations

False positive review:
- Add a report section listing common false-positive patterns and whether Grad-CAM focuses outside lung fields.

False negative review:
- Make false negatives the most visible error category because they are clinically high risk.

Confidence buckets:
- Add calibration and error-rate tables by confidence bucket.

Brightness slices:
- Use real labels and include sample counts per bin.

Resolution slices:
- Avoid AUC for bins with too few positives/negatives. Report "not enough samples" instead.

Perturbation testing:
- Test small brightness/contrast shifts, resize interpolation changes, mild rotations, and JPEG compression.
- Record whether predictions flip near the selected threshold.

Grad-CAM review of misclassified cases:
- Generate overlays for FPs and FNs from the held-out test set.
- Store them under a run-specific folder.

Grad-CAM quality:
- Add qualitative criteria: lung-field focus, opacity-region plausibility, artifact focus, diffuse heatmap, or blank/invalid heatmap.

Calibration:
- Treat calibration as a responsible AI requirement because the app displays probabilities.

Uncertainty:
- Add confidence intervals and possibly Monte Carlo dropout or test-time augmentation later, but start with calibration and confidence buckets.

Fairness:
- Since the visible dataset lacks demographic metadata, do not claim demographic fairness.
- State that subgroup fairness requires age, sex, race/ethnicity, scanner/site, and clinical metadata.

Subgroup analysis when metadata becomes available:
- Report performance by age group, sex, acquisition site, view position, scanner type, and disease prevalence.

Safe-use messaging:
- Strengthen UI and README language: research prototype, not a diagnostic device, not validated for clinical deployment, requires radiologist/clinician review.

Clinical governance:
- Add notes on external validation, monitoring, audit logs, data governance, regulatory review, and human oversight before any clinical use.

## 13. Testing Recommendations

Preserve the existing test suite, but add research-specific tests and refactor destructive tests to avoid modifying project-root artefacts.

`tests/test_preprocessing_contract.py`
- Verify PNG and DICOM preprocessing produce `(3, 224, 224)` float tensors.
- Verify ImageNet normalization is applied consistently.
- Verify no NaNs/Infs and deterministic eval transforms.

`tests/test_augmentation_constraints.py`
- Verify train augmentations preserve tensor shape and label.
- Verify validation/test transforms do not include random augmentation.
- Verify augmentation intensity stays within configured bounds.

`tests/test_split_integrity.py`
- Verify split manifests contain required columns.
- Verify patient IDs are unique across train/validation/test.
- Verify class counts are nonzero in each split.

`tests/test_leakage_prevention.py`
- Build a fixture with duplicate `patientId` rows and assert they remain in one split.
- Assert generated upload/output folders are never included as training data.

`tests/test_training_smoke_research.py`
- Run one tiny training epoch under `tmp_path`.
- Verify train and validation metrics are logged.
- Verify checkpoint selection uses validation metric, not training accuracy.

`tests/test_inference_contract.py`
- Verify inference returns class names, probabilities summing to one, pneumonia probability from the documented index, threshold, and decision.

`tests/test_prediction_output_shape_type.py`
- Verify model output shape `(batch_size, 2)` and probability dtype/shape.

`tests/test_threshold_behavior.py`
- Expand current threshold tests to include invalid thresholds, exact equality, threshold `0`, and threshold `1`.

`tests/test_metrics_correctness.py`
- Verify sensitivity, specificity, PPV, NPV, ROC-AUC, PR-AUC, and confusion matrix against small hand-calculated arrays.

`tests/test_calibration_helpers.py`
- If calibration helpers are added, verify Brier score, binning, ECE, and temperature scaling shape/contracts.

`tests/test_gradcam_contract.py`
- Verify Grad-CAM heatmap shape, range `[0, 1]`, non-empty behavior, selected target class, and overlay dimensions.

`tests/test_bias_helpers.py`
- Verify brightness, resolution, confidence bucket, and slice-metric functions.
- Verify bins with one class return "not enough samples" rather than misleading AUC.

`tests/test_artifact_loading.py`
- Verify checkpoint plus metadata sidecar load correctly.
- Verify missing metadata fails with a useful error in research mode.

`tests/test_invalid_images.py`
- Verify corrupt PNG/JPEG/DICOM handling.
- Verify strict research mode raises, while app mode returns a controlled error.

`tests/test_flask_prediction_route.py`
- Use a valid synthetic image and monkeypatched inference function.
- Assert `/predict` renders probabilities with correct class mapping and no hard-coded metrics.

`tests/test_docker_ci_smoke.py`
- Keep this lightweight or run in CI only.
- Verify the Docker image starts and `/health` returns OK.

Existing tests to refactor:
- `tests/test_integration_pipeline.py` currently deletes files in `saved_models/` and reports folders. Move all output paths to `tmp_path`.
- Tests importing `app.app` load the model at import time. Use lazy loading or monkeypatching to avoid slow and stateful tests.

## 14. Documentation Recommendations

README:
- Add a research abstract at the top.
- Add a 60-second reviewer section with problem, data, model, evaluation, explainability, limitations, and how to reproduce.
- Add links to data card, model card, evaluation report, and deployment.
- Add a real evaluation table only after metrics are reproducible.

Setup instructions:
- Separate local app setup, research training setup, and Docker setup.
- Fix PyTorch version notes.

Research abstract:
- Include dataset, method, evaluation design, and limitations.

Clinical context:
- Explain triage support, false-negative risk, false-positive burden, and non-diagnostic use.

Architecture notes:
- Add app architecture and ML pipeline diagrams.

AI pipeline documentation:
- Describe ingest, preprocessing, model, thresholding, explainability, and output.

ML pipeline documentation:
- Describe split generation, training, validation, evaluation, checkpointing, and reporting.

Dataset documentation:
- Create `docs/data-card-rsna.md`.
- Include source, access, local directory structure, expected files, label definitions, class counts, subset seed, limitations, and prohibited claims.

Training instructions:
- Add exact commands with config, seed, output directory, and expected artefacts.

Evaluation report:
- Create `docs/evaluation-report.md` generated or manually synchronized from `src/evaluate.py` outputs.

Screenshots:
- Keep dashboard screenshots but label them as UI demos, not validation evidence.

Example predictions:
- Include example predictions only if sourced from the held-out test set and de-identified public data.

Model card:
- Add intended use, out-of-scope use, training data, evaluation data, metrics, limitations, ethical considerations, and safe-use warnings.

Data card:
- Add dataset source, composition, preprocessing, missing metadata, known biases, and split policy.

Bias analysis report:
- Separate real results from synthetic scaffolding.

Experiment logs:
- Add a run index and keep logs under `reports/experiments/`.

API usage:
- If exposing an API later, document input formats, output schema, threshold behavior, and errors.

Deployment notes:
- Add Render-specific notes, model path configuration, health checks, and warnings about not deploying random weights.

Known limitations:
- Make this prominent.

Future research:
- Keep it concrete: external validation, calibration, uncertainty, subgroup fairness with metadata, and clinician review.

## 15. Research-Facing Improvements

Make the repository understandable within 60 seconds:

- README first screen: one-paragraph abstract, status badge, app link, and "not clinically validated" statement.
- Add a small table: dataset, task, model, split, primary metric, explainability, deployment.
- Add one architecture diagram: upload/inference path.
- Add one ML pipeline diagram: data -> split -> train -> validate -> evaluate -> model card -> app.
- Add a training command summary.
- Add an evaluation command summary.
- Add a model performance table only after real metrics are generated by `src/evaluate.py`.
- Add an ablation table with rows for baseline, balanced sampler, focal loss, and fine-tuned model.
- Add Grad-CAM examples grouped by TP/TN/FP/FN.
- Add a concise bias/error analysis summary with sample counts and caveats.
- Move synthetic/demo figures to a clearly named demo folder.
- Add a "Reviewer Quickstart" that can clone, install, run tests, run a tiny training smoke test, and run evaluation on a fixture.

Production clinical AI platform signal:

- Show a platform architecture diagram: Django/DRF API -> `src.inference` -> model artefact -> PostgreSQL prediction record -> reviewer case view -> audit log.
- Keep the first reviewer path focused on ML validity, then show the clinical platform workflow.
- Add a short "Production Platform Scope" section to the README that explains what Django/PostgreSQL adds: authentication, case review, model registry, prediction history, and auditability.
- Add a "Not Implemented / Not Clinical Deployment" note for missing real-world requirements: PACS integration, hospital SSO, PHI governance, clinician validation, regulatory review, monitoring, and incident response.
- Include a small API contract table for the prediction endpoint: accepted image file, threshold, model version, probability outputs, decision, Grad-CAM path, and error responses.
- Add a screenshot or mockup of a case-review page only after it reflects real platform behavior.
- Make PostgreSQL records metadata-only by default. Avoid storing real patient data or full medical images unless a privacy and governance policy exists.
- Present Django/DRF/PostgreSQL as production-platform engineering, not as evidence that the model is clinically validated.

Suggested platform architecture:

```text
pneumodetect/
|-- src/                         # ML/research engine
|   |-- inference.py             # shared safe inference contract
|   |-- evaluate.py
|   |-- metrics.py
|   |-- calibration.py
|   |-- gradcam.py
|   `-- model.py
|-- backend/                     # Django clinical AI platform
|   |-- manage.py
|   |-- pneumodetect_api/
|   |-- accounts/
|   |-- cases/
|   |-- predictions/
|   |-- models_registry/
|   |-- audit/
|   `-- api/
|-- app/                         # legacy Flask demo or migration target
|-- docs/
|-- tests/
|-- Dockerfile
|-- docker-compose.yml
`-- .github/workflows/
```

## 16. Suggested GitHub Issues

Title:
Fix class-index mapping across training, evaluation, and Flask inference

Body:
Training uses RSNA `Target` labels where `1` indicates pneumonia, but `app/app.py` currently treats output index `0` as pneumonia. Define a single class mapping, update app inference, templates, notebooks, tests, and checkpoint metadata, and add an inference contract test.

Labels:
bug, ml, clinical-safety, P0

Priority:
P0

Title:
Remove hard-coded and synthetic performance metrics from dashboard claims

Body:
`app/templates/result.html` displays fixed AUC and sensitivity values, and performance notebooks include synthetic metrics. Replace dashboard metrics with checkpoint-specific evaluation metadata or hide them when unavailable. Clearly label synthetic demo outputs.

Labels:
documentation, evaluation, clinical-safety, P0

Priority:
P0

Title:
Create deterministic patient-level RSNA split manifests

Body:
Add a split-generation script that creates train/validation/test manifests by patient ID, stores the seed, reports class counts, and verifies no patient leakage across splits.

Labels:
data, reproducibility, ml, P0

Priority:
P0

Title:
Add reproducible evaluation script and real metrics report

Body:
Create `src/evaluate.py` to load a checkpoint and split manifest, compute ROC-AUC, PR-AUC, sensitivity, specificity, PPV, NPV, confusion matrix, threshold table, and calibration metrics, then write artefacts under `reports/evaluation/`.

Labels:
evaluation, reproducibility, ml, P0

Priority:
P0

Title:
Fail safely when model checkpoint is missing or incompatible

Body:
Replace random-weight fallback in Flask model loading with explicit model-unavailable behavior. Add tests that missing checkpoints cannot produce clinical-style predictions.

Labels:
app, clinical-safety, bug, P0

Priority:
P0

Title:
Create RSNA data card

Body:
Document dataset source, access requirements, label definitions, class distribution, subset construction, duplicate patient-row handling, limitations, missing metadata, and intended use constraints.

Labels:
documentation, data, responsible-ai, P0

Priority:
P0

Title:
Refactor tests to avoid deleting tracked model and report artefacts

Body:
Move training smoke outputs to `tmp_path` and avoid mutating `saved_models/`, `reports/`, or `training_summary.csv` in tests. Add output-directory arguments where needed.

Labels:
testing, code-quality, P0

Priority:
P0

Title:
Centralize preprocessing and DICOM handling

Body:
Create shared preprocessing utilities used by training, evaluation, Grad-CAM, and Flask inference. Ensure DICOM normalization, resizing, RGB conversion, and ImageNet normalization are consistent.

Labels:
data-processing, ml, app, P1

Priority:
P1

Title:
Add validation loop and validation-based checkpointing

Body:
Update training to use train and validation loaders, log validation metrics, and save best checkpoints by validation ROC-AUC or clinically selected metric rather than training accuracy.

Labels:
training, ml, reproducibility, P1

Priority:
P1

Title:
Add threshold analysis and operating-point selection

Body:
Generate threshold tables on validation data, including sensitivity, specificity, PPV, NPV, and confusion matrices. Set dashboard default threshold from a documented validation operating point.

Labels:
evaluation, clinical-ai, P1

Priority:
P1

Title:
Add calibration analysis and probability quality report

Body:
Implement Brier score, reliability curves, ECE, and optional temperature scaling. Report calibrated and uncalibrated performance.

Labels:
calibration, evaluation, responsible-ai, P1

Priority:
P1

Title:
Create model card for PneumoDetect ResNet50

Body:
Document model architecture, intended use, out-of-scope use, training data, evaluation data, metrics, limitations, ethical considerations, class mapping, and safe-use warnings.

Labels:
documentation, responsible-ai, clinical-ai, P1

Priority:
P1

Title:
Convert bias analysis from synthetic labels to real test predictions

Body:
Use held-out test predictions from `src/evaluate.py` for brightness, resolution, confidence, and error analyses. Keep synthetic analysis only as a clearly labeled demo fallback.

Labels:
bias, evaluation, responsible-ai, P1

Priority:
P1

Title:
Add Grad-CAM error review panels

Body:
Generate Grad-CAM overlays for true positives, true negatives, false positives, false negatives, and high-confidence errors. Add caveats about interpretability limitations.

Labels:
explainability, clinical-ai, P1

Priority:
P1

Title:
Add README reviewer quickstart and research summary

Body:
Restructure README to show the research question, data, method, reproducibility commands, evaluation table, Grad-CAM examples, limitations, and safe-use statement within the first screen.

Labels:
documentation, research, P2

Priority:
P2

Title:
Scaffold Django REST clinical platform backend

Body:
Add a `backend/` Django project with Django REST framework, environment-based settings, health endpoint, app structure, and tests. Keep the existing `src/` ML code as the inference/research engine and call it from DRF services rather than duplicating ML logic in views.

Labels:
backend, django, platform, P1

Priority:
P1

Title:
Add PostgreSQL-backed prediction and case records

Body:
Create Django models for cases and predictions. Persist model version, probabilities, threshold, decision, inference time, Grad-CAM path, and metadata JSON for each prediction. Do not store patient identifiers. Add migrations and API tests.

Labels:
database, postgres, clinical-platform, P1

Priority:
P1

Title:
Add model registry and active model governance

Body:
Create a model registry table with checkpoint path, class mapping, split ID, evaluation report path, calibration status, selected threshold, active flag, and timestamps. Require an active model version before predictions can run.

Labels:
model-registry, governance, mlops, P1

Priority:
P1

Title:
Add audit logging for clinical AI workflow events

Body:
Log prediction creation, case review, reviewer decisions, threshold changes, model activation, failed inference attempts, and authentication-sensitive events. Include actor, timestamp, action, object type, object ID, and metadata.

Labels:
audit, clinical-safety, responsible-ai, P1

Priority:
P1

Title:
Add DRF prediction API backed by `src.inference`

Body:
Implement `POST /api/predictions/` to accept an image and optional threshold, call the shared safe inference contract, persist the prediction, and return class probabilities, decision, model metadata, Grad-CAM path, and warnings. Add tests for valid images, invalid images, missing active model, and class mapping.

Labels:
api, inference, django, P1

Priority:
P1

Title:
Add Docker Compose development stack with PostgreSQL

Body:
Add `docker-compose.yml` with Django web and PostgreSQL services, environment variables, health checks, and a local development workflow. Ensure full RSNA data and generated outputs are not copied into containers by default.

Labels:
docker, postgres, devops, P2

Priority:
P2

## 17. Final Roadmap

### Day 1: Correctness and research trust

- Fix class-index mapping in `app/app.py`, notebooks, docs, and tests.
- Remove or hide hard-coded dashboard metrics.
- Replace random-weight fallback with explicit model-unavailable behavior.
- Add class mapping metadata to checkpoints or a sidecar JSON.
- Refactor destructive tests to use `tmp_path`.

Expected result:
- The app no longer risks inverted clinical labels.
- The repository no longer presents unsupported metrics as real model evidence.

### Day 2: Reproducible experimental backbone

- Add patient-level split generation and leakage checks.
- Add `src/evaluate.py` and `src/metrics.py`.
- Generate a real evaluation report from one checkpoint and one split.
- Add tests for split integrity, metrics correctness, inference contract, and invalid images.

Expected result:
- A reviewer can reproduce the main metrics from code and inspect the split design.

### Day 3: Research presentation and responsible AI maturity

- Add `docs/data-card-rsna.md`, `docs/model-card.md`, and `docs/research-protocol.md`.
- Update README with a reviewer quickstart, research abstract, evaluation command, real metrics table, limitations, and safe-use framing.
- Convert bias/robustness docs to distinguish real test-set results from synthetic demos.
- Add Grad-CAM panels for TP/TN/FP/FN if real evaluation predictions are available.

Expected result:
- The project reads as a focused clinical ML research prototype with reproducible evidence, not just a working app.

### Production platform extension: after the 3-day research hardening

Do this only after the ML core has safe class mapping, reproducible evaluation, and a tested inference contract.

1. Scaffold Django/DRF backend.
   - Add `backend/`, project settings, health endpoint, environment configuration, and pytest/Django test setup.

2. Add PostgreSQL models and migrations.
   - Cases, predictions, model registry, reviewer notes, and audit events.

3. Wire `src.inference` into DRF.
   - `POST /api/predictions/` should call the shared ML contract and persist the result.

4. Add reviewer workflow.
   - Case queue, case detail, Grad-CAM panel, prediction metadata, reviewer decision, notes, and audit trail.

5. Add Docker Compose and CI checks.
   - Web + Postgres services, Django checks, migration checks, API tests, inference smoke tests, and health checks.

Expected result:
- PneumoDetect reads as a production-style clinical AI platform prototype with ML governance, API traceability, database-backed prediction records, and auditability, while still being honest that it is not clinically validated.
