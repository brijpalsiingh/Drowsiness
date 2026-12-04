DUPLICATE CLEANING UPDATE (supersedes earlier duplicate-handling instructions)
============================================================================
Replace all seven Python files in this ZIP, retaining config.py, alert_engine.py,
eye_geometry.py, download_model.py, existing datasets and models. If already
using the Class Fix ZIP, only main.py and dataset_tools.py have changed.
Conflicting exact-byte duplicate groups are entirely excluded, not deleted.
Consistent duplicates retain one representative. In publisher mode, duplicates
across partitions are entirely excluded; no test image is moved into training.
The filtered test subset must be disclosed. The CSV audit in outputs lists every
member of each duplicate group, its metadata, action and reason. Open Cleaning
Reports opens this folder. If cleaning leaves insufficient classes or subjects,
preparation fails and any written audit remains available. Re-encoded or near
duplicate images are not detected. Folder picker suggests the parent for class
or split folder selections and requests confirmation. Original files unchanged.
Prepare new manifests and retrain before evaluation. Tested synthetic grouped
and publisher duplicate handling, missing classes after cleaning, CSV audit,
and Python compilation. Actual Kaggle files, Windows and webcam not tested.

LATEST FIX: AWAKE / SLEEPY CLASS CONSISTENCY
===========================================
Replace all seven Python files in this archive together. eye_labels.py is NEW.
Keep your original config.py and alert_engine.py and datasets.
All four model/data modules now use a shared fixed class mapping, ignoring any
legacy config.CLASSES value (including Processed/Unprocessed). For clarity you
may also set config.CLASSES = ["Closed", "Open"], but the updated modules do
not require it. Do not reverse the order. Awake/Sleepy are UI labels; existing
compatible Closed/Open checkpoint metadata remains valid. Checkpoints trained
with Processed/Unprocessed are incompatible; retrain, do not relabel weights.
Restart Spyder or launch python main.py in a new terminal. Clear Sources, select
the dataset parent containing train and test, choose Publisher train/test if
subject IDs are absent, and prepare fresh manifests. Each split needs both
classes. Do not move test images to training merely to pass validation.
Google pretrained mode still works without a dataset or custom checkpoint.
This revision was tested with temporary synthetic datasets and an intentionally
incorrect legacy config.CLASSES. Physical webcam and Windows not tested.

PREVIOUS REVISION NOTES (older file counts/instructions superseded above)
ASSIGNMENT 3 — DRIVER ALERTNESS MONITORING UPDATE
================================================

Installation (Windows)
1. Close the existing application and back up the project directory.
2. Extract this archive. Copy the five Python files into the existing project
   directory, replacing files of the same names. Do not delete config.py,
   alert_engine.py, resnet_model.py, eye_geometry.py, download_model.py,
   existing model files or your datasets.
3. Use your existing Python environment; launch with python main.py (or run
   main.py in your existing IDE). No new third-party packages are required.
4. Re-prepare the dataset and retrain models to record split provenance.

Label update
- Awake = open-eye image; Sleepy = closed-eye image. These are proxy labels,
  not a clinical or behavioral determination of wakefulness. Live Sleepy is
  displayed only after continuous closure reaches the configured warning time.
- New captures use Awake/Sleepy folders; old Open/Closed folders are accepted.
  Internal model classes, manifest labels, checkpoint format and alert engine
  inputs remain Closed/Open. Existing compatible checkpoints still work.
- Evaluation displays proxy labels on the confusion matrix and includes both
  eye-state and display labels in CSV/JSON outputs.

Live Monitoring
- Start the camera. In the right-side Capture Training Images panel enter an
  actual consenting participant ID and a session ID. Confirm consent.
- Capture AWAKE / SLEEPY buttons save both eyes with a manual label. Three-second
  countdown is enabled by default; A/S shortcuts work outside text fields.
- Check the last captured eye previews and undo an incorrect capture if needed.
- Counts show all stored captures, not just the current participant. Undo affects
  only the most recent capture in this application session.
- Use different participants and varied conditions; do not save near-duplicates.
- No trained model is needed to collect images. Stationary testing only.

Dataset
- Select a common dataset parent, not just one class. Both classes must be
  present in train, validation and test. Processed and Unprocessed are containers,
  not labels. Select one version of the data, not both copies.
- Subject-independent (default): original MRL filenames or
  <subject>/<session>/<Awake|Sleepy> (Open/Closed aliases)/<file>. Requires at least six distinct
  participants, and both classes in every split. Grouped mode rebuilds any
  original train/test partition; report that fact if used.
- Publisher train/test: select the parent containing train/Awake, train/Sleepy,
  test/Awake, test/Sleepy (optional val/Awake, val/Sleepy); Open/Closed also accepted. Preserves original
  test and creates validation from training if needed. Unknown subject identity
  means subject independence cannot be claimed; image-level validation is used
  when all training IDs are unknown. Known subject overlap is rejected.
- Unpartitioned webcam captures cannot be mixed directly into publisher mode.
  For combining captured data with a public dataset, use original subject IDs
  and grouped mode. Do not invent IDs or use test images to fill missing training
  labels. Empty/unlabeled sources are skipped with warnings; corrupt images and
  conflicting exact duplicates are reported. Exact-byte duplicate checking is
  not a near-duplicate or re-encoded-image detector.
- For your current open-only training folder, collect genuine closed-eye
  training examples or obtain a complete dataset before training.

Training and Evaluation
- Prepare once, then train frozen and finetune on the same manifests. Do not
  change the seed or source between comparisons. Select each model in Evaluation
  and click Evaluate Selected Model. Both rows populate with measured metrics.
- Model Management discovers .pt files in the existing MODELS folder and lets
  you import compatible trusted project checkpoints. Select detection method in Live Monitoring.
- New checkpoints store a manifest fingerprint. Evaluation rejects mismatched
  manifests. Legacy checkpoints are allowed only as exploratory evaluations after
  confirmation; retrain for verified manifest provenance. The fingerprint covers
  manifest CSV contents, not changes to image bytes after preparation.
- Comparison metrics are displayed during the current GUI session; evaluation
  reports are persisted in outputs. Use validation to choose a model rather than
  repeatedly tuning on the test set.

Verification performed in the preceding update (not repeated in full for this label revision)
- Python compilation of all five changed files.
- Synthetic dataset checks: direct class folder, missing source, grouped splits,
  preserved publisher test, missing class, exact duplicate across partitions.
- Tkinter smoke test using virtual display and simulated fresh eye crops.
- Actual CPU ResNet18 frozen and fine-tuned one-epoch smoke tests with synthetic
  images and randomly initialized weights (pretrained=False), evaluation and
  rejection of mismatched manifest. These are functional checks, not meaningful
  model performance results.
- Real webcam, Windows GUI, actual dataset, pretrained weight download and
  real-world classification accuracy were not tested. config.py and
  alert_engine.py were not provided; temporary test stubs were used only for
  testing and are NOT included. Retain the originals from your project.

AI assistance: acknowledge this code revision and review the implementation in
accordance with your course requirements. This is an educational prototype, not
an independently validated driver safety device.

Awake/Sleepy revision verification
- Compiled all Python modules; tested mixed legacy and new class folders,
  direct class selection, grouped preparation and unchanged manifest labels.
- Tkinter virtual-display smoke test with simulated eye crops: both capture
  buttons, new folders, counters, Awake/brief closure/Sleepy/Uncertain states.
- Evaluation label changes syntax-checked only. No real webcam, model retraining
  or actual Windows dataset test performed for this revision.


THREADING PATCH
Replace all five Python files in this ZIP (or only main.py, train_model.py and evaluate_model.py if already on the Awake/Sleepy update). Keep config.py and alert_engine.py unchanged. Restart the Spyder kernel before use; preferably run python main.py from a fresh terminal. The GUI waits for active workers to finish before destroying Tk. Worker targets no longer retain GUI objects; plot rendering uses Agg directly. Tested three repeated launch/close cycles with simulated background work, plus synthetic frozen/fine-tuned training and evaluation in Linux. Windows/Spyder and a physical webcam have not been tested. The Google blendshape mode is now added in the following revision.

GOOGLE PRETRAINED MODE
======================
- In Live Monitoring choose Google Pretrained — Blendshape (default), MediaPipe
  — EAR, or ResNet18 — Transfer Learning. Stop the camera before switching.
- Google uses the existing official face_landmarker.task bundle, with
  output_face_blendshapes enabled. If missing, run python download_model.py.
  No API key, cloud service, custom training or ResNet checkpoint is needed.
- The eyeBlinkLeft / eyeBlinkRight coefficients are mapped to screen-relative
  eyes. Both scores must meet the adjustable threshold (default 0.50) for a
  closed-eye observation; mixed or missing scores are treated as Uncertain.
  The existing alert engine applies the continuous closure warning time
  (default 1.5 s). These defaults are experimental, not validated thresholds.
- ResNet mode requires selecting a compatible checkpoint in Evaluation first.
  Dataset/Training/Evaluation remain intact. Evaluation tab measures ResNet18
  only; Google/EAR performance would require separately labeled full-face
  video or image tests.
- Official API reference: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python
- This revision: all five modules compiled; mock camera/MediaPipe worker tests
  for Google and EAR, score mapping, missing/mixed scores, checkpoint guard,
  Tkinter default mode/display/close tests passed on Linux virtual display.
  MediaPipe itself is not installed in the test environment, so real model
  inference, actual alert_engine.py, physical webcam and Windows/Spyder were
  not tested in this revision. The previous threading patch is retained.
