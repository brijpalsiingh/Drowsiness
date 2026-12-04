# Assignment 3 — Driver Drowsiness Detection
**CPSC/COSC-4117EL | Installation, Execution and User Guide**

## 1. Project purpose

The application monitors a person's eyes through webcam and identifies eye closure. It uses MediaPipe to locate the eyes, supports geometric and learned eye-state classification, and provides visual and audible warnings. The GUI also supports collecting images, preparing datasets, training models and evaluating their performance.

## 2. Python files and their responsibilities

| Python file | Purpose | When it is used |
|---|---|---|
| `main.py` | Main application entry point. Creates the Tkinter GUI, handles button events, starts background workers, displays results and triggers warning sounds. | Run to launch the application. |
| `download_model.py` | Downloads Google's official MediaPipe Face Landmarker `.task` model. | Run once during setup, if the model is missing. |
| `config.py` | Defines shared paths and constants, including model, dataset manifest, captured image and output locations. | Imported automatically. |
| `camera_pipeline.py` | Captures webcam frames using OpenCV, runs facial landmark detection, extracts eye images, classifies eye state and passes results to the GUI. | Live Monitoring. |
| `eye_geometry.py` | Calculates eye landmarks, eye crops and Eye Aspect Ratio (EAR). | Live Monitoring and image capture. |
| `alert_engine.py` | Tracks continuous eye closure, determines caution/warning/recovery states and controls when a new warning event can occur. | Live Monitoring. |
| `dataset_tools.py` | Reads labeled images, validates and cleans dataset entries, prepares train/validation/test manifests and provides image loading for model training. | Dataset, Training and Evaluation. |
| `resnet_model.py` | Creates the ImageNet-pretrained ResNet18, replaces its classification head, applies image transforms and loads trained checkpoints. | Training, Evaluation and ResNet18 live inference. |
| `train_model.py` | Trains ResNet18 in frozen or fine-tuned mode, calculates training/validation metrics and saves the best validation checkpoint and learning curves. | Training. |
| `evaluate_model.py` | Evaluates trained models on held-out test images, computes accuracy, class metrics and a confusion matrix, and exports results. | Evaluation. |

The optional YOLO update adds YOLO11n classification support to the application. Its exact additional module filenames could not be verified from the archived ZIP; use the Python files supplied together in that update. Do not mix individual scripts from different releases.

**Execution rule:** Normally only `download_model.py` and `main.py` are executed directly. The GUI invokes the other modules as needed.

## 3. Installation and initial setup (Windows)

Requirements: a compatible 64-bit Python installation (Python 3.11 is a suggested starting point), webcam, working speakers, adequate disk space, and internet access for initial dependency and model downloads. CPU execution is supported; CUDA is optional when supported by the installed PyTorch build and hardware.

1. Extract the complete application into one folder. If using the YOLO bonus update, apply all its replacement files together to the existing project. Keep the dataset and trained models backed up.
2. Open Command Prompt in the project folder (the folder containing `main.py`).
3. Create an isolated Python environment and install dependencies:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use the supplied `requirements.txt` if present. If it is missing, the following is an unpinned fallback for the documented core libraries; use the package versions supplied with your release when available:

```bat
python -m pip install torch torchvision mediapipe opencv-python pillow numpy scikit-learn matplotlib
```

For the optional YOLO bonus update, also install:

```bat
python -m pip install "ultralytics>=8.3,<9"
```

4. Download the facial landmark model, then open the application:

```bat
python download_model.py
python main.py
```

The download script uses Google's official Face Landmarker model. Once installed, the baseline camera processing runs locally without a Google API key. ResNet18 ImageNet weights and optional YOLO pretrained weights may download on first use. No need to repeat the setup every time.

For subsequent sessions, open the same folder, activate the environment and run `python main.py`.

## 4. Recommended execution sequence

```text
Install dependencies and download landmark model
                       |
                  python main.py
                       |
              +--------+--------+
              |                 |
       Live Monitoring       Dataset
       Google / EAR              |
       (no training)       Validate and prepare
                                 |
                       Train / Validation / Test
                                 |
                              Training
                        Frozen / Fine-tune
                          / YOLO (optional)
                                 |
                         Best checkpoint (.pt)
                                 |
                             Evaluation
                           Held-out test set
                                 |
                         Live Monitoring
                         Trained classifier
```

If you already have compatible trained checkpoints, you may skip training and select one for live monitoring. To evaluate an existing model, the matching test manifests and original images must still be available.

## 5. GUI menus and operating instructions

The application has four main tabs. Control wording may differ slightly between releases; the documented workflow is the same.

### 5.1 Tab 1 — Live Monitoring

Purpose: monitor real-time eye status and generate a warning if both eyes remain closed.

| Control / display | Description |
|---|---|
| Camera | Camera index, usually `0` for the built-in webcam. Try `1` for an external camera. |
| Detection method | Select Google/MediaPipe, EAR, ResNet18 or YOLO11n (only with the bonus update). |
| Start Camera / Stop Camera | Start or stop webcam processing. Stop before changing models or running training/evaluation. |
| Warning (s) | Continuous bilateral closure duration needed for a warning. Default: 1.5 seconds. |
| EAR threshold | Eye Aspect Ratio cut-off. Default: 0.20. Used by EAR mode. |
| Sound warning | Enables the audible system warning. |
| Live Webcam | Mirrored camera image, displayed at 640 × 480, with eye tracking overlays as supported. |
| Screen-left / Screen-right eye | Eye crops, per-eye classification and method-specific scores. These refer to positions on the mirrored display. |
| Continuous eye closure | Elapsed time in seconds for the current qualifying closure episode. |
| Observation / alert status | Current eye-state observation and alert state. |
| FPS | Processing frames per second; higher is generally smoother. |

**Detection methods**

| Method | How it works | Training required? |
|---|---|---|
| Google / MediaPipe | Eye-blink blendshape scores; score ≥ 0.50 indicates a closed eye by default. | No project-specific training. |
| EAR | Ratio of vertical to horizontal eye landmark distances; EAR < 0.20 indicates a closed eye by default. | No. |
| ResNet18 | Classifies each eye crop as Open/Awake or Closed/Sleepy. Both predictions must agree and meet the default confidence threshold of 0.80. | Yes, or a compatible checkpoint. |
| YOLO11n — Transfer Learning | Optional image classifier using eye crops, not full-frame object detection. | Yes, or a compatible project checkpoint. |

**How to test:** select Google or EAR for a quick demonstration without training. Start the camera while seated, face the camera, blink normally, then briefly close both eyes beyond the warning threshold. Reopen the eyes to re-arm the warning. Never perform this experiment while driving.

| State | Default condition / meaning |
|---|---|
| Monitoring | Eyes open or qualifying eye closure shorter than 0.5 seconds. |
| Caution | Continuous closure from 0.5 seconds up to the warning threshold. |
| Warning | Both eyes remain closed for at least 1.5 seconds by default. GUI warning appears and one system sound is played per closure episode if enabled. |
| Recovery | After a warning, 0.3 seconds of continuous open eyes re-arms the alarm. |
| Uncertain / tracking unavailable | Face or eye tracking is lost, or the predictions disagree / are insufficiently confident. Closure timer resets; this is not proof of alertness. |

The sound comes from the computer's speakers or selected system audio output, not from a vehicle or an external alarm device. It is a local system warning sound, not a continuous siren.

### 5.2 Tab 2 — Dataset

Purpose: select, collect, validate and partition labeled eye images.

| Control | Description |
|---|---|
| Add Dataset Folder | Select the extracted dataset root folder. |
| Add Captured Images | Include manually collected webcam images. |
| Clear Sources | Clears the list of selected sources; does not mean deleting original images. |
| Subject ID | Stable participant identifier; use the same ID across that participant's sessions. |
| Session ID | Identifies a recording session. |
| Verified label | Manually select Awake/Open or Sleepy/Closed based on the actual eye state. |
| Capture Both Eyes | Saves the current two eye crops under the manually selected label. Webcam must be running and both crops available. |
| Split mode | Subject-independent is recommended; publisher mode preserves provided test partition where supported. |
| Random seed | Default `42`; helps reproduce the split. |
| Validate and Prepare Train / Val / Test | Checks image data, excludes exact duplicates according to metadata, and creates dataset manifests. |
| Dataset summary | Displays image counts, class distribution, subject/split details and validation warnings as available. |

Extract the external MRL eye dataset before selecting it; do not select the compressed ZIP file. The updated project supports Awake/Sleepy folder labels and original MRL filename metadata. For collected images, retain genuine participant and session information. An example folder convention is `dataset/subject01/session01/Open/image01.jpg` (or the corresponding Closed folder). Obtain consent before collecting participant images.

Recommended split: approximately 70% training, 15% validation, 15% testing, with each participant assigned to only one partition. At least six distinct participants are needed for subject-independent mode, and both classes must appear in each partition. Publisher mode can be used when supplied partitions must be preserved; subject independence may not be verifiable.

- Training set: learns model weights.
- Validation set: evaluates each completed epoch and selects the best checkpoint.
- Test set: measures final performance on unseen held-out data.

Keep the same manifests for all model comparisons. Do not move or rename the source images after preparation; manifests may contain absolute paths. Duplicate cleaning does not detect every near-duplicate or consecutive video frame.

### 5.3 Tab 3 — Training

Purpose: adapt pretrained image classifiers to the eye-state dataset.

Stop the camera, prepare the dataset, then open Training.

| Setting / control | Description |
|---|---|
| Frozen (`frozen`) | Trains only the ResNet18 final classification layer. Useful baseline with lower training cost. |
| Fine-tune (`finetune`) | Trains the last residual stage (layer4) and final classification layer. |
| YOLO11n Classification (`yolo`) | Optional transfer-learning comparison available in the bonus update. Uses pretrained `yolo11n-cls.pt`. |
| Max epochs | Number of requested training cycles. ResNet18 default: 15. |
| Batch | Number of images processed together. ResNet18 default: 16. |
| Learning rate | Controls the magnitude of parameter updates. ResNet18 default: 0.001. |
| Start Training | Starts training for the selected method (older releases label this Start ResNet18 Training). |
| Stop After Current Batch | Requests a controlled stop for ResNet18; completed checkpoint is retained if available. YOLO stopping behavior may differ. |
| Training Progress | Indicates progress and current status. |
| Accuracy and Loss Curves | Shows training and validation results by completed epoch. |

Recommended experiment: train Frozen first, then Fine-tune using the same manifests, followed by YOLO if required. For a smoke test, try one epoch on a suitable small dataset; do not report this as a full experiment. On a CPU, training can take a long time. Epoch metrics may not appear until training and validation for that epoch have finished. Check the status, activity in Task Manager, and `outputs/events.log` before assuming a hang.

ResNet18 checkpoints:

```text
models/resnet18_frozen_best.pt
models/resnet18_finetune_best.pt
```

The best checkpoint is chosen using validation accuracy rather than test accuracy. It is not necessarily the checkpoint from the last epoch. Back up checkpoints before rerunning the same mode.

### 5.4 Tab 4 — Evaluation

Purpose: assess a trained classifier on the held-out test set and compare model results.

1. Stop the camera and ensure training has completed.
2. Select the desired checkpoint (`Browse .pt` or the model-selection controls in the updated GUI).
3. Click **Evaluate on Held-Out Test Split** (or the corresponding evaluation control in your release).
4. Allow evaluation to finish. Review the comparison table, metrics and confusion matrix.
5. Repeat for each trained model using the same test manifest. Select **Open Outputs Folder** to inspect saved results.

The selected checkpoint may also be used on the next camera start. For live YOLO or ResNet18 operation, select the corresponding method and checkpoint.

## 6. How to interpret the outputs

### 6.1 Training results

| Metric | How to interpret it |
|---|---|
| Training accuracy | Fraction of correctly classified training images. Higher is generally better. |
| Validation accuracy | Fraction of correctly classified validation images. Used for ResNet18 checkpoint selection. |
| Training loss | Error measured on training data; generally should decrease. |
| Validation loss | Error on unseen validation images; decreasing is generally desirable. |
| Best validation epoch | Completed epoch selected for saving the best model. |

When training accuracy keeps increasing but validation accuracy declines or validation loss rises, the model may be overfitting. An example value of `0.963` means 96.3% accuracy, not 0.963%.

### 6.2 Held-out evaluation results

| Metric | Meaning / interpretation |
|---|---|
| Test accuracy | Correct predictions divided by total test images. Does not reveal which class is missed. |
| Sleepy recall (Closed recall) | Of the actual closed-eye images, the fraction detected as closed. High recall means fewer missed closures. |
| Sleepy precision (Closed precision) | Of the images predicted closed, the fraction truly closed. Low precision indicates more incorrect closed-eye predictions. |
| Macro F1 | Average of Open and Closed F1 scores, giving equal weight to both classes. |
| CNN throughput / inference FPS | Model processing speed on test eye images. It is not the same as end-to-end webcam FPS. |
| Live FPS | Full real-time processing speed including camera and landmarks. |
| Training time / model size | Useful for comparing computational cost and deployment requirements, where recorded. |

Sleepy recall is especially important because missing sustained closure can prevent a warning. However, image-level recall does not establish event-level drowsiness detection performance in real driving.

### 6.3 Reading the confusion matrix

Example only — not measured project results:

| Actual \\ Predicted | Awake / Open | Sleepy / Closed |
|---|---:|---:|
| Awake / Open | 95 (correct) | 5 (false closed) |
| Sleepy / Closed | 10 (missed closed) | 90 (correct) |

- Accuracy = (95 + 90) / 200 = 92.5%.
- Sleepy recall = 90 / (90 + 10) = 90.0%.
- Sleepy precision = 90 / (90 + 5) = 94.7%.
- Macro F1 is approximately 92.5% in this example.

Read the actual row and predicted column labels on the saved plot; class order may differ. The off-diagonal cells represent errors. Missed closed eyes are actual Sleepy/Closed predicted Awake/Open.

## 7. Saved files and where to find results

| File / location | Contents |
|---|---|
| `models/resnet18_frozen_best.pt` | Best frozen ResNet18 checkpoint. |
| `models/resnet18_finetune_best.pt` | Best fine-tuned ResNet18 checkpoint. |
| `models/yolo11n_cls_best.pt` | Optional YOLO bonus checkpoint. |
| `train.csv`, `val.csv`, `test.csv` | Image paths, labels and subject/split metadata as supported; stored in the configured manifest directory. |
| `split_metadata.json` | Split configuration, reproducibility and audit information as supported. |
| Duplicate audit CSV | Excluded exact duplicates and reasons, where generated. |
| `outputs/train_<mode>_<timestamp>/history.csv` | Training and validation metrics per epoch. |
| `accuracy.png`, `loss.png` | Learning curves in the ResNet18 training output folder. |
| `training_settings.json` | Training parameters, best validation accuracy and related metadata. |
| `outputs/test_<mode>_<timestamp>/test_metrics.json` | Numerical test results, class metrics and confusion matrix. |
| `predictions.csv` | Per-image actual and predicted labels in the test output folder. |
| `confusion_matrix.png` | Confusion matrix plot in the test output folder. |
| `outputs/events.log` | Timestamped application status, errors and warning events as logged. |

YOLO output subfolder names and individual settings fields may differ. Use the GUI's output folder control to locate the actual run directories. CSV files can be opened in Excel or a text editor; JSON files in a text editor or VS Code; PNG files in an image viewer. `.pt` files are model checkpoints, not human-readable reports.

## 8. Common issues and corrective actions

| Problem | Action |
|---|---|
| `ModuleNotFoundError` | Activate the same environment used to install dependencies; install the missing package using `python -m pip`. |
| Landmark model missing | Run `python download_model.py` from the project folder. |
| Camera unavailable | Close Teams/Zoom, verify Windows camera permissions and try another camera index. |
| No trained checkpoint | Train the model or select a compatible existing `.pt` file. Use Google/EAR without training. |
| Missing manifest or missing class | Prepare the dataset again after checking participant IDs, folder labels and image paths. |
| Manifest signature mismatch | Use the original matching manifests and dataset or retrain on the new split. |
| Test accuracy, Sleepy recall or Macro F1 blank | Training alone does not compute test metrics. Run Evaluation to completion, inspect `test_metrics.json` and `events.log`. Use the metrics-fix release or its successor if GUI display remains blank. |
| Validation values not appearing | Wait for the current epoch's validation to complete; monitor status and CPU usage. |
| No warning sound | Enable Sound warning, check system volume/output device and confirm both eyes remain validly closed beyond the threshold. |
| YOLO option missing | Confirm that the bonus update's files are installed together and Ultralytics is installed in the active environment. |

## 9. Optional YOLO bonus and reporting checklist

For the bonus, install the supplied YOLO update, choose `YOLO11n Classification (yolo)` in Training, train on the same manifests, evaluate and select `YOLO11n — Transfer Learning` for live testing. The design-level comparison is not a substitute for measured results. Report only actual experiments.

Before submission, verify installation, Google/EAR live operation, the two ResNet18 training modes, held-out evaluation, warning/recovery behavior, and (if claimed) the optional YOLO workflow. Include measured accuracy, Sleepy recall and precision, Macro F1, model size, training time and processing speed where available. Keep the report and checkpoint versions consistent. Acknowledge AI-assisted code/documentation in accordance with course requirements.

## 10. Documentation scope

This guide is based on the available Python sources from November 29, the Assignment 3 report dated around December 1, 2026, and the recorded instructions for the evaluation-metrics and YOLO bonus updates. The latest ZIP could not be reopened for direct inspection. Therefore its exact complete file inventory, dependency pins and some updated GUI control labels/output subfolders are not independently verified. No training or webcam tests were executed in preparing this README. The sample metrics are illustrative, not experimental findings.
