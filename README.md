# Face-mask image classifier

This project trains a small convolutional neural network to classify a **cropped face image** as `with_mask` or `without_mask`. It discovers labels from the image folders instead of relying on fixed counts. The supplied dataset is left unchanged.

> **Limitations:** This is a learning project, not a medical, workplace-safety, or access-control system. It classifies the image it is given; it does not determine whether a mask is worn correctly, detect all faces, or guarantee reliable results in new lighting, camera, or demographic conditions. The optional webcam mode uses a basic face detector and can miss faces.

## Dataset layout

Run commands from this project directory. The expected layout is:

```text
Dataset/
└── data/
    ├── with_mask/
    └── without_mask/
```

Readable JPG, JPEG, PNG, BMP, and WebP files are used. Unreadable image files are skipped with a warning; missing or empty class folders produce a clear error.

## Setup

Use Python 3.10–3.12 in a virtual environment. The lightweight camera demo can run face detection without TensorFlow or trained weights. TensorFlow is needed to train the classifier or classify detected faces; dataset utilities and tests do not require TensorFlow.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a lighter install that supports the web UI and camera face boxes (but not model training or mask classification), use `requirements-live-demo.txt` instead.

## Presentable web demo

The Streamlit app opens with live camera face detection, a per-frame face count, anonymous face numbers, bounding boxes, and box coordinates. If a trained model and TensorFlow are available, each face also gets a `with_mask` or `without_mask` estimate and score. Scores below 80% top-class score are shown as **uncertain**, including the previous 65% example; higher scores are still uncalibrated model outputs, not reliability guarantees. Without trained weights the camera still detects faces and labels them as “detected”; no class result is fabricated. Face numbers are not identities and are not tracked across frames. The dataset has no incorrect-fit class, so this system cannot determine whether a mask is worn properly. Camera frames are processed in memory and not saved by the app. In a remote deployment, the browser sends its camera stream to the app server, so configure transport and privacy accordingly.

The current mapping is explicitly `0 = without_mask` and `1 = with_mask`; inference uses a single sigmoid output whose value is the `with_mask` score. The current pipeline uses RGB input resized to the model's configured square size and scales pixel values inside the model. Old notebook models with two sigmoid outputs and sparse categorical loss are incompatible with this binary training setup; they are rejected rather than silently interpreted. Retrain and use the matching `.keras` file and `metadata.json`:

```powershell
python -m facemask.train
python -m facemask.evaluate
```

Inspect test accuracy and the confusion matrix before presenting predictions. A false positive can still occur because the learned model may generalize poorly to a particular face, crop, lighting, or camera; the 80% display rule only marks borderline scores as uncertain and does not fix or calibrate the model.

Start the live face-detection demo from the project directory:

```powershell
python -m pip install -r requirements-live-demo.txt
python -m streamlit run app.py
``'

For mask classification, install the full requirements and train first, then launch or refresh the app:

```powershell
python -m pip install -r requirements.txt
python -m facemask.train
python -m streamlit run app.py
```

The browser opens locally. The app also includes image upload, prediction scores, a caution for uncertain results, and saved held-out evaluation metrics when available. Uploads are limited to 10 MB. Allow camera permission; if the preview remains blank, check browser permissions and whether another app is using the camera. Remote deployments may require WebRTC/TURN network configuration. The camera detector uses OpenCV's bundled Haar cascade, so it can miss faces. The separate CLI webcam preview is also available with `python -m facemask.predict --webcam`.

## Deploy to Railway

The repository includes a Railway Dockerfile deployment (`Dockerfile`, `railway.toml`) and a production runtime manifest (`requirements-railway.txt`). Railway builds the app image, uses Streamlit's `/_stcore/health` health endpoint, and the container binds Streamlit to `0.0.0.0:$PORT` (falling back to port 8501 for local Docker). The dataset, tests, and generated model files are excluded from the image. No deployment, account access, or credentials are required to build locally.

1. Push this project to a GitHub repository and create a Railway project from that repository. Railway will detect `railway.toml` and build with the included Dockerfile.
2. Deploy once to start with the live face-box UI. The service works without model weights, but mask classification and image prediction remain unavailable until the trained `.keras` model and `metadata.json` are supplied.
3. To enable classification, train using the documented local workflow. Store both generated files in a Railway Volume mounted at `/app/artifacts/models` (or set `FACEMASK_MODEL_PATH` and optionally `FACEMASK_METADATA_PATH` to their actual mounted paths). Keep the volume separate from source control; the app defaults to `/app/artifacts/models/face_mask_detector.keras` and its sibling `metadata.json`. Use a trusted private transfer method to populate the volume; do not put weights, signed download URLs, or credentials in Git. Restart/redeploy the service after populating the volume so the model is loaded.
4. Open the Railway HTTPS domain and grant camera permission. HTTPS is required by browsers for camera access outside localhost. The app configures a public STUN server by default (`WEBRTC_STUN_URL`); STUN can help discover network routes but does not relay video. Some client/server network combinations will block direct WebRTC connectivity. For those, configure a TURN relay and set `WEBRTC_TURN_URL`, `WEBRTC_TURN_USERNAME`, and `WEBRTC_TURN_PASSWORD` as Railway service variables. TURN credentials should be short-lived/restricted where supported and kept out of source control. Without a reachable TURN relay, live video may fail even when the Streamlit page itself loads.

The camera stream is sent from the visitor's browser to the Railway service for processing, so consider bandwidth, privacy disclosure, and service resource limits before sharing a public URL. Camera frames and uploads are not persisted by this application. The hosted Haar-cascade detector is approximate and can miss faces.

## Train, evaluate, and predict

Train uses reproducible, stratified 70/10/20 train/validation/test splits, a compact CNN, early stopping, and a binary sigmoid output with binary cross-entropy loss. Images are decoded and resized in batches so the full dataset does not need to be loaded into RAM.

```powershell
python -m facemask.train
```

Useful options include `--epochs`, `--batch-size`, `--image-size`, `--seed`, `--dataset-dir`, and `--models-dir`. For example:

```powershell
python -m facemask.train --epochs 10 --batch-size 16 --seed 123
```

The trained model and its image-size/label metadata are saved under `artifacts/models/`; they are generated files and are excluded from version control.

Evaluate the saved model on the same deterministic held-out test split:

```powershell
python -m facemask.evaluate
```

Classify a single face image:

```powershell
python -m facemask.predict --image path\to\face.jpg
```

Optional webcam preview (requires a working camera and a graphical desktop):

```powershell
python -m pip install -r requirements-webcam.txt
python -m facemask.predict --webcam
```

Press `q` in the preview window to stop. If the camera cannot be opened, the program prints a troubleshooting error. Webcam estimates are made only on faces found by OpenCV's built-in Haar cascade.

## Notebook

Open `facemask_detection.ipynb` in Jupyter from this project directory. It uses the same package functions as the command line and includes discovery, a sample image, stratified splitting, training, test evaluation, and model export. Training the notebook requires the same TensorFlow dependencies and may take a while.

## Tests

The lightweight tests cover folder-based labels, corrupt-image handling, reproducible stratified splits, and missing data:

```powershell
python -m unittest discover -s tests -v
```

## Ideas to make it smarter

- Add a third class such as `mask_worn_incorrectly`, but first curate and label enough diverse examples for that class.
- Use transfer learning (for example, MobileNetV2) and compare it against this small baseline using the held-out test set.
- Add data augmentation, class-balanced sampling, and learning-rate scheduling; use validation results to tune them without touching the test set.
- Report precision, recall, F1, and a confusion matrix, and test on images from different cameras and environments. Consider confidence thresholds and an “uncertain” result instead of forcing a label.
- Improve face localization and allow multiple faces per image. Keep the distinction between face detection (finding a face) and mask classification (classifying a crop) explicit.
- Add batch-image processing and improve live face localization, while avoiding storage or collection of webcam frames unless users explicitly consent.
