# Facial Emotion Recognition Using Deep Learning

A college-project implementation using a CNN trained on FER-2013, OpenCV face detection, and a Flask web application.

## Features
- Train a 7-class CNN using FER-2013 folders
- Upload an image and predict a facial-expression category
- Use a browser webcam for live predictions
- Show confidence scores and a probability chart

**Important:** The output estimates visible facial-expression categories. It does not determine a person's true feelings or mental state. Predictions can be inaccurate and should not be used for consequential decisions.

## 1. Requirements
- Windows 10/11, macOS, or Linux
- Python 3.10–3.12 (64-bit recommended)
- VS Code (optional)
- Webcam for live mode

## 2. Install
Open a terminal in this folder:

### Windows
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:
```bat
.venv\Scripts\activate.bat
```

### macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Download and arrange FER-2013
Download FER-2013 from Kaggle:
https://www.kaggle.com/datasets/msambare/fer2013

Extract the dataset so the folders look like:

```text
dataset/
  train/
    angry/
    disgust/
    fear/
    happy/
    neutral/
    sad/
    surprise/
  test/
    angry/
    disgust/
    fear/
    happy/
    neutral/
    sad/
    surprise/
```

Folder names must be lowercase and spelled exactly as above. Do not put the images directly inside `train` or `test`; each class needs its own folder.

## 4. Train the model
Run:
```bash
python train_model.py
```
Training can take a while. On a CPU it may take significantly longer. When training finishes, the model is saved as `models/emotion_model.keras` and training curves are saved in `outputs/`.

The project does not include a pre-trained model or the FER-2013 images. You must download the dataset and train the model locally before starting the web app.

## 5. Start the website
After successful training:
```bash
python app.py
```
website link  (https://pos-produced-boats-grill.trycloudflare.com)

Open the local address shown in the terminal (normally http://127.0.0.1:5000).

Forwarded address (https://65wtj5jg-5000.inc1.devtunnels.ms/).

Allow camera access in your browser for live mode. The webcam feed is processed locally by the Flask app; frames are not saved by this project.

## 6. Project structure
```text
Facial_Emotion_Recognition/
├── app.py
├── train_model.py
├── predict.py
├── requirements.txt
├── README.md
├── dataset/                 # Add FER-2013 here
├── models/                  # Trained model is saved here
├── outputs/                 # Training graphs and metrics
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── app.js
```

## 7. Troubleshooting
- `ModuleNotFoundError`: activate `.venv` and run `pip install -r requirements.txt`.
- Dataset folder not found: check the `dataset/train` and `dataset/test` paths.
- Model not found: run `python train_model.py` successfully first.
- Camera unavailable: use localhost, allow browser camera permission, and close other apps using the camera.
- TensorFlow installation issue: use 64-bit Python 3.10–3.12 and recreate the virtual environment.

## 8. Academic notes
Report your own measured test accuracy from `outputs/test_metrics.txt`; do not claim an accuracy before training and evaluation. Include limitations such as dataset imbalance, lighting, pose, occlusion, demographic variation, and the fact that facial expression is not a reliable measure of internal emotion.
