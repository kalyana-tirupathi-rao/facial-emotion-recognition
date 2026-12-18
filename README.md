# Facial Emotion Recognition

Detect faces in a photo, webcam stream or video and label each one with one of seven emotions:
😠 angry · 🤢 disgust · 😨 fear · 😄 happy · 😢 sad · 😲 surprise · 😐 neutral.

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://facials-emotion-recognition.streamlit.app/)

**▶ Live demo: [facials-emotion-recognition.streamlit.app](https://facials-emotion-recognition.streamlit.app/)**. Upload a photo or take one with your camera.

## How it works
1. **Face detection:** OpenCV's Haar-cascade detector finds each face in the image.
2. **Pre-processing:** each face is cropped with a margin, converted to grayscale, resized to 64×64 and scaled to [-1, 1].
3. **Emotion classification:** a small convolutional neural network (**mini-Xception**, ~58k parameters)
   outputs a probability for each of the seven emotions.
4. **Display:** each face gets a coloured box and label; the web app also shows every emotion's probability.

The CNN was trained on **FER-2013** (about 35,000 grayscale 48×48 face images). Its authors report
**66% test accuracy**, close to the estimated human accuracy on this dataset (~65%).

## What I did
This project started from [petercunha/Emotion](https://github.com/petercunha/Emotion), which uses the
pretrained model from [oarriaga/face_classification](https://github.com/oarriaga/face_classification). My work:

- **Modernised the code** so it runs on current Python and libraries, and rewrote it as a small reusable module (`emotion.py`).
- **Converted the Keras model to ONNX** (`scripts/convert_to_onnx.py`). It runs with the lightweight ONNX Runtime
  instead of TensorFlow (about 236 KB instead of a ~500 MB framework). I verified it gives the same predictions as
  the original model: the same emotion for every one of 327 faces in a test video, and outputs within 0.000002.
- **Fixed bugs** in the original script:
  - the webcam was opened twice;
  - it crashed at the end of a video or on a camera error;
  - faces near the image edge were silently skipped.
- **Built a web demo** (`app.py`, Streamlit): upload or take a photo, see every face labelled, with
  per-emotion probability charts and adjustable detection settings.
- **Improved the real-time script** (`webcam.py`): command-line options for camera or video file,
  saving the annotated video, and label smoothing to reduce flicker.

## Limitations
- **Accuracy is moderate (~66%).** Expect mistakes on subtle expressions. For example, in testing, a smiling child was
  labelled *sad* (46% confidence). *Disgust* and *fear* are the hardest classes, because FER-2013 has few examples of them.
- The Haar-cascade detector works best on **clear, front-facing faces**. It struggles with side views, strong shadows or partly hidden faces.
- FER-2013 is not balanced across ages, ethnicities and lighting conditions, so accuracy can vary between groups of people.
  This is a learning project, not a tool for making decisions about people.

## Project files

| File | What it is |
|---|---|
| `app.py` | Web demo: upload or take a photo |
| `webcam.py` | Real-time recognition from a webcam or video file |
| `emotion.py` | Core code: face detection, pre-processing, classification, drawing |
| `models/emotion_model.onnx` | The model used by the app (ONNX) |
| `models/emotion_model.hdf5` | The original Keras model |
| `scripts/convert_to_onnx.py` | Converts the Keras model to ONNX and checks the outputs match |

## How to run

```bash
# Web demo
pip install -r requirements.txt
streamlit run app.py

# Real-time webcam (needs OpenCV with window support; use a fresh environment)
pip install -r requirements-local.txt
python webcam.py                         # webcam (press Q to quit)
python webcam.py --video my_clip.mp4     # or a video file
python webcam.py --video my_clip.mp4 --save labelled.mp4
```

## Credits and licence
- Emotion model and CNN architecture: Octavio Arriaga, Paul G. Plöger and Matias Valdenegro,
  [*Real-time Convolutional Neural Networks for Emotion and Gender Classification*](https://github.com/oarriaga/face_classification),
  MIT licence.
- Original real-time application: [Peter Cunha](https://github.com/petercunha/Emotion), MIT licence.
- Training data: [FER-2013](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge).

Released under the MIT licence; see [LICENSE](LICENSE).
