"""
Core facial emotion recognition: find faces with OpenCV, classify each face's emotion with a small CNN.

The CNN (mini-Xception, ~58k parameters) was trained on the FER-2013 dataset by Octavio Arriaga et al.
(https://github.com/oarriaga/face_classification, MIT licence). It is run here through ONNX Runtime,
so TensorFlow is not needed. See scripts/convert_to_onnx.py for how the original Keras model was converted.
"""
import os
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# BGR colours used to draw each emotion
COLORS = {
    'angry': (60, 60, 230), 'disgust': (60, 140, 60), 'fear': (170, 80, 170), 'happy': (40, 200, 240),
    'sad': (220, 120, 40), 'surprise': (230, 200, 40), 'neutral': (180, 180, 180),
}

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'emotion_model.onnx')
CASCADE_PATH = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')

# Extra margin around the detected face box before classifying (same as the original project)
FACE_MARGIN = (20, 40)  # (x, y) pixels


@dataclass
class FaceResult:
    box: tuple            # (x, y, w, h) in image pixels
    emotion: str          # most likely emotion
    confidence: float     # probability of that emotion
    probabilities: dict   # emotion -> probability


class EmotionDetector:
    def __init__(self, model_path=MODEL_PATH, cascade_path=CASCADE_PATH):
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = tuple(self.session.get_inputs()[0].shape[1:3])  # (64, 64)
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError('Could not load face detector: ' + cascade_path)

    def detect_faces(self, gray, min_neighbors=5, min_size=30):
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=min_neighbors,
                                                   minSize=(min_size, min_size), flags=cv2.CASCADE_SCALE_IMAGE)
        return [tuple(int(v) for v in f) for f in faces]

    def _face_input(self, gray, box):
        x, y, w, h = box
        mx, my = FACE_MARGIN
        img_h, img_w = gray.shape
        # clamp the enlarged box to the image (the original code silently skipped faces near the edge)
        x1, y1 = max(x - mx, 0), max(y - my, 0)
        x2, y2 = min(x + w + mx, img_w), min(y + h + my, img_h)
        face = cv2.resize(gray[y1:y2, x1:x2], self.input_size[::-1])
        face = face.astype('float32') / 255.0
        face = (face - 0.5) * 2.0  # scale to [-1, 1], as the model was trained
        return face[..., np.newaxis]

    def classify(self, gray, boxes):
        if not boxes:
            return []
        batch = np.stack([self._face_input(gray, b) for b in boxes])
        probs = self.session.run(None, {self.input_name: batch})[0]
        results = []
        for box, p in zip(boxes, probs):
            i = int(np.argmax(p))
            results.append(FaceResult(box, EMOTIONS[i], float(p[i]), {e: float(v) for e, v in zip(EMOTIONS, p)}))
        return results

    def analyze(self, image_bgr, min_neighbors=5, min_size=30):
        """Detect every face in a BGR image and classify its emotion."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return self.classify(gray, self.detect_faces(gray, min_neighbors, min_size))


def annotate(image_bgr, results, show_confidence=True):
    """Return a copy of the image with a labelled box around each face."""
    out = image_bgr.copy()
    scale = max(out.shape[:2]) / 800  # keep labels readable on large and small images
    thickness = max(2, int(round(2 * scale)))
    font_scale = max(0.5, 0.7 * scale)
    for n, r in enumerate(results, start=1):
        x, y, w, h = r.box
        color = COLORS[r.emotion]
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        label = f'{n}: {r.emotion}' + (f' {r.confidence:.0%}' if show_confidence else '')
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = y - 8 if y - th - 12 > 0 else y + h + th + 8
        tx = max(0, min(x, out.shape[1] - tw - 6))  # keep the label inside the image
        cv2.rectangle(out, (tx, ty - th - 6), (tx + tw + 6, ty + base - 2), color, -1)
        cv2.putText(out, label, (tx + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), thickness, cv2.LINE_AA)
    return out
