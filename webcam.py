"""
Real-time emotion recognition from a webcam or a video file.

    python webcam.py                      # default webcam
    python webcam.py --camera 1           # another camera
    python webcam.py --video clip.mp4     # a video file
    python webcam.py --video clip.mp4 --save out.mp4   # also save the annotated video

Press Q (or Esc) in the window to quit.
Based on emotions.py from https://github.com/petercunha/Emotion (MIT licence).
"""
import argparse
from collections import Counter, defaultdict, deque

import cv2

from emotion import EmotionDetector, annotate

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--camera', type=int, default=0, help='webcam index (default 0)')
parser.add_argument('--video', help='video file to use instead of the webcam')
parser.add_argument('--save', help='save the annotated video to this .mp4 file')
parser.add_argument('--smooth', type=int, default=10,
                    help='show the most common emotion over this many frames, to reduce flicker (default 10; 1 = off)')
args = parser.parse_args()

detector = EmotionDetector()
cap = cv2.VideoCapture(args.video if args.video else args.camera)  # opened once (the original opened the webcam twice)
if not cap.isOpened():
    raise SystemExit('Could not open ' + (args.video or f'camera {args.camera}'))

writer = None
history = defaultdict(lambda: deque(maxlen=max(1, args.smooth)))  # per-face-position label history

while True:
    ok, frame = cap.read()
    if not ok:  # end of video or camera error (the original crashed here)
        break

    results = detector.analyze(frame)
    for r in results:
        # smooth labels per rough face position so they don't flicker between frames
        x, y, w, h = r.box
        key = (x // 80, y // 80)
        history[key].append(r.emotion)
        r.emotion = Counter(history[key]).most_common(1)[0][0]
        r.confidence = r.probabilities[r.emotion]

    shown = annotate(frame, results)
    cv2.imshow('Emotion recognition (press Q to quit)', shown)

    if args.save:
        if writer is None:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*'mp4v'), fps, (shown.shape[1], shown.shape[0]))
        writer.write(shown)

    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break

cap.release()
if writer is not None:
    writer.release()
cv2.destroyAllWindows()
