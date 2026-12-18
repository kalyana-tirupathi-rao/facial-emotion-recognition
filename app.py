"""
Facial Emotion Recognition: demo app.

Upload a photo or take one with your camera; every face found is labelled with one of seven emotions.

Run:  streamlit run app.py
"""
import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from emotion import EMOTIONS, EmotionDetector, annotate

EMOJI = {'angry': '😠', 'disgust': '🤢', 'fear': '😨', 'happy': '😄', 'sad': '😢', 'surprise': '😲', 'neutral': '😐'}
MAX_SIDE = 1600  # downscale very large photos for speed

st.set_page_config(page_title='Facial Emotion Recognition', page_icon='😄', layout='centered')


@st.cache_resource(show_spinner='Loading the model...')
def load_detector():
    return EmotionDetector()


def read_image(uploaded):
    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    scale = MAX_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


st.title('😄 Facial Emotion Recognition')
st.write('Upload a photo or take one with your camera. Every face found is labelled with one of seven emotions: '
         + ', '.join(f'{EMOJI[e]} {e}' for e in EMOTIONS) + '.')
st.caption('🔒 Photos are processed in memory to make the prediction and are not stored.')

detector = load_detector()

with st.sidebar:
    st.header('Settings')
    min_neighbors = st.slider('Face detection strictness', 3, 10, 5,
                              help='Higher = fewer false detections, but may miss some faces.')
    min_size = st.slider('Smallest face size (pixels)', 20, 120, 30,
                         help='Ignore faces smaller than this.')

tab_upload, tab_camera = st.tabs(['📁 Upload a photo', '📷 Take a photo'])
with tab_upload:
    uploaded = st.file_uploader('Choose an image', type=['jpg', 'jpeg', 'png', 'webp', 'bmp'])
with tab_camera:
    snapshot = st.camera_input('Look at the camera and make a face!')

source = snapshot or uploaded
if source is None:
    st.info('Choose a photo or take one to get started. Clear, front-facing faces work best.')
    st.stop()

image = read_image(source)
if image is None:
    st.error('Could not read that file as an image. Please try a JPG or PNG.')
    st.stop()

results = detector.analyze(image, min_neighbors=min_neighbors, min_size=min_size)
st.image(cv2.cvtColor(annotate(image, results), cv2.COLOR_BGR2RGB), width='stretch')

if not results:
    st.warning('No faces found. Try a clearer, front-facing photo, or lower the detection strictness in the sidebar.')
    st.stop()

st.subheader(f'{len(results)} face{"s" if len(results) > 1 else ""} found')
for n, r in enumerate(results, start=1):
    with st.expander(f'Face {n}: {EMOJI[r.emotion]} **{r.emotion}** ({r.confidence:.0%})', expanded=len(results) <= 3):
        probs = pd.DataFrame({'emotion': list(r.probabilities), 'probability': list(r.probabilities.values())})
        chart = alt.Chart(probs).mark_bar().encode(
            x=alt.X('probability:Q', axis=alt.Axis(format='%'), scale=alt.Scale(domain=[0, 1]), title=None),
            y=alt.Y('emotion:N', sort='-x', title=None),
            color=alt.condition(alt.datum.emotion == r.emotion, alt.value('#f0a020'), alt.value('#9aa4b1')),
            tooltip=['emotion', alt.Tooltip('probability:Q', format='.1%')],
        ).properties(height=210)
        st.altair_chart(chart, width='stretch')

with st.expander('About this model'):
    st.markdown(
        '- **Faces** are found with OpenCV\'s Haar-cascade face detector.\n'
        '- **Emotions** are classified by a small convolutional neural network (mini-Xception, ~58k parameters) '
        'trained on the FER-2013 dataset of 48×48 grayscale faces. Its authors report **66% test accuracy** '
        '(human accuracy on FER-2013 is estimated at about 65%).\n'
        '- It works best on clear, front-facing faces. Subtle expressions, side views, glasses or poor lighting '
        'reduce accuracy, and "disgust" and "fear" are the hardest classes.\n'
        '- Model by Octavio Arriaga et al. ([face_classification](https://github.com/oarriaga/face_classification)); '
        'original app by Peter Cunha ([Emotion](https://github.com/petercunha/Emotion)). Both MIT licence.'
    )
