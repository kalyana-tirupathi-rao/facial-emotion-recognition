"""
Convert the original Keras model (models/emotion_model.hdf5) to ONNX (models/emotion_model.onnx)
and check that both give the same predictions. Only needed if you want to redo the conversion.

    pip install tensorflow==2.18.0 tf2onnx==1.17.0 onnx==1.16.2 onnxruntime "protobuf<6" "numpy<2.1" "ml-dtypes<0.5"
    python scripts/convert_to_onnx.py models/emotion_model.hdf5 models/emotion_model.onnx
"""
import sys, numpy as np, tensorflow as tf, keras, tf2onnx, onnxruntime as ort
src, dst = sys.argv[1], sys.argv[2]
m = keras.models.load_model(src, compile=False)
print('loaded', m.input_shape, '->', m.output_shape, 'params', m.count_params())
spec = (tf.TensorSpec((None, 64, 64, 1), tf.float32, name='input'),)
fn = tf.function(lambda x: m(x, training=False))
tf2onnx.convert.from_function(fn, input_signature=spec, opset=13, output_path=dst)
sess = ort.InferenceSession(dst, providers=['CPUExecutionProvider'])
x = np.random.default_rng(0).uniform(-1, 1, (64, 64, 64, 1)).astype('float32')
a = m.predict(x, verbose=0); b = sess.run(None, {sess.get_inputs()[0].name: x})[0]
print('max abs diff:', float(np.abs(a - b).max()), '| same top class:', float((a.argmax(1) == b.argmax(1)).mean()))
