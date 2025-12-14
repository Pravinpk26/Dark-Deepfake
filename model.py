import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model

def load_model():
    base = MobileNetV2(weights='imagenet', include_top=False)
    x = GlobalAveragePooling2D()(base.output)
    output = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=base.input, outputs=output)
    return model

def predict_video(model, frames):
    frames = np.array(frames) / 255.0
    preds = model.predict(frames, verbose=0)
    score = preds.mean()
    label = "Fake" if score > 0.5 else "Real"
    return label, float(score)
