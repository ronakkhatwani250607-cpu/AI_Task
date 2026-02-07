import sys
import numpy as np
import librosa
from tensorflow.keras.models import load_model

SR = 22050
N_MELS = 128
MAX_LEN = 130

def extract_mel(y, sr):
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=2048,
        hop_length=512, n_mels=N_MELS
    )
    return librosa.power_to_db(mel, ref=np.max)

def pad_mel(mel):
    if mel.shape[1] < MAX_LEN:
        mel = np.pad(mel, ((0,0),(0,MAX_LEN-mel.shape[1])))
    else:
        mel = mel[:, :MAX_LEN]
    return mel

model = load_model("best_ser_model.keras")

path = sys.argv[1]
y, sr = librosa.load(path, sr=SR, duration=3)
mel = extract_mel(y, sr)
mel = pad_mel(mel)
mel = mel[np.newaxis, ..., np.newaxis]

pred = model.predict(mel)[0]
emotion = np.argmax(pred)
confidence = np.max(pred)

print(f"Predicted Emotion: {emotion}")
print(f"Confidence: {confidence*100:.2f}%")