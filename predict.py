import librosa
import numpy as np
import joblib
model = joblib.load("music_genre_model.pkl")
audio_file = "genres_original/blues/blues.00000.wav"
audio, sample_rate = librosa.load(audio_file, duration=30)
print(audio.shape)
mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)

mfcc_mean = np.mean(mfcc.T, axis=0)

print(mfcc_mean)
features = mfcc_mean.reshape(1, -1)

prediction = model.predict(features)

print("Predicted Genre:", prediction[0])