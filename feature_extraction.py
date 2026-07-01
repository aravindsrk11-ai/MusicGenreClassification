import os
import librosa
import numpy as np
import pandas as pd 

data = []


dataset_path = "genres_original"

genres = os.listdir(dataset_path)

for genre in genres:

    genre_path = os.path.join(
        dataset_path,
        genre
    )

    songs = os.listdir(genre_path)

    print("Total Songs:", len(songs))

    for song in songs:

        file_path = os.path.join(
            genre_path,
            song
        )
        print("Processing:", file_path)
        try:
         y, sr = librosa.load(file_path)
        except Exception as e:
            print("Error in file:", file_path)
            print(e)
            continue

        mfcc = librosa.feature.mfcc(    
            y=y,
            sr=sr,
            n_mfcc=13
        )

        embedding = np.mean(
            mfcc.T,
            axis=0
        )

        row = embedding.tolist()

        row.append(genre)

        data.append(row)

        print("Current rows:", len(data))


df = pd.DataFrame(data)

print(df.head())

print("Shape:", df.shape)

df.to_csv("music_features.csv", index=False)

print("CSV File Saved Successfully!")