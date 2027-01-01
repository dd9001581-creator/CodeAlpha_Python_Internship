import numpy as np
import tensorflow as tf
from music21 import corpus, note, stream
from itertools import islice

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

notes = []

for score in islice(corpus.chorales.Iterator(), 20):
    for element in score.flatten().notes:
        if element.isNote:
            notes.append(element.pitch.nameWithOctave)
        elif element.isChord:
            notes.append(element.pitches[-1].nameWithOctave)

print("Total musical notes:", len(notes))
print("Sample notes:", notes[:20])
unique_notes = sorted(set(notes))
note_to_int = {n: i for i, n in enumerate(unique_notes)}

encoded = [note_to_int[n] for n in notes]

sequence_length = 20
X, y = [], []

for i in range(len(encoded) - sequence_length):
    X.append(encoded[i:i + sequence_length])
    y.append(encoded[i + sequence_length])

X = np.array(X)
y = np.array(y)

model = Sequential([
    Embedding(len(unique_notes), 64),
    LSTM(128),
    Dense(len(unique_notes), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(X, y, epochs=5, batch_size=64)
seed = list(encoded[:sequence_length])
generated = []

for i in range(100):
    prediction = model.predict(
        np.array([seed]), verbose=0
    )[0]

    next_note = np.random.choice(
        len(unique_notes), p=prediction
    )

    generated.append(unique_notes[next_note])
    seed = seed[1:] + [next_note]

print("Generated notes:", generated)
from music21 import note, stream

music = stream.Stream()

for n in generated:
    new_note = note.Note(n)
    new_note.quarterLength = 0.5
    music.append(new_note)

music.write("midi", fp="AI_Generated_Music.mid")

model.save("music_generation_model.keras")

print("Music generated successfully!")
