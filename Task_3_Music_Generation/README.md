Task 3: Music Generation with AI

Objective

Generate new music with a deep learning model and save it as a MIDI file.

Tools and Libraries

- Python 3
- TensorFlow / Keras
- music21

How It Works

1. The model starts from a short sequence of notes (the seed).
2. It predicts the next note, adds it to the sequence and repeats.
3. music21 converts the generated notes into a MIDI file.
4. The model is saved for later use.

Project Files

File| Description
music_generation.py| Source code
music_generation_model.keras| Saved model
AI_Generated_Music.mid| Generated music

How to Run

Install the required libraries:

pip install tensorflow music21

Run the Python program:

python music_generation.py

Output

The script creates "AI_Generated_Music.mid", which can be played in GarageBand or any MIDI player.

Internship Details

- Organization: CodeAlpha
- Domain: Artificial Intelligence
- Task: Task 3 – Music Generation with AI
