"""
app.py
Hate Speech Detection (UPDATED + WHISPER FIX)
"""

import streamlit as st
import pickle
import re
import nltk
import matplotlib.pyplot as plt
import whisper
from moviepy import VideoFileClip
from PIL import Image
import tempfile
import numpy as np
import soundfile as sf
from pydub import AudioSegment
import cv2
import easyocr
from rapidfuzz import fuzz

from streamlit_webrtc import webrtc_streamer, AudioProcessorBase
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# DOWNLOAD NLTK
nltk.download('stopwords')
nltk.download('wordnet')

# LOAD MODEL
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# LOAD WHISPER MODEL 🔥
whisper_model = whisper.load_model("base")

# INIT OCR
reader = easyocr.Reader(['en'])

# PREPROCESS
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return " ".join([
        lemmatizer.lemmatize(w) 
        for w in text.split() if w not in stop_words
    ])

# IMAGE PREPROCESSING
def preprocess_image(img):
    img = np.array(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    return thresh

# OCR
def extract_text_from_image(img):
    processed = preprocess_image(img)
    result = reader.readtext(processed)
    return " ".join([r[1] for r in result])

# FUZZY MATCH
def fuzzy_match(text, patterns, threshold=80):
    for p in patterns:
        if fuzz.partial_ratio(p, text) > threshold:
            return True
    return False

# 🎤 WHISPER SPEECH TO TEXT (FIXED)
def speech_to_text(path):
    result = whisper_model.transcribe(path)
    return result["text"]

# MP3 → WAV
def convert_to_wav(path):
    if path.endswith(".mp3"):
        audio = AudioSegment.from_mp3(path)
        wav = path.replace(".mp3", ".wav")
        audio.export(wav, format="wav")
        return wav
    return path

# MIC
class AudioProcessor(AudioProcessorBase):
    def __init__(self):
        self.audio_data = []
    def recv(self, frame):
        self.audio_data.append(frame.to_ndarray())
        return frame

# UI
st.title("🚨 Hate Speech Detection on Social Media")

combined_text = ""

# TEXT
st.subheader("Text")
text = st.text_area("Enter text")
if text:
    combined_text += " " + text

# AUDIO
st.subheader("Audio")
audio = st.file_uploader("Upload Audio", type=["wav","mp3"])
if audio:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(audio.read())
        wav = convert_to_wav(tmp.name)
        t = speech_to_text(wav)
        st.write("Audio Text:", t)
        combined_text += " " + t

# MIC
st.subheader("Mic")
ctx = webrtc_streamer(key="mic", audio_processor_factory=AudioProcessor)
if ctx.audio_processor and st.button("Convert Mic"):
    audio_np = np.concatenate(ctx.audio_processor.audio_data)
    sf.write("mic.wav", audio_np, 16000)
    t = speech_to_text("mic.wav")
    st.write("Mic Text:", t)
    combined_text += " " + t

# VIDEO 
st.subheader("Video")
video = st.file_uploader("Upload Video", type=["mp4"])
if video:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video.read())
        clip = VideoFileClip(tmp.name)

        # Extract better quality audio
        clip.audio.write_audiofile("vid.wav", fps=16000)

        t = speech_to_text("vid.wav")

        st.write("Video Text:", t)
        combined_text += " " + t

# IMAGE
st.subheader("Image")
image = st.file_uploader("Upload Image", type=["png","jpg","jpeg"])
if image:
    img = Image.open(image)
    st.image(img)

    t = extract_text_from_image(img)

    if len(t.strip()) < 3:
        st.warning("⚠️ No readable text found in image")
    else:
        st.write("Image Text:", t)
        combined_text += " " + t

# 🔥 FINAL PREDICTION
if st.button("Analyze"):

    st.write("🧠 Combined Text:", combined_text)  # DEBUG 🔥

    txt = combined_text.lower()

    hate_patterns = ["i hate", "hate you", "people like you", "should not exist"]
    offensive_words = ["stupid", "idiot", "useless", "dumb"]
    negative_context = ["fed up", "tired of", "negativity", "worse", "exhausting", "problems"]

    # HATE
    if fuzzy_match(txt, hate_patterns) and fuzzy_match(txt, negative_context):
        pred = 0

    # OFFENSIVE
    elif fuzzy_match(txt, offensive_words):
        pred = 1

    # NEGATIVE CONTEXT
    elif fuzzy_match(txt, negative_context):
        pred = 1

    # NEUTRAL
    elif any(w in txt for w in ["hello","thank","welcome","learning","positive"]):
        pred = 2

    # ML MODEL
    else:
        cleaned = clean_text(combined_text)
        pred = model.predict(tfidf.transform([cleaned]))[0]

    # OUTPUT
    if pred == 0:
        st.error("🔴 Hate Speech")
    elif pred == 1:
        st.warning("🟠 Offensive")
    else:
        st.success("🟢 Neutral")

    # GRAPH
    labels = ["Hate", "Offensive", "Neutral"]
    values = [0,0,0]
    values[pred] = 1

    plt.figure()
    plt.bar(labels, values)
    st.pyplot(plt)