import os
import time
import queue
import sounddevice as sd
import soundfile as sf
import numpy as np
import whisper
import pyttsx3
import requests
import json

# Configuration
MODEL_NAME = "llama3.2:1b"
WHISPER_MODEL = "tiny"
TEMP_FILENAME = "input_audio.wav"
SAMPLE_RATE = 16000
CHANNELS = 1
SILENCE_THRESHOLD = 0.01  # Adjust based on mic sensitivity
SILENCE_DURATION = 2.0   # Seconds of silence before stopping recording

class VoiceAssistant:
    def __init__(self):
        print("Initializing Assistant...")
        # Initialize Text-to-Speech
        self.engine = pyttsx3.init()
        self.set_voice()
        
        # Load Whisper
        print(f"Loading Whisper model ({WHISPER_MODEL})...")
        self.stt_model = whisper.load_model(WHISPER_MODEL)
        
        self.audio_queue = queue.Queue()
        print("Assistant ready!")

    def set_voice(self):
        """Set a more natural voice if available on macOS."""
        voices = self.engine.getProperty('voices')
        # Try to find 'Siri' or 'Samantha'
        for voice in voices:
            if "Samantha" in voice.name or "Siri" in voice.name:
                self.engine.setProperty('voice', voice.id)
                break
        self.engine.setProperty('rate', 180)  # Speed of speech

    def speak(self, text):
        print(f"Assistant: {text}")
        self.engine.say(text)
        self.engine.runAndWait()

    def record_audio(self):
        """Records from microphone until silence is detected."""
        print("\nListening...")
        recording = []
        silent_count = 0
        
        def callback(indata, frames, time, status):
            if status:
                print(status)
            self.audio_queue.put(indata.copy())

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, callback=callback):
            while True:
                data = self.audio_queue.get()
                recording.append(data)
                
                # Simple silence detection
                magnitude = np.linalg.norm(data)
                if magnitude < SILENCE_THRESHOLD * np.sqrt(len(data)):
                    silent_count += len(data) / SAMPLE_RATE
                else:
                    silent_count = 0
                
                # Check for silence duration OR if we have at least 1s of audio and a keypress
                if silent_count > SILENCE_DURATION and len(recording) > (SAMPLE_RATE / 1000):
                    break

        audio_data = np.concatenate(recording, axis=0)
        sf.write(TEMP_FILENAME, audio_data, SAMPLE_RATE)
        return TEMP_FILENAME

    def transcribe(self, filename):
        print("Transcribing...")
        result = self.stt_model.transcribe(filename, fp16=False)
        text = result['text'].strip()
        print(f"You said: {text}")
        return text

    def get_llm_response(self, text):
        if not text:
            return None
        
        print("Thinking...")
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": MODEL_NAME,
            "prompt": f"You are a helpful, concise voice assistant. Answer the user's request briefly: {text}",
            "stream": False
        }
        
        try:
            response = requests.post(url, json=payload, timeout=30)
            if response.status_code == 200:
                return response.json().get('response', "I'm sorry, I couldn't process that.")
        except Exception as e:
            return f"Error connecting to Ollama: {e}"
        
        return "I'm sorry, I hit a snag."

    def run(self):
        self.speak("Hello! How can I help you today?")
        
        try:
            while True:
                audio_file = self.record_audio()
                user_text = self.transcribe(audio_file)
                
                if user_text.lower() in ["exit", "stop", "goodbye", "quit"]:
                    self.speak("Goodbye!")
                    break
                
                if user_text:
                    response = self.get_llm_response(user_text)
                    if response:
                        self.speak(response)
                
                # Small delay to prevent echo/immediate re-trigger
                time.sleep(0.5)
                
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            if os.path.exists(TEMP_FILENAME):
                os.remove(TEMP_FILENAME)

if __name__ == "__main__":
    assistant = VoiceAssistant()
    assistant.run()
