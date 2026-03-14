# hands_free_assistant.py  -  Phase 4: Hands-free with Wake Word & VAD
import whisper, sounddevice as sd, soundfile as sf
import numpy as np, ollama, pyttsx3, time, json, tempfile, os
import threading
import queue
from datetime import datetime
from typing import Optional

# ── CONFIG ───────────────────────────────────────────────────────
WHISPER_MODEL  = 'base'
WAKE_MODEL     = 'tiny'      # Tiny for fast wake-word detection
LLM_MODEL      = 'llama3.2:1b'
SAMPLE_RATE    = 16000
VAD_THRESHOLD  = 0.01        # Adjust based on mic sensitivity
SILENCE_LIMIT  = 1.5         # Stop recording after 1.5s of silence
WAKE_WORDS     = ['assistant', 'hey', 'hi']
SESSION_LOG    = 'session_log.json'

print('Initializing Phase 4 Hands-Free Assistant...')
print(f'Loading Whisper {WHISPER_MODEL} (Main) and {WAKE_MODEL} (Wake Word)...')
asr = whisper.load_model(WHISPER_MODEL)
wake_asr = whisper.load_model(WAKE_MODEL)
tts = pyttsx3.init()
tts.setProperty('rate', 180)

audio_queue = queue.Queue()
session_entries = []

# ── AUDIO UTILS ──────────────────────────────────────────────────
def callback(indata, frames, time, status):
    if status:
        print(status)
    audio_queue.put(indata.copy())

def speak(text: str):
    print(f'Assistant: {text}')
    tts.say(text)
    tts.runAndWait()

# ── VAD RECORDING ────────────────────────────────────────────────
def record_until_silence() -> Optional[str]:
    """Records audio only while there is speech, then saves to WAV."""
    print('Listening...')
    recording = []
    silent_seconds = 0
    started_speaking = False
    
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback):
        while True:
            chunk = audio_queue.get()
            recording.append(chunk)
            
            # Measure energy
            energy = np.linalg.norm(chunk) / np.sqrt(len(chunk))
            
            if energy > VAD_THRESHOLD:
                if not started_speaking:
                    # Clear early silence pre-speech
                    started_speaking = True
                    print("Speech detected...")
                silent_seconds = 0
            else:
                if started_speaking:
                    silent_seconds += len(chunk) / SAMPLE_RATE
            
            # Stop if we've been silent for long enough AFTER speaking started
            if started_speaking and silent_seconds > SILENCE_LIMIT:
                break
            
            # Timeout (safety) - stop if we record for 15s without stopping
            if len(recording) * (len(chunk)/SAMPLE_RATE) > 15:
                break

    if not started_speaking:
        return None

    audio_data = np.concatenate(recording, axis=0)
    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    sf.write(tmp.name, audio_data, SAMPLE_RATE)
    return tmp.name

# ── LLM BRAIN ────────────────────────────────────────────────────
def ask_llm(query: str) -> str:
    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {'role': 'system', 'content': 'You are a helpful voice assistant. Answer in 2 short sentences.'},
                {'role': 'user',   'content': query}
            ]
        )
        return response['message']['content']
    except Exception as e:
        return f"Error: {e}"

# ── WAKE WORD LOOP ───────────────────────────────────────────────
def listen_for_wake_word():
    """Continuously listens for wake words in 2-second chunks."""
    print(f"\nWaiting for Wake Word ({WAKE_WORDS})...")
    chunk_duration = 2.0
    
    while True:
        recording = []
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback):
            start_time = time.time()
            while time.time() - start_time < chunk_duration:
                recording.append(audio_queue.get())
        
        audio_data = np.concatenate(recording, axis=0)
        # Quick check if it's even worth transcribing
        if np.max(np.abs(audio_data)) < VAD_THRESHOLD:
            continue
            
        tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        sf.write(tmp.name, audio_data, SAMPLE_RATE)
        
        # Fast transcription with tiny model
        result = wake_asr.transcribe(tmp.name, language='en')
        os.unlink(tmp.name)
        
        text = result['text'].lower().strip()
        print(f" (Checking: '{text}')", end='\r')
        
        if any(word in text for word in WAKE_WORDS):
            print("\n>> Wake Word Detected!")
            # Visual feedback
            os.system('afplay /System/Library/Sounds/Tink.aiff') # Mac blip sound
            return True

# ── MAIN LOOP ────────────────────────────────────────────────────
def run_assistant():
    speak("Phase 4 Hands-Free mode active. Say 'Assistant' to start.")
    
    while True:
        try:
            # 1. Wait for Wake Word
            if listen_for_wake_word():
                
                # 2. Record full command with VAD
                audio_file = record_until_silence()
                if not audio_file:
                    continue
                
                # 3. Transcribe with Base model
                print("Processing...")
                result = asr.transcribe(audio_file, language='en')
                os.unlink(audio_file)
                user_text = result['text'].strip()
                print(f"You: {user_text}")
                
                if user_text:
                    # 4. Get LLM response
                    response = ask_llm(user_text)
                    # 5. Speak
                    speak(response)
                    
                print("\nAssistant is listening again...")
                
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Loop Error: {e}")
            time.sleep(1)

if __name__ == "__main__":
    run_assistant()
