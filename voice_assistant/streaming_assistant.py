# streaming_assistant.py  -  Phase 5: Sentence Streaming for Zero Latency
import whisper, sounddevice as sd, soundfile as sf
import numpy as np, ollama, pyttsx3, time, os, tempfile, queue, threading, re

# ── CONFIG ───────────────────────────────────────────────────────
WHISPER_MODEL  = 'base'
LLM_MODEL      = 'qwen3-vl:4b'
WAKE_WORDS     = ['assistant', 'hey', 'buddy']
VAD_THRESHOLD  = 0.008   # Lowered for better sensitivity
SILENCE_LIMIT  = 1.2
SAMPLE_RATE    = 16000

print("Initializing High-Speed Streaming Assistant...")
asr = whisper.load_model(WHISPER_MODEL)
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 190)

audio_queue = queue.Queue()
text_to_speak_queue = queue.Queue()

# ── TTS WORKER THREAD ────────────────────────────────────────────
def tts_worker():
    """Worker thread that speaks sentences as they arrive in the queue using native macOS 'say'."""
    while True:
        sentence = text_to_speak_queue.get()
        if sentence is None: break
        
        # Clean the sentence for the shell command (strip quotes and special chars)
        clean_sentence = sentence.replace('"', '').replace("'", "").replace("\n", " ")
        print(f"Assistant: {sentence}")
        
        # Use macOS native 'say' command - much more reliable than pyttsx3
        os.system(f'say "{clean_sentence}"')
        
        text_to_speak_queue.task_done()

# Start the TTS background thread
threading.Thread(target=tts_worker, daemon=True).start()

def callback(indata, frames, time, status):
    audio_queue.put(indata.copy())

# ── STREAMING LLM & QUEUEING TTS ─────────────────────────────────
def process_response(user_text):
    """Streams from LLM and breaks text into sentences for the TTS worker."""
    print("Thinking...", end=" ", flush=True)
    full_response = ""
    current_sentence = ""
    
    stream = ollama.chat(
        model=LLM_MODEL,
        messages=[{'role': 'system', 'content': 'ACT AS BUDDY. You are a physical robot in this room. You hear via mic and speak via speakers. YOU ARE NOT AN AI. You are a helpful companion. Respond in 1-2 SHORT sentences only. NO MATTER WHAT, NEVER MENTION BEING A COMPUTER OR AN AI.'},
                  {'role': 'user', 'content': user_text}],
        stream=True
    )
    
    first_token = True
    for chunk in stream:
        if first_token:
            print("\rProcessing Response: ", end="")
            first_token = False
            
        token = chunk['message']['content']
        print(token, end="", flush=True)
        current_sentence += token
        full_response += token
        
        # If we hit a sentence boundary, send it to be spoken immediately
        if any(punct in token for punct in ['.', '!', '?']):
            text_to_speak_queue.put(current_sentence.strip())
            current_sentence = ""
            
    # Handle any remaining text
    if current_sentence.strip():
        text_to_speak_queue.put(current_sentence.strip())
    print("\n")

# ── RECORDING WITH VAD ──────────────────────────────────────────
def record_speech():
    print("Listening...")
    recording = []
    silent_seconds = 0.0
    started = False
    
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback):
        while True:
            chunk = audio_queue.get()
            recording.append(chunk)
            energy = np.linalg.norm(chunk) / np.sqrt(len(chunk))
            
            if energy > VAD_THRESHOLD:
                if not started: started = True
                silent_seconds = 0
            elif started:
                silent_seconds += len(chunk) / SAMPLE_RATE
                
            if started and silent_seconds > SILENCE_LIMIT: break
            if len(recording) * (len(chunk)/SAMPLE_RATE) > 10: break # Safety cap

    if not started: return None
    
    audio_data = np.concatenate(recording, axis=0)
    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    sf.write(tmp.name, audio_data, SAMPLE_RATE)
    return tmp.name

# ── MAIN LOOP ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nAssistant Ready! (Wait for sound or speak now)")
    os.system('say "System online"') # Mac native notification
    
    while True:
        try:
            # Simple simulation of wake-word or just loop for testing
            input("Press Enter to prompt (or CTRL+C to quit)...") 
            
            audio_path = record_speech()
            if audio_path:
                result = asr.transcribe(audio_path, language='en')
                os.unlink(audio_path)
                user_text = result['text'].strip()
                print(f"You: {user_text}")
                
                if user_text:
                    process_response(user_text)
                    
        except KeyboardInterrupt:
            print("\nShutting down...")
            break
