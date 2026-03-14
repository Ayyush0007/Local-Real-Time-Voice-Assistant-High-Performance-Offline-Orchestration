# voice_assistant.py  -  Phase 1: End-to-end voice pipeline
import whisper
import sounddevice as sd
import soundfile as sf
import numpy as np
import ollama
import pyttsx3
import time
import tempfile
import os

# ── CONFIG ───────────────────────────────────────────────────────
WHISPER_MODEL = 'base'      # tiny/base/small — base is best balance
LLM_MODEL     = 'llama3.2:1b'  # Note: Changed to 1b as it was already pulled, change back to 3b if you pulled it!
SAMPLE_RATE   = 16000       # Hz — Whisper's native rate
RECORD_SECONDS = 5          # How long to record each query

# ── INIT ─────────────────────────────────────────────────────────
print('Loading Whisper model (first run downloads ~140MB)...')
asr_model = whisper.load_model(WHISPER_MODEL)
print('Whisper loaded.')

tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 180)   # words per minute
tts_engine.setProperty('volume', 0.9)
# On Mac, list available voices:
# voices = tts_engine.getProperty('voices')
# tts_engine.setProperty('voice', voices[0].id)

# ── STEP 1: RECORD AUDIO ─────────────────────────────────────────
def record_audio(duration: int = RECORD_SECONDS) -> str:
    print(f'Listening for {duration} seconds... speak now!')
    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype='float32'
    )
    sd.wait()  # Wait for recording to finish
    print('Recording complete.')

    # Save to a temp WAV file for Whisper
    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    sf.write(tmp.name, audio, SAMPLE_RATE)
    return tmp.name

# ── STEP 2: TRANSCRIBE WITH WHISPER ─────────────────────────────
def transcribe(audio_path: str) -> str:
    result = asr_model.transcribe(audio_path, language='en')
    os.unlink(audio_path)   # Clean up temp file
    return result['text'].strip()

# ── STEP 3: GET LLM RESPONSE ─────────────────────────────────────
def ask_llm(question: str) -> str:
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {'role': 'system', 'content': 'You are a helpful voice assistant. Keep answers concise — 2-3 sentences maximum. You are speaking aloud so avoid markdown, bullet points, and special characters.'},
            {'role': 'user',   'content': question}
        ],
        options={'temperature': 0.7}
    )
    return response['message']['content']

# ── STEP 4: SPEAK THE RESPONSE ───────────────────────────────────
def speak(text: str):
    tts_engine.say(text)
    tts_engine.runAndWait()

# ── MAIN PIPELINE ────────────────────────────────────────────────
def run_once() -> dict:
    '''Run one full voice query and return timing info.'''
    timings = {}

    # Stage 1: Record
    t0 = time.time()
    audio_path = record_audio()
    timings['record_s'] = round(time.time() - t0, 2)

    # Stage 2: Transcribe (ASR)
    t0 = time.time()
    transcript = transcribe(audio_path)
    timings['asr_s'] = round(time.time() - t0, 2)
    print(f'You said: "{transcript}"')

    if not transcript:
        print('No speech detected. Try again.')
        return timings

    # Stage 3: LLM
    t0 = time.time()
    answer = ask_llm(transcript)
    timings['llm_s'] = round(time.time() - t0, 2)
    print(f'Assistant: {answer}')

    # Stage 4: TTS
    t0 = time.time()
    speak(answer)
    timings['tts_s'] = round(time.time() - t0, 2)

    timings['total_s'] = round(sum([
        timings['asr_s'], timings['llm_s'], timings['tts_s']
    ]), 2)

    return timings

# ── INTERACTIVE LOOP ─────────────────────────────────────────────
print('\nVoice Assistant ready!')
print('Press Enter to ask a question, or type quit to exit.\n')

while True:
    cmd = input('Press Enter to speak (or quit): ').strip().lower()
    if cmd == 'quit':
        break

    timings = run_once()

    if 'total_s' in timings:
        print(f'\nLatency breakdown:')
        print(f'  ASR (transcription): {timings.get("asr_s", 0)}s')
        print(f'  LLM (response):      {timings.get("llm_s", 0)}s')
        print(f'  TTS (speech):        {timings.get("tts_s", 0)}s')
        print(f'  Total:               {timings["total_s"]}s')
    print()
