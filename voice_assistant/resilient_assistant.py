# resilient_assistant.py  -  Phase 3: Full resilience
import whisper, sounddevice as sd, soundfile as sf
import numpy as np, ollama, pyttsx3, time, json, tempfile, os
import threading
from datetime import datetime
from typing import Optional

# ── CONFIG ───────────────────────────────────────────────────────
WHISPER_MODEL  = 'base'
LLM_MODEL      = 'llama3.2:1b'  # Note: Changed from 3b to 1b to match your local models.
SAMPLE_RATE    = 16000
RECORD_SECONDS = 5
LLM_TIMEOUT_S  = 15   # Give up on LLM after 15 seconds
SESSION_LOG    = 'session_log.json'

print('Loading models...')
asr = whisper.load_model(WHISPER_MODEL)
tts = pyttsx3.init()
tts.setProperty('rate', 180)
session_entries = []

# ── HEALTH CHECK ─────────────────────────────────────────────────
def check_ollama() -> bool:
    import requests
    try:
        # Check if the Ollama server is alive
        requests.get('http://localhost:11434', timeout=2)
        return True
    except:
        return False

# ── RESILIENT ASR ────────────────────────────────────────────────
def record_and_transcribe() -> Optional[str]:
    try:
        print(f'Listening for {RECORD_SECONDS}s... speak now!')
        audio = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE),
                       samplerate=SAMPLE_RATE, channels=1, dtype='float32')
        sd.wait()
        tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        sf.write(tmp.name, audio, SAMPLE_RATE)
        result = asr.transcribe(tmp.name, language='en')
        os.unlink(tmp.name)
        text = result['text'].strip()
        if not text:
            print('No speech detected.')
            return None
        return text
    except Exception as e:
        print(f'ASR error: {e}')
        return None

# ── RESILIENT LLM WITH TIMEOUT ───────────────────────────────────
def ask_llm_with_timeout(query: str) -> tuple:
    result = {'text': None, 'error': None}

    def _call():
        try:
            response = ollama.chat(
                model=LLM_MODEL,
                messages=[
                    {'role': 'system', 'content': 'Answer in 2 sentences. No markdown.'},
                    {'role': 'user',   'content': query}
                ],
                options={'temperature': 0.7}
            )
            result['text'] = response['message']['content']
        except Exception as e:
            result['error'] = str(e)

    thread = threading.Thread(target=_call)
    thread.start()
    thread.join(timeout=LLM_TIMEOUT_S)

    if thread.is_alive():
        # Note: Thread will still run in background until it finishes or process exits
        return None, 'timeout'
    if result['error']:
        return None, result['error']
    return result['text'], None

# ── RESILIENT TTS ────────────────────────────────────────────────
def speak_or_print(text: str):
    try:
        tts.say(text)
        tts.runAndWait()
    except Exception as e:
        print(f'TTS failed ({e}). Printing instead:')
        print(f'  >> {text}')

# ── GRACEFUL DEGRADATION ─────────────────────────────────────────
FALLBACK_RESPONSES = {
    'timeout':    'I am taking too long to think. Please try a simpler question.',
    'no_ollama':  'My reasoning engine is offline. Please check that Ollama is running.',
    'empty_asr':  'I did not catch that. Could you repeat your question?',
}

# ── FULL PIPELINE RUN ────────────────────────────────────────────
def run_pipeline() -> dict:
    entry = {'timestamp': datetime.now().isoformat(), 'success': False}

    # Health check first
    if not check_ollama():
        speak_or_print(FALLBACK_RESPONSES['no_ollama'])
        entry['error'] = 'ollama_down'
        return entry

    # ASR
    t0 = time.time()
    transcript = record_and_transcribe()
    entry['asr_s'] = round(time.time() - t0, 3)

    if not transcript:
        speak_or_print(FALLBACK_RESPONSES['empty_asr'])
        entry['error'] = 'empty_transcription'
        return entry
    entry['transcript'] = transcript
    print(f'You said: "{transcript}"')

    # LLM
    t0 = time.time()
    answer, err = ask_llm_with_timeout(transcript)
    entry['llm_s'] = round(time.time() - t0, 3)

    if err:
        fallback = FALLBACK_RESPONSES.get(err, 'Something went wrong. Please try again.')
        speak_or_print(fallback)
        entry['error'] = err
        return entry
    entry['answer'] = answer
    print(f'Assistant: {answer}')

    # TTS
    t0 = time.time()
    speak_or_print(answer)
    entry['tts_s'] = round(time.time() - t0, 3)

    entry['success'] = True
    entry['total_s'] = round(entry.get('asr_s',0) + entry.get('llm_s',0) + entry.get('tts_s',0), 3)
    return entry

# ── REPLAY MODE ──────────────────────────────────────────────────
def replay_session():
    '''Replay recorded transcripts through the LLM for debugging.'''
    if not os.path.exists(SESSION_LOG):
        print('No session log found.')
        return
    try:
        with open(SESSION_LOG) as f:
            entries = json.load(f)
    except:
        print('Could not read session log.')
        return
        
    print(f'Replaying {len(entries)} queries from session log...')
    for i, e in enumerate(entries):
        if 'transcript' not in e: continue
        print(f'\n[{i+1}] Replaying: "{e["transcript"]}"')
        answer, err = ask_llm_with_timeout(e['transcript'])
        if answer:
            print(f'   Response: {answer[:100]}...')
        else:
            print(f'   Error: {err}')

# ── MAIN ─────────────────────────────────────────────────────────
print('\nResilient Voice Assistant ready!')
print('Commands: Enter = speak, r = replay session, q = quit\n')

while True:
    try:
        cmd = input('Command: ').strip().lower()
    except EOFError:
        break
        
    if cmd == 'q':
        break
    elif cmd == 'r':
        replay_session()
        continue

    entry = run_pipeline()
    session_entries.append(entry)

    # Save session log after every query
    with open(SESSION_LOG, 'w') as f:
        json.dump(session_entries, f, indent=2)

    if entry['success']:
        print(f'  Latency: ASR {entry.get("asr_s")}s | LLM {entry.get("llm_s")}s | TTS {entry.get("tts_s")}s | Total {entry.get("total_s")}s')
    else:
        print(f'  Failed: {entry.get("error")}')
    print()

print(f'\nSession saved to {SESSION_LOG}')
