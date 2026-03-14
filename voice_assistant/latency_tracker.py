# latency_tracker.py  -  Phase 2: Detailed latency measurement
import whisper, sounddevice as sd, soundfile as sf
import numpy as np, ollama, pyttsx3, time, json, tempfile, os
from datetime import datetime

# ── CONFIG ───────────────────────────────────────────────────────
WHISPER_MODEL  = 'base'
LLM_MODEL      = 'llama3.2:1b'  # Note: 1b is used as it's currently on your system. Change to 3b if needed.
SAMPLE_RATE    = 16000
RECORD_SECONDS = 5

# Pre-written test queries — no need to speak, for automated benchmarking
TEST_QUERIES = [
    'What is the capital of France?',
    'Explain what gravity is in one sentence.',
    'What are the three primary colours?',
    'How many days are in a leap year?',
    'What does CPU stand for?',
]

print('Loading models...')
asr   = whisper.load_model(WHISPER_MODEL)
tts   = pyttsx3.init()
tts.setProperty('rate', 180)

def simulate_asr(text: str) -> tuple:
    '''Simulate ASR latency by timing Whisper on a silent clip.'''
    # Record 1 second of silence to measure pure transcription overhead
    silent = np.zeros(int(1 * SAMPLE_RATE), dtype='float32')
    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    sf.write(tmp.name, silent, SAMPLE_RATE)
    t0 = time.time()
    asr.transcribe(tmp.name, language='en')
    asr_time = time.time() - t0
    os.unlink(tmp.name)
    return text, round(asr_time, 3)  # return text as-is, measure overhead

def time_llm(query: str) -> tuple:
    '''Time LLM: measure time to first token AND total response time.'''
    first_token_time = None
    full_response    = ''
    t0 = time.time()

    stream = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {'role': 'system', 'content': 'Answer in 2 sentences maximum.'},
            {'role': 'user',   'content': query}
        ],
        stream=True,
        options={'temperature': 0}
    )
    for chunk in stream:
        token = chunk['message']['content']
        if token and first_token_time is None:
            first_token_time = time.time() - t0
        full_response += token

    total_llm = time.time() - t0
    return full_response, round(first_token_time or 0, 3), round(total_llm, 3)

def time_tts(text: str) -> float:
    '''Time TTS: how long to synthesize and speak the response.'''
    t0 = time.time()
    tts.say(text)
    tts.runAndWait()
    return round(time.time() - t0, 3)

# Run benchmark
print('Running latency benchmark on 5 queries...\n')
results = []

for i, query in enumerate(TEST_QUERIES):
    print(f'  Query {i+1}/5: {query}')

    transcript, asr_time = simulate_asr(query)
    response, ttft, llm_total = time_llm(query)
    tts_time = time_tts(response)
    total = round(asr_time + llm_total + tts_time, 3)

    result = {
        'query':        query,
        'asr_s':        asr_time,
        'llm_ttft_s':   ttft,
        'llm_total_s':  llm_total,
        'tts_s':        tts_time,
        'total_s':      total,
    }
    results.append(result)
    print(f'    ASR: {asr_time}s | LLM TTFT: {ttft}s | LLM total: {llm_total}s | TTS: {tts_time}s | Total: {total}s')

# Compute averages
avg = lambda key: round(sum(r[key] for r in results) / len(results), 3)

print('\n' + '='*60)
print('LATENCY BUDGET REPORT')
print(f'Date: {datetime.now().strftime("%Y-%m-%d %H:%M")}')
print(f'Model: {LLM_MODEL} | ASR: whisper-{WHISPER_MODEL}')
print('='*60)
print(f'Component         Avg      % of Total')
print('-'*60)
avg_total = avg('total_s')
for label, key in [('ASR (transcription)', 'asr_s'), ('LLM time to 1st token', 'llm_ttft_s'), ('LLM total', 'llm_total_s'), ('TTS (speech)', 'tts_s'), ('TOTAL', 'total_s')]:
    a = avg(key)
    pct = round(a / avg_total * 100, 1) if label != 'TOTAL' else 100.0
    print(f'  {label:<22} {str(a)+"s":<10} {pct}%')
print('='*60)

# Save JSON report
report = {'date': datetime.now().isoformat(), 'model': LLM_MODEL,
          'averages': {k: avg(k) for k in ['asr_s','llm_ttft_s','llm_total_s','tts_s','total_s']},
          'results': results}
with open('latency_report.json', 'w') as f:
    json.dump(report, f, indent=2)
print('\nFull report saved to latency_report.json')
