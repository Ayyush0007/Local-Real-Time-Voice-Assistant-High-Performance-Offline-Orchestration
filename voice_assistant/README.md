# Local Real-Time Voice Assistant: High-Performance Offline Orchestration

This project implements a low-latency, privacy-centric voice interaction system designed for high-performance edge execution on macOS. The architecture focuses on the seamless orchestration of Speech-to-Text (STT), Large Language Model (LLM) inference, and Text-to-Speech (TTS) synthesis, optimized for Apple M-series hardware.

## System Architecture

The following diagram illustrates the data flow from raw audio capture to synthesized speech output, emphasizing the asynchronous chunking for near-zero latency.

![System Architecture](assets/architecture.png)
*Figure 1: High-fidelity system architecture showing the real-time pipeline from signal processing to cognitive inference.*

```mermaid
graph TD
    A[Audio Capture] -->|PCM Data| B[VAD & Noise Gate]
    B -->|Chunked Audio| C[OpenAI Whisper]
    C -->|Transcribed Text| D[Contextual Memory Handler]
    D -->|Augmented Prompt| E[Ollama LLM Engine]
    E -->|Streamed Sentences| F[Queue Manager]
    F -->|Segmented Text| G[TTS Synthesis]
    G -->|Synthesized Speech| H[Audio Output]
    
    subgraph "Latency Monitoring Layer"
        C -.-> M[Metrics Aggregator]
        E -.-> M
        G -.-> M
    end
    
    M -->|JSON Report| I[Latency Tracker]
```

## Core Engineering Modules

### 1. Asynchronous Streaming Intelligence
The implementation utilizes non-blocking I/O and sentence-level segmentation to achieve a seamless user experience. By streaming LLM output through a priority queue, the TTS engine can begin synthesis before the model completes the full response generation.
- **Engine**: Ollama Llama 3.2 1b/3b (quantized for edge performance).
- **Segmentation**: Regex-based terminator detection (. ! ?) for granular speech chunking.
- **Protocol**: HTTP/SSE for LLM streaming interaction.

### 2. High-Fidelity Performance Benchmarking
Objective performance quantification is integrated into the core pipeline. The system tracks the following key metrics in real-time:
- **TTFT (Time To First Token)**: Measured from the end of user speech to the arrival of the first LLM token.
- **Interaction Latency**: Total duration from speech completion to TTS initiation.
- **Processing Overheads**: Granular breakdown of STT transcription vs. LLM inference time.
- **Artifacts**: Automatic generation of `latency_report.json` for model comparison studies.

### 3. Fault-Tolerant System Design
To ensure production-grade reliability, the architecture implements several resilience patterns:
- **Exponential Backoff**: Automated retry mechanisms for transient LLM service interruptions.
- **Graceful Degradation**: Fallback logic for audio device disconnects or model timeouts.
- **Validation Schemas**: Post-inference verification of AI responses to prevent hallucinatory or malformed outputs.

### 4. Hands-Free Trigger Logic
The assistant maintains a passive listening state for wake-word activation, minimizing power consumption while ensuring high sensitivity.
- **Methodology**: RMS-based Voice Activity Detection (VAD) coupled with keyword spotting.
- **Performance**: Sub-100ms activation latency on M-series unified memory architectures.

## Technical Specifications

| Component | Technology | Optimization |
| :--- | :--- | :--- |
| **STT Engine** | OpenAI Whisper (Base/Medium) | CoreML/Metal Acceleration |
| **Inference Engine** | Ollama / Llama.cpp | Quantized Weight Loading |
| **Synthesis Engine** | Native macOS TTS (AVSpeech) | Direct API Access for Zero-Network Lag |
| **Orchestration** | Python Multi-threading | Thread-safe Priority Queuing |

## Deployment Guide

### Prerequisites
- Ollama runtime environment.
- Python 3.12 or higher.
- System-level audio driver permissions.

### Installation
```bash
python3 -m pip install openai-whisper sounddevice soundfile numpy pyttsx3 requests ollama
```

### Execution
For standard interactive mode:
```bash
python3 streaming_assistant.py
```

For performance benchmarking:
```bash
python3 latency_tracker.py
```

---
*Technical portfolio project for the Mindrift Real-time Voice Architecture Assessment.*

