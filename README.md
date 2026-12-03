# cell-voice

Bare-metal-style **Offline Speech-to-Text (`cell-ear`) + Neural Text-to-Speech (`cell-speak`)** written from scratch in pure C + Cell SPU intrinsics for a **2006 Sony PlayStation 3** (Cell Broadband Engine: 1 PowerPC PPE + 6 Synergistic Processing Elements, `215 MiB` usable XDR DRAM).

Combined with [`cell-llm`](https://github.com/veniallc/cell-llm) (`150.7 tok/s`) and [`cell-vlm`](https://github.com/veniallc/cell-vlm) (`SmolVLM-256M` vision), a 2006 PlayStation 3 can now **hear a spoken question, see a photo, think, and speak its answer out loud** — 100% offline with **zero Python, zero `whisper.cpp`, zero `espeak-ng`, zero ONNX Runtime, and zero cloud APIs**.

---

## Verified Real PlayStation 3 Benchmarks

Hardware: **2006 Sony PlayStation 3** (`Linux 6.12.62 ppc64`, Cell BE `3.192 GHz`, 6 active SPUs, `215 MiB` visible XDR DRAM).

### 1. `cell-ear` — 6-SPE `openai/whisper-tiny.en` (`25.44 MiB` `CELL-Q4_32`)
- **11.00s JFK Speech (`jfk.wav`):** Transcribed **word-for-word** in **`3.35s`** (**`3.3×` faster than real time**, **`2.5×` faster than single-core x86-64 CPU** running the same C code at `8.40s`!)
  - Output: *"And so my fellow Americans ask not what your country can do for you. Ask what you can do for your country."*
  - Decoder speed: **`138.9 tok/s`** (`0.17s` for 24 tokens)
- **6 Attention Heads = Exactly 1 Head per Cell SPE (`SPE0`–`SPE5`)**
- **Stripped Binary Size:** **`150 KB`** total (`130.5 KB` PPE host + **`19.7 KB` Cell SPE ELF** containing **`18.0 KiB`** of SPU `.text`)

### 2. `cell-speak` — 6-SPE `facebook/mms-tts-eng` VITS Neural Voice (`29.95 MiB` Q8)
- **Raw 38-char English ASCII → 16 kHz PCM `.wav`** (zero `espeak-ng`, zero external phonemizer!)
- Full VITS pipeline in pure C: 6-layer Relative-Position Transformer Text Encoder → Stochastic Duration Predictor (reverse Rational Quadratic Splines) → 4-layer Reverse WaveNet Flow (6× SPE) → HiFi-GAN Vocoder (6× SPE with 64 KiB Local-Store-resident Conv1d weights on high-sample-rate stages!)
- **Speed on 2006 PS3:** **`~2.2×` faster than single-core x86-64 CPU** per second of synthesized speech (`2.85s` speech in `11.88s` on 6× PS3 SPEs vs `6.16s` in `54.02s` on x86-64)
- **Stripped Binary Size:** **`142 KB`** total (`130.4 KB` PPE host + **`11.7 KB` Cell SPE ELF** containing just **`10.0 KiB`** of SPU `.text`)

### 3. Complete 100% Offline PS3 Sensory Loop (Verified Live on PS3 Silicon)
1. **HEAR (`cell-ear`, 6× SPE, `3.24s`):** PS3 hears spoken `user_question.wav` → `"Describe this image in two short sentences."`
2. **SEE & THINK (`cell-vlm`, 6× SPE, `6.41s` @ `30.3 GOPS` + `121.6–145.8 tok/s`):** PS3 inspects `car.jpg` → `"In the foreground of this image, there is a blue and turquoise colored car..."`
3. **SPEAK (`cell-speak`, 6× SPE):** PS3 synthesizes its visual answer into a 16 kHz spoken `.wav` file — **zero network, zero Python, `292 KB` total for Ears + Voice!**

---

## Quick Start

### 1. Convert Weights (x86-64 or PS3)

Download `model.safetensors` + `tokenizer.json` from `openai/whisper-tiny.en`, and `model.safetensors` from `facebook/mms-tts-eng`:

```bash
make convert_whisper convert_mmstts
python3 tools/export_whisper_assets.py weights/whisper_tokenizer.json weights/whisper_mel.bin weights/whisper.wvoc
./convert_whisper weights/whisper.safetensors weights/whisper_mel.bin weights/whisper-tiny-en.cbin
./convert_mmstts weights/mms_tts.safetensors weights/mms-tts-eng.cbin
```

### 2. Build on PlayStation 3 (Linux `ppc64` + `spu-gcc` + `libspe2`)

```bash
make SPU_CC=/path/to/spu-gcc SPU_SIZE=/path/to/spu-size \
     LIBSPE2_INC=/path/to/libspe2/include LIBSPE2_LIB=/path/to/libspe2/lib
```

### 3. Hear & Speak on PlayStation 3

```bash
# Transcribe any 16-bit PCM WAV on 6x Cell SPEs
./cell-ear --wav audio/jfk.wav

# Synthesize 16 kHz neural speech on 6x Cell SPEs
./cell-speak --text "Hello from a two thousand six Sony PlayStation three." --out reply.wav
```

---

## License

MIT — Venia LLC (`@veniallc`)
