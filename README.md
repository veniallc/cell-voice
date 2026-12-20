# cell-voice

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

C implementations of speech-to-text (`cell-ear`, running `openai/whisper-tiny.en`) and text-to-speech (`cell-speak`, running `facebook/mms-tts-eng` VITS) targeting the Sony PlayStation 3 Cell Broadband Engine (1 PowerPC PPE, 6 user-accessible SPEs, `215 MiB` visible XDR DRAM, Linux `ppc64`, `libspe2`).

Both binaries run locally from converted weight files with no external speech or ML runtime dependencies (`cell-speak` operates directly on MMS-TTS's 38-character ASCII vocabulary without `espeak-ng`).

## Benchmarks

Measured on a 2006 Sony PlayStation 3 (`Linux 6.12.62 ppc64`, Cell BE `3.192 GHz`, 6 active SPUs, `215 MiB` visible XDR DRAM).

| Binary | Model | Weights | Stripped Binary (SPU `.text`) | PS3 Runtime | Reference Single-Core x86-64 C |
| --- | --- | ---: | ---: | --- | --- |
| `cell-ear` | `openai/whisper-tiny.en` (`37.8M`) | 25.44 MiB (`CELL-Q4_32`) | 150 KB (`18.0 KiB` SPU) | 3.35 s for 11.00 s audio (`3.3x` RT; decoder `138.9 tok/s`) | 8.40 s |
| `cell-speak` | `facebook/mms-tts-eng` VITS (`28.4M` inf) | 29.95 MiB (Q8) | 142 KB (`10.0 KiB` SPU) | 11.88 s for 2.85 s speech (`0.24x` RT) | 54.02 s for 6.16 s speech (`0.11x` RT) |

Sample `cell-ear` output on the 11.00 s `jfk.wav` clip:
> "And so my fellow Americans ask not what your country can do for you. Ask what you can do for your country."

Combined with [`cell-vlm`](https://github.com/veniallc/cell-vlm), a full file-based pipeline (`cell-ear` -> `cell-vlm` -> `cell-speak`) ran end-to-end on the PS3: `3.24 s` transcription (`"Describe this image in two short sentences."`), `6.41 s` `512x512` SigLIP vision encode + `121.6–145.8 tok/s` text decode, followed by 16 kHz PCM `.wav` synthesis.

## Implementation Notes

- **`cell-ear` (`ppe/cell_ear.c`, `spu/cell_ear_spu.c`):** `whisper-tiny.en` uses 4 encoder layers, 4 decoder layers, `d_model=384`, `ffn=1536`, and 6 attention heads (mapped 1 head per SPE). Uses 4-bit `CELL-Q4_32` weights with 6-SPE matvec/GEMM and attention kernels.
- **`cell-speak` (`ppe/cell_speak.c`, `spu/cell_speak_spu.c`):** Implements the `mms-tts-eng` inference graph in C (6-layer relative-position transformer text encoder, stochastic duration predictor with reverse rational quadratic splines, 4-layer reverse WaveNet flow, and HiFi-GAN vocoder outputting 16 kHz PCM `.wav`). Offloads flow and HiFi-GAN Conv1d stages to the 6 SPEs, pinning high-sample-rate Conv1d weights in a `64 KiB` Local Store buffer.

## Build and Usage

### 1. Convert weights (x86-64 or PS3)

Download `model.safetensors` and `tokenizer.json` from `openai/whisper-tiny.en`, and `model.safetensors` from `facebook/mms-tts-eng`:

```bash
make convert_whisper convert_mmstts
python3 tools/export_whisper_assets.py weights/whisper_tokenizer.json weights/whisper_mel.bin weights/whisper.wvoc
./convert_whisper weights/whisper.safetensors weights/whisper_mel.bin weights/whisper-tiny-en.cbin
./convert_mmstts weights/mms_tts.safetensors weights/mms-tts-eng.cbin
```

### 2. Build on PlayStation 3 (`ppc64` Linux + `spu-gcc` + `libspe2`)

```bash
make SPU_CC=/path/to/spu-gcc SPU_SIZE=/path/to/spu-size \
     LIBSPE2_INC=/path/to/libspe2/include LIBSPE2_LIB=/path/to/libspe2/lib
```

### 3. Run

```bash
# Transcribe a 16-bit PCM WAV file on 6 SPEs
./cell-ear --wav audio/jfk.wav

# Synthesize 16 kHz PCM WAV speech on 6 SPEs
./cell-speak --text "Hello from a two thousand six Sony PlayStation three." --out reply.wav
```

## Limitations

- `cell-ear` and `cell-speak` are standalone CLI tools operating on `.wav` files; there is no built-in ALSA microphone capture or playback daemon.
- `cell-speak` synthesizes slower than real time on the PS3 (`~0.24x` real time; `11.88 s` for `2.85 s` of audio) because the HiFi-GAN upsampling convolutions are compute-bound.
- `mms-tts-eng` expects lowercase English text using its 38-character vocabulary (numbers and symbols should be spelled out).

## License

[MITNC-1.0](LICENSE) (MIT + No Claude, see [the-shop/mitnc](https://github.com/the-shop/mitnc)) — Venia LLC
