#!/usr/bin/env python3
"""Generate exact OpenAI Whisper 80x201 Slaney Mel filterbank (big-endian float32)
   and compact Whisper BPE tokenizer (.ctok) from whisper_tokenizer.json.
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path


def hz_to_mel_slaney(freq: float) -> float:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    if freq >= min_log_hz:
        return min_log_mel + math.log(freq / min_log_hz) / logstep
    return (freq - f_min) / f_sp


def mel_to_hz_slaney(mel: float) -> float:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    if mel >= min_log_mel:
        return min_log_hz * math.exp(logstep * (mel - min_log_mel))
    return f_min + f_sp * mel


def build_whisper_mel_80x201(sr: int = 16000, n_fft: int = 400, n_mels: int = 80) -> list[float]:
    n_freqs = n_fft // 2 + 1  # 201
    fft_freqs = [sr * i / n_fft for i in range(n_freqs)]
    min_mel = hz_to_mel_slaney(0.0)
    max_mel = hz_to_mel_slaney(sr / 2.0)
    mels = [min_mel + (max_mel - min_mel) * i / (n_mels + 1) for i in range(n_mels + 2)]
    mel_f = [mel_to_hz_slaney(m) for m in mels]

    out: list[float] = []
    for i in range(n_mels):
        f_left, f_center, f_right = mel_f[i], mel_f[i + 1], mel_f[i + 2]
        enorm = 2.0 / (f_right - f_left)
        for f in fft_freqs:
            lower = (f - f_left) / (f_center - f_left)
            upper = (f_right - f) / (f_right - f_center)
            w = max(0.0, min(lower, upper)) * enorm
            out.append(w)
    return out


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def export_whisper_vocab(tok_json: Path, out_wvoc: Path) -> None:
    tok = json.loads(tok_json.read_text(encoding="utf-8"))
    u2b = {v: k for k, v in bytes_to_unicode().items()}
    vocab: dict[str, int] = dict(tok["model"]["vocab"])
    added: dict[int, str] = {}
    for item in tok.get("added_tokens", []):
        tid = int(item["id"])
        vocab[item["content"]] = tid
        added[tid] = item["content"]
    vsize = max(vocab.values()) + 1
    pieces: list[bytes] = [b""] * vsize
    for s, tid in vocab.items():
        if tid in added:
            pieces[tid] = s.encode("utf-8")
        else:
            raw = bytearray()
            ok = True
            for ch in s:
                if ch in u2b:
                    raw.append(u2b[ch])
                else:
                    ok = False
                    break
            pieces[tid] = bytes(raw) if ok else s.encode("utf-8")
    buf = bytearray()
    buf += b"WVOC"
    buf += struct.pack(">I", vsize)
    for p in pieces:
        buf += struct.pack(">H", len(p)) + p
    out_wvoc.write_bytes(buf)
    print(f"wrote {out_wvoc} ({len(buf):,} bytes, vocab={vsize})")


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit("usage: export_whisper_assets.py <whisper_tokenizer.json> <out_mel.bin> <out.wvoc>")
    mel = build_whisper_mel_80x201()
    Path(sys.argv[2]).write_bytes(struct.pack(f">{len(mel)}f", *mel))
    print(f"wrote {sys.argv[2]} ({len(mel)*4:,} bytes, 80x201 Slaney mel)")
    export_whisper_vocab(Path(sys.argv[1]), Path(sys.argv[3]))


if __name__ == "__main__":
    main()
