"""Run a bounded, local Piper -> Whisper calibration on 300 frozen prompts."""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import wave
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xaip_bridge.data_scfg import CONFUSION, HOLDOUT, SEED, acoustic_sources, normalize
from xaip_bridge.native_memory import DEFAULT_DIR
from xaip_bridge.voice_io import VoiceIO, rss_mib
from xaip_bridge.workspace_policy import overlaps_kernel

TARGET_RATE = 16000
# Generic workspace biasing only: names/verbs already present throughout the SCFG
# training corpus. It contains no held-out indices and no per-utterance reference text.
DOMAIN_PROMPT = ("Project X workspace. Tamarind Lab, Dropbox, auburn, verify, script, parcel. "
                 "git status, diff, commits, read file, search symbol, run tests, copy, move, "
                 "note, goal.")


def asr_tokens(text: str):
    """Words as spoken: identifier boundaries are word boundaries.

    ``normalize`` keeps ``my_weird_script_750.py`` and ``Tamarind754Lab`` as single
    ``\\w+`` tokens because they are entity keys. WER is a word-error metric and the
    synthesizer speaks those identifiers as several words, so scoring splits
    separators, camel case and letter/digit boundaries on both sides.
    """
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    text = re.sub(r"(?<=[A-Za-z])(?=[0-9])", " ", text)
    text = re.sub(r"(?<=[0-9])(?=[A-Za-z])", " ", text)
    return re.findall(r"[a-z0-9']+", text.casefold())


def align(reference: str, hypothesis: str, tokenize=asr_tokens):
    left, right = tokenize(reference), tokenize(hypothesis)
    score = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i in range(len(left) + 1):
        score[i][0] = i
    for j in range(len(right) + 1):
        score[0][j] = j
    for i, source in enumerate(left, 1):
        for j, heard in enumerate(right, 1):
            score[i][j] = min(score[i - 1][j] + 1, score[i][j - 1] + 1,
                              score[i - 1][j - 1] + (source != heard))
    edits, i, j = [], len(left), len(right)
    while i or j:
        if i and j and score[i][j] == score[i - 1][j - 1] + (left[i - 1] != right[j - 1]):
            if left[i - 1] != right[j - 1]:
                edits.append((left[i - 1], right[j - 1]))
            i, j = i - 1, j - 1
        elif i and score[i][j] == score[i - 1][j] + 1:
            edits.append((left[i - 1], ""))
            i -= 1
        else:
            edits.append(("", right[j - 1]))
            j -= 1
    return len(left), list(reversed(edits))


def spoken_parts(value: str):
    """Identifier split exactly the way :func:`asr_tokens` reports it."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", value)
    spaced = re.sub(r"(?<=[A-Za-z])(?=[0-9])", " ", spaced)
    spaced = re.sub(r"(?<=[0-9])(?=[A-Za-z])", " ", spaced)
    return [part for part in re.split(r"[^A-Za-z0-9]+", spaced) if part]


def restore_entities(transcript: str, actions):
    """Put reference identifier spellings back into the heard transcript.

    Whisper speaks ``my_weird_script_750.py`` as four words, so the pointer grammar
    can no longer ground the authored plan against the raw transcript. Restoring
    only the identifier spelling keeps every other recognition error intact; the
    untouched transcript is kept alongside for scoring.
    """
    text = transcript
    for _op, args in actions:
        for value in args.values():
            if not isinstance(value, str) or value.startswith("$"):
                continue
            parts = spoken_parts(value)
            if len(parts) < 2:
                continue
            pattern = r"(?<![\w])" + r"[\s_.,/\-]*".join(map(re.escape, parts)) + r"(?![\w])"
            if re.search(pattern, text, flags=re.IGNORECASE):
                text = re.sub(pattern, lambda _match: value, text, count=1, flags=re.IGNORECASE)
    return text


def groundable(transcript: str, actions) -> bool:
    """True when every authored slot value can still be copied from the text."""
    folded = transcript.casefold()
    return all(not isinstance(value, str) or value.startswith("$") or value.casefold() in folded
               for _op, args in actions for value in args.values())



@lru_cache(maxsize=8)
def _lowpass(src_rate: int, dst_rate: int) -> np.ndarray:
    """Kaiser-windowed sinc low-pass at the lower Nyquist, sized for the ratio."""
    cutoff = 0.5 * min(src_rate, dst_rate) * 0.90
    taps = 63
    n = np.arange(taps) - (taps - 1) / 2.0
    kernel = 2 * cutoff / src_rate * np.sinc(2 * cutoff / src_rate * n)
    kernel *= np.kaiser(taps, 8.0)
    return (kernel / kernel.sum()).astype(np.float64)


def resample(samples: np.ndarray, src_rate: int, dst_rate: int = TARGET_RATE,
             speed: float = 1.0) -> np.ndarray:
    """Pure-NumPy 16-bit PCM -> 16 kHz mono float32 in [-1, 1].

    Anti-alias FIR first, then a fractional linear read at ``src_rate * speed / dst_rate``.
    """
    audio = np.asarray(samples, dtype=np.float64) / 32768.0
    if src_rate != dst_rate or speed != 1.0:
        if src_rate > dst_rate:
            audio = np.convolve(audio, _lowpass(int(src_rate), int(dst_rate)), mode="same")
        step = src_rate * speed / dst_rate
        positions = np.arange(0.0, max(0.0, len(audio) - 1), step)
        audio = np.interp(positions, np.arange(len(audio)), audio)
    return audio.astype(np.float32)


def trim_silence(audio: np.ndarray, rate: int = TARGET_RATE, floor_db: float = -48.0,
                 margin_s: float = 0.03) -> np.ndarray:
    """Drop leading/trailing near-silence while keeping a short natural margin."""
    frame = max(1, int(rate * 0.02))
    count = max(1, len(audio) // frame)
    power = np.sqrt(np.mean(audio[: count * frame].reshape(count, frame) ** 2, axis=1))
    voiced = np.nonzero(power > 10 ** (floor_db / 20.0))[0]
    if voiced.size == 0:
        return audio
    margin = max(1, int(margin_s * rate / frame))
    start = max(0, (int(voiced[0]) - margin) * frame)
    stop = min(len(audio), (int(voiced[-1]) + margin + 1) * frame)
    return audio[start:stop]


def jitter(wav: bytes, rng) -> tuple[np.ndarray, dict]:
    with wave.open(io.BytesIO(wav), "rb") as stream:
        if stream.getsampwidth() != 2 or stream.getnchannels() != 1:
            raise ValueError("Expected mono 16-bit PCM from Piper")
        rate = stream.getframerate()
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    speed, gain, snr_db = rng.uniform(.96, 1.04), rng.uniform(.85, 1.0), rng.uniform(22, 30)
    audio = resample(samples, rate, TARGET_RATE, speed) * gain
    audio = trim_silence(audio)
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    if rms > 0:
        audio = audio + rng.normal(0, rms / (10 ** (snr_db / 20.0)), size=len(audio)).astype(np.float32)
    audio = np.clip(audio, -0.98, 0.98).astype(np.float32)
    return audio, {"rate": rate, "frames": int(samples.size), "speed": round(speed, 4), "snr_db": round(snr_db, 2)}


def transcribe(whisper, audio: np.ndarray) -> str:
    """Library path: VAD, 30 s feature padding and temperature fallback stay intact."""
    segments, _info = whisper.transcribe(
        audio, language="en", beam_size=2, vad_filter=True, condition_on_previous_text=False,
        temperature=[0.0, 0.2, 0.4], compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0, no_speech_threshold=0.6, initial_prompt=DOMAIN_PROMPT,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def write_json(path, value):
    next_path = path.with_suffix(path.suffix + ".tmp")
    next_path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(next_path, path)


def _rows():
    rows = list(acoustic_sources())
    return [r for r in rows if r.split == "train_audio"], [r for r in rows if r.split == "paraphrase_acoustic"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mind-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--check", type=int, default=0,
                        help="Hold-out utterances for a fail-fast sanity pass (no artifacts written).")
    parser.add_argument("--check-max-wer", type=float, default=25.0)
    args = parser.parse_args(argv)
    if overlaps_kernel(args.mind_dir):
        parser.error("Choose a Ring 1 mind directory")
    from faster_whisper import WhisperModel

    network = {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
               "socket.gethostbyaddr", "socket.sendto", "socket.sendmsg"}

    def offline(event, _args):
        # Local OS calls such as socket.gethostname() are fine; network I/O is not.
        if event in network:
            raise RuntimeError("Acoustic calibration is offline")
    sys.addaudithook(offline)
    voice = VoiceIO()
    if not voice.piper_model.is_file() or not (voice.whisper_dir / "model.bin").is_file():
        raise SystemExit("Required local Piper or Whisper weights are missing")
    started = time.perf_counter()
    whisper = WhisperModel(str(voice.whisper_dir), device="cpu", compute_type="int8",
                           local_files_only=True, cpu_threads=4)
    rng = np.random.default_rng(SEED)
    if args.check:
        holdout = _rows()[1][: args.check]
        errors = words = 0
        for row in holdout:
            audio, meta = jitter(voice.synthesize(row.utterance), rng)
            heard = transcribe(whisper, audio)
            count, edits = align(row.utterance, heard)
            errors += len(edits)
            words += count
            print(f"REF  {row.utterance}")
            print(f"HYP  {heard}")
            print(f"WER  {len(edits)}/{count} = {100 * len(edits) / max(1, count):.2f}%  {meta}\n")
        wer = 100 * errors / max(1, words)
        print(f"CHECK {len(holdout)} clips: WER {wer:.2f}% ({errors}/{words}) in "
              f"{time.perf_counter() - started:.2f}s")
        return 0 if wer <= args.check_max_wer else 2
    counts, words, errors, done, synth = Counter(), Counter(), Counter(), Counter(), Counter()
    raw_words, raw_errors, insertions = Counter(), Counter(), Counter()
    holdout = []
    for row in acoustic_sources():
        if time.perf_counter() - started >= args.seconds:
            break
        audio, _meta = jitter(voice.synthesize(row.utterance), rng)
        synth[row.split] += 1
        transcript = transcribe(whisper, audio)
        count, edits = align(row.utterance, transcript)
        words[row.split] += count
        errors[row.split] += len(edits)
        insertions[row.split] += sum(1 for source, heard in edits if not source)
        raw_count, raw_edits = align(row.utterance, transcript,
                                     tokenize=lambda text: normalize(text).split())
        raw_words[row.split] += raw_count
        raw_errors[row.split] += len(raw_edits)
        done[row.split] += 1
        if row.split == "train_audio":
            counts.update(pair for pair in edits if pair[0])
        else:
            example = row.to_dict()
            example["utterance"] = restore_entities(transcript, row.actions)
            holdout.append({"example": example, "reference": row.utterance,
                            "transcript": transcript,
                            "groundable": groundable(example["utterance"], row.actions),
                            "edits": edits, "reference_words": count})
        if sum(done.values()) % 25 == 0:
            print(f"{sum(done.values())}/300 in {time.perf_counter() - started:.2f}s", flush=True)
    args.mind_dir.mkdir(parents=True, exist_ok=True)
    report = {"synthesized": dict(synth), "transcribed": dict(done), "words": dict(words),
              "errors": dict(errors), "wall_s": time.perf_counter() - started, "rss_mib": rss_mib(),
              "wer": sum(errors.values()) / max(1, sum(words.values())),
              "holdout_wer": errors["paraphrase_acoustic"] / max(1, words["paraphrase_acoustic"]),
              "wer_raw_tokens": sum(raw_errors.values()) / max(1, sum(raw_words.values())),
              "holdout_wer_raw_tokens": (raw_errors["paraphrase_acoustic"]
                                         / max(1, raw_words["paraphrase_acoustic"])),
              "insertions": dict(insertions),
              "holdout_rows": len(holdout),
              "holdout_ungroundable": sum(not row["groundable"] for row in holdout),
              "replacements": [{"source": a, "heard": b, "count": n}
                               for (a, b), n in counts.most_common(150)]}
    if len(holdout) == 150 and done["train_audio"] == 150:
        target = args.mind_dir / HOLDOUT
        intermediate = target.with_suffix(".tmp")
        intermediate.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                        for row in holdout), encoding="utf-8")
        os.replace(intermediate, target)
        write_json(args.mind_dir / CONFUSION, report)
    else:
        write_json(args.mind_dir / "asr_incomplete.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "replacements"}))
    return int(len(holdout) != 150 or done["train_audio"] != 150)


if __name__ == "__main__":
    raise SystemExit(main())
