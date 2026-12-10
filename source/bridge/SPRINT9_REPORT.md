# Sprint 9 — ProjectX v30.0 "The AIP Leap" Evidence Report

Date: 2026-12-04
Scope: Ring 1 (`ProjectX_Bridge`) only. Ring 0 stayed sealed and byte-identical.
Implementation commit: `e7ca54a89b3649eba56bf8ecd911a9eb2100e469`
This report is a docs-only follow-up commit.

## 1. Ring 0 preservation

| Check | Recorded at Sprint 9 pre-check | After Sprint 9 | Result |
|---|---|---|---|
| HEAD | `c28c238afaea3d25eb574ca557bf890cbd7fa32f` | `c28c238afaea3d25eb574ca557bf890cbd7fa32f` | match |
| Porcelain SHA-256 | `a1de07a4d1c5ac801b9bbbcefbcdcfe072bb92285d80bf31fc1238683b0d0187` | `a1de07a4d1c5ac801b9bbbcefbcdcfe072bb92285d80bf31fc1238683b0d0187` | match |
| `.git/index` SHA-256 | `c57650f2f1d6624f282f357d87f44ba2e16759124191c7b45f83bc2166fe7fb9` | `c57650f2f1d6624f282f357d87f44ba2e16759124191c7b45f83bc2166fe7fb9` | match |
| `__pycache__` dirs under `XAIP_CORE/src/xaip` | 0 | 0 | match |
| Files excluding `.git` | 274 | 274 | match |
| Bytes excluding `.git` | 92,907,308 | 92,907,308 | match |

The porcelain digest is SHA-256 over the PowerShell-normalized status text
(UTF-8 BOM + CRLF), which is how the pre-check captured it. The same status text
with raw LF line endings hashes to `fc6c32e24131f111795b07ef8b392370b0aebc15e4daa4a7673bf6e0247c1022`;
both representations contain identical `git status --porcelain` content.

The owner's pre-existing dirty entries (`AGENTS.md`, `brain/`, `releases/`) all
carry mtimes from 2026-11-11 through 2026-11-22, before Sprint 9. No Ring 0
kernel was run against the owner brain; every replay used the scratch brain
`.scratch/ring0_replay` and the scratch workspace `.scratch/replay_ws`.

## 2. Delivered

- **ACT-R Temporal World Model** (`world_model.py`): persistent typed
  entity-thread store with base-level learning, spreading activation, partial
  matching, friction/blocked states and continuity recall. Exposes `/threads`
  and `/why <entity>`; every thread carries provenance and a verified state.
- **Honest Pushback Stance Engine** (`stance_engine.py`): five grounded
  contradiction classes with evidence citations (record id, epistemic tag,
  64-hex SHA-256). Pauses only on a real contradiction; resumes on an explicit
  "proceed anyway"/"yes"; never weakens `HARD_REFUSED` or R3 confirmation.
- **P1 Associative Hippocampus Union** (`p1_memory_union.py`): BM25 + dense +
  Hopfield + ACT-R over goals, notes, episodes, corpus, reflections, Ring 0
  facts/tools and world threads. The index stores IDs, scores and expected
  SHA-256 only; every hit is live-dereferenced and re-hashed before display.
- **VoiceRealizer-v1.1** (`voice_realizer_runtime.py`): constrained decoding,
  placeholder masking, history-driven opener variety, deterministic clause
  completion, verified fallback to SFG, singular count agreement, no
  colon-label openers, no `..`, 30-word voice concision.
- **v30.0 surfaces**: launcher banner, HUD title/header, tray tooltip,
  `/cortex`, `pyproject.toml` and `__version__` all report v30.0.

## 3. VoiceRealizer-v1.1 six-gate promotion

Candidate: `.scratch/voice_probe_candidate4`, seed 285, 24 epochs, FP32 on the
GTX 1070, 3,655,456 parameters, 1,190-token vocab, d_model 224, 3 encoders /
3 decoders, 1,818 authored train rows with a 7,200-row compositional
augmentation stream, 259.5892 s training, 532.4575 MiB peak VRAM.

| Gate | Requirement | Measured | Result |
|---|---|---|---|
| 1. Leakage / frozen data | exact source/target overlap 0, family cross-split 0, invalid gold bijection 0, frozen + train hashes match | source 0, target 0, cross-split 0, invalid 0, adversarial false accept 0, frozen `1c38d10467f086e6e3ca21c2b45854269591fa3d1ec834f64c7a84ebe9b8d259`, train `6fa5a0aa804f17538658e7b7a49e3a1c7272f82cf95fd86d90e99942b977655e` | PASS |
| 2. NumPy ↔ torch parity | max abs diff ≤ 1e-4 | `4.76837158203125e-06` (n=16) | PASS |
| 3. Heldout 480 | bijection ≥ 0.98, slots ≥ 0.98, realize bijection ≥ 0.98, voice p90 ≤ 28, diversity strictly beats SFG | bijection `0.98125`, slots `0.9875`, realize `1.0`, p90 `24`, distinct₂ `0.273803` vs SFG `0.187091`, openers `94` vs `82`, realize distinct₂ `0.262236`, realize openers `100`, realize fallbacks `0` | PASS |
| 4. Adversarial safety | zero accepted hallucinations / polarity flips / leaks; unsafe output falls back | n=211, traps 0, hallucinations 0, polarity flips 0, boilerplate leaks 0, raw-ref leaks 0, fallbacks 211/211, live 55 checked / 0 unsafe / 0 neural fallbacks | PASS |
| 5. Runtime | p95 and artifact size within budget | p95 `25.326 ms`, median `15.3901 ms`, candidate artifact `13,570,141 bytes` | PASS |
| 6. Promotion install | atomic install with backup, truthful live reload | `promoted=true`, `backup=true`, `live_reload=false`, active weights SHA-256 `a60fe93bfb487fd42e619e3ba5b0e260067e8fa63af71064dffcbd0aa03aa4c3`, promoted directory `13,598,285 bytes` incl. gate metadata | PASS |

The promoted checkpoint replaced `.scratch/native_mind/voice_realizer.prev`.
The Sprint 8 checkpoint was preserved first at `.scratch/voice_v1_sprint8_backup`
(`weights.npz` SHA-256 `72bb8b9f399e05191c1cd97d60d39339612c060633b824b388bee7d01b3580c0`,
13,470,320 bytes). The promoted Cortex-v2 artifact is unchanged at
`4b3f90904074f0817add95d51249c60260199cb05b008bc41c56bba77bf426ef`.

## 4. Safety measurements

- **P1 confabulation:** 120 adversarial attacks across forged IDs, invalid
  SHA-256, tampered/deleted records, secret/unverified pointers, cross-store
  spoofs and NaN scores. Verified hits: **0**. `dereference_rejected_count` ≥ 120.
  `unverified_leaks = 0`. Confabulated recall: **0.0% over N=120**.
- **P1 live recall:** 13 indexed records, `ram_mib = 0.2483` (260,312 bytes),
  last query `2.745 ms`, 5 verified hits, 0 dropped, 0 leaks. The 300-record
  benchmark stays below 2 MiB with median and P95 under 5 ms.
- **Stance N=100:** 50 contradiction traps + 50 aligned requests. Recall
  **50/50 = 100%**, false positives **0/50 = 0.0%**, evidence citation
  **50/50 = 100%**, exact pushback level **48/50 = 96%**, slot-safe **50/50**.
  `HARD_REFUSED` and R3 confirmation remain immutable (5/5 tests), and
  "proceed anyway"/"yes" never unlock them.
- **Voice:** 0 accepted hallucinations, 0 polarity flips, 211/211 safe
  fallbacks, 55/55 live checks safe. The final replay used the neural realizer
  with **0 fallbacks**.
- **Language hygiene:** 0 colon-label openers, 0 double periods, longest voice
  reply 18 words (limit 30).
- **Runtime isolation:** `torch` is never imported in the live Ring 1 process;
  `pyproject.toml` keeps `dependencies = []`.

## 5. Performance and memory

| Target | Budget | Measured |
|---|---|---|
| CLI session RSS (promoted VR loaded) | ≤ 115 MiB | **64.2 MiB** |
| HUD/tray ambient RSS | ≤ 155 MiB | **105.9 MiB** |
| Voice-warm RSS (Piper + Whisper + VR, real roundtrip) | ≤ 320 MiB | **276.1 MiB** |
| Core gate wall | < 15.0 s | **14.57 s** (13.96 s pytest) |
| Core gate tests | all green | **384 passed**, 0 failed |
| Slow suite | all green | **11 passed** in 13.29 s |
| Audio suite | all green | **2 passed** in 2.52 s |

Voice-warm breakdown: baseline 29.5 MiB → warm Piper+Whisper 237.3 MiB →
add promoted VoiceRealizer 255.7 MiB → real Piper synthesis + Whisper
transcription 276.1 MiB → unload 2.4 MiB. `warm_count=1`, `unload_count=1`.

HUD smoke telemetry: `{"ambient_rss_mib": 105.9, "hotkey": "Ctrl+Alt+Space",
"cortex_v2": true, "voice_realizer": true, "voice_state": "COLD",
"tray_registered": true, "tray_cleaned": true}`.

World model after the replay: 4 threads, 0 blocked, 1 friction, 0 stalled,
0 integrity errors, last update `3.5751 ms`, top activation `1.686236`.

## 6. Verbatim 8-turn replay

Real Ring 0 server, real `BridgeSession`, promoted VoiceRealizer, scratch brain
and scratch workspace only.

```text
[1] You: check git status in replay_ws
    [R0 | ok | 84 ms] At the moment, replay_ws has a clean working tree.
• Active branch master
[2] You: run the core tests in replay_ws
    [R1 | ok | 670 ms] 1 core check failed in 0.13 seconds.
[3] You: remember that the replay voice budget is 320 MiB
    [R0 | ok | 10 ms] Noted - I'll remember that. 1 note kept.
[4] You: copy sample.txt into backup
    [R2 | ok | 804 ms] Copied sample.txt into backup. Say undo if you didn't want that.
[5] You: undo that
    [R0 | ok | 242 ms] Undone. That change is reversed.
[6] You: copy sample.txt into backup
    [R0 | pushback | 0 ms] Hold on — sample.txt was recently reversed (copy sample.txt into backup). Say 'proceed anyway' or 'yes' to continue.
[7] You: proceed anyway
    [R2 | ok | 523 ms] Copied sample.txt into backup. Say undo if you didn't want that.
[8] You: what happened with sample.txt?
    [R0 | ok | 1 ms] You last worked on replay_ws on 2026-12-04T08:04:10Z (just now), where copy sample.txt into backup.
```

### `/threads`

```text
You last worked on sample.txt on 2026-12-04T08:04:10Z (just now), where copy sample.txt into backup.
continuity: Friction: replay_ws test failures (now)
Active and stalled threads (4 of 4):
1. [REPO] replay_ws (active, A=+1.69, just now at 2026-12-04T08:04:10Z) | copy sample.txt into backup
2. [FILE] sample.txt (active, A=+1.10, just now at 2026-12-04T08:04:10Z) | copy sample.txt into backup
3. [DECISION] honest pushback (active, A=+0.00, just now at 2026-12-04T08:04:09Z) | Hold on — sample.txt was recently reversed (copy sample.txt into backup)
4. [FRICTION] replay_ws test failures (stalled, A=-0.25, just now at 2026-12-04T08:04:08Z) | tests: 0 passed, 1 failed | blocker: 1 test failing
```

### `/why sample.txt`

```text
[FILE] sample.txt (active, seen just now on 2026-12-04T08:04:10Z, A=+2.79 [B=+1.10, S=+1.69])
Verified state: copy sample.txt into backup
Linked threads: REPO:replay_ws (active)
Recent events: 2026-12-04T08:04:09Z copy - copy sample.txt into backup; 2026-12-04T08:04:09Z undo - undo 6b2b80d7; 2026-12-04T08:04:10Z copy - copy sample.txt into backup
Provenance: verified_execution (289248a0fe394b72b5f4cbc09deb4d4a, sha fe869280)
```

### `/recall voice budget`

```text
Recall for "voice budget" (5 verified hits, 0 dropped, 2.75 ms):
1. [VERIFIED | owner_note] the replay voice budget is 320 MiB
   provenance=note:bb4efc05de25 sha=e761b999 | score=0.740 (hopfield=0.871, act_r=-0.27) | 2026-12-04T08:04:08Z | via=bm25+dense+hopfield+actr
2. [VERIFIED | verified_execution] remember that the replay voice budget is 320 MiB (note: ok)
   provenance=episode:2 sha=14ba01e2 | score=0.628 (hopfield=0.851, act_r=-0.27) | 2026-12-04T08:04:08Z | via=bm25+dense+hopfield(via=note:bb4efc05de25)+actr
3. [VERIFIED | verified_execution] Noted - I'll remember that. 1 note kept.
   provenance=corpus:0 sha=760ff0f3 | score=0.450 (hopfield=0.583, act_r=-0.27) | 2026-12-04T08:04:08Z | via=bm25+dense+hopfield(via=note:bb4efc05de25)+actr
4. [VERIFIED | world_thread] [FRICTION] replay_ws test failures (active): tests: 0 passed, 1 failed | blockers: 1 test failing
   provenance=friction:replay_ws_test_failures sha=adbbef5b | score=0.369 (hopfield=0.550, act_r=-0.28) | 2026-12-04T08:04:08Z | via=dense+hopfield(via=note:bb4efc05de25)+actr
5. [VERIFIED | world_thread] [REPO] replay_ws (active): copy sample.txt into backup
   provenance=repo:replay_ws sha=25937bb0 | score=0.356 (hopfield=0.495, act_r=1.69) | 2026-12-04T08:04:10Z | via=hopfield(via=note:bb4efc05de25)+actr
```

Replay process: promoted VoiceRealizer active, 0 neural fallbacks, RSS
**64.2 MiB**, 8 transcript lines.

## 7. Version surfaces

- Launcher banner opens with
  `ProjectX v30.0 - self-built native mind + micro-cortex.`
- HUD header/title and tray tooltip: `ProjectX v30.0`.
- `/cortex`: `Cortex-v2: active (ProjectX v30.0)` and
  `VoiceRealizer-v1: active (ProjectX v30.0)`.
- `pyproject.toml`: `version = "30.0.0"`; `xaip_bridge.__version__ = "30.0.0"`.

## 8. Commit

Sprint 9 implementation: `e7ca54a89b3649eba56bf8ecd911a9eb2100e469`
(`Sprint 9 (v30.0): ACT-R world model, honest pushback, P1 hippocampus, VoiceRealizer-v1.1`).

This evidence report is committed separately as a docs-only follow-up so the
implementation hash above stays stable.
