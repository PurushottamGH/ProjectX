# ProjectX_Bridge — Ring 1

The fluid interaction layer for ProjectX v32.1.1.

Ring 1 sits **outside** the sealed Ring 0 repository. It never imports `xaip.*`
to obtain behaviour, never writes `brain/` or `recovery/`, and speaks to the
kernel only over loopback HTTP/JSON. Every capability it exposes already exists
in the Ring 0 API contract.

## The mind is mine

The live launcher uses **no external APIs, no downloaded weights and no
borrowed model**. The conversational mind is pure Python 3.11 + `numpy`, reading
only verified local state: goals, notes, episodes, reflections, files and
read-only git state across watched projects. Retrieval is a hand-built BM25 +
character n-gram engine.

The optional intent micro-cortex is trained from scratch on the local GTX 1070
and exported to a <4 MiB pure-NumPy artifact. It never executes anything: it
only proposes a calibrated intent, and `blast_gate.py` still decides the
Blast-Radius Ring.

| Module | Job |
|---|---|
| `xaip_client.py` | exact loopback wire contract, capability bootstrap, bounded retries |
| `launcher.py` | one-command two-ring boot, owned-kernel shutdown, attach-only mode |
| `fuzzy_router.py` | zero-syntax parsing, self-repair, grounding, habits, learned aliases |
| `blast_gate.py` | R0–R3 physics; read-only repos and R3 never auto-execute |
| `win32_context.py` | pure-`ctypes` foreground window, clipboard, bounded index |
| `native_memory.py` | goals, notes, aliases, episodes, corpus (atomic + SHA-256) |
| `local_retriever.py` | BM25 + char 3–4 gram TF-IDF cosine + recency |
| `workspace_registry.py` | bounded R0 multi-repo git, TTL snapshots, cross-repo search |
| `code_inspector.py` | bounded diff, commit and line-numbered read-only code eyes |
| `wake_sleep.py` | reflection, goal drift, alias candidates, corpus telemetry |
| `cortex_data.py` | versioned, family-disjoint intent dataset and leakage audit |
| `micro_cortex.py` | pure-NumPy inference, calibrated abstention, no execution |
| `native_mind.py` | presence, goals, focus, reflection, repos, code turns, teaching |
| `habit_compiler.py` | verified resolution → local reflex; never burns Ring 0 slots |
| `cortex.py` | **opt-in only** OpenAI-compatible + Gemini + offline fallback |
| `symbolic_masker.py` | T0/T1/T2 de-identification with exact local rehydration |
| `voice_io.py` | Piper CPU TTS + faster-whisper `tiny.en`, warm barge-in |
| `world_model.py` | persistent ACT-R entity-thread model, `/threads`, `/why` |
| `stance_engine.py` | evidence-cited contradiction detection and honest pushback |
| `p1_memory_union.py` | associative hippocampus over local stores, `/recall` |
| `voice_realizer_runtime.py` | VoiceRealizer-v1.2 constrained neural realization |
| `voice_realizer_promotion.py` | six-gate shadow evaluation and atomic promotion |
| `live_chat.py` | session, tiered routing, slash commands, startup brief |

### Routing and developer hands

Active confirmations and teaching answers, explicit learned phrases, and
unambiguous workspace commands are handled immediately. Natural language passes
through the self-trained micro-cortex before loose rules. High-confidence
predictions need grounded entities and a gate decision before dispatch. A
moderate prediction asks one non-sticky question.

Compound turns can produce an XAIP-Plan-v1 action DAG. A diagnosis can reference
a preceding test run and a commit draft can reference both a diff and a test
run from the same repository. The plan gate checks every step before dispatch.
Leading safe steps keep their results when an R3 step stops the plan.

The wrapper grants developer hands to ProjectX_Bridge using the explicit
`:dev` watch suffix. Opt in only for repositories whose test code you trust.
Developer hands run a fixed core pytest command in the selected repository and
use sidecar scratch for pytest and staged drafts. AST search reads bounded
Python source. ProjectX and XAIP_CORE remain permanently R0, including when a
watch name or active-root configuration changes. A developer-hands grant leaves
working-tree mutations exclusive to the existing active writable workspace.

## Launch

Ring 0 must be running. One command boots it if needed:

```powershell
.\start_projectx.ps1
```

or directly:

```powershell
& 'python.exe' -m xaip_bridge.launcher --root 'Desktop\ProjectX_VoiceTest' --watch 'ProjectX=Documents\ProjectX:ro' --watch 'ProjectX_Bridge=Documents\ProjectX_Bridge:dev' --voice --speak
```

The launcher attaches to an existing Ring 0 or starts its own with `-B` and
`PYTHONDONTWRITEBYTECODE=1`. It stops only the child it started.

## Slash commands

```
/goals  /remember  /timeline  /teach
/reflect                      Wake-Sleep digest
/repos                        dynamic R0 git table
/diff <repo>                  bounded diff stat + preview
/read <repo> <path> [a-b]     line-numbered read-only view
/run-tests <repo>             run the allowlisted core pytest suite
/search-code <repo> <symbol>  search Python definitions and call sites
/stage [draft]                list or view sidecar drafts
/cortex                       model and last shadow metrics
/retrain --model micro|cortex_v2  train and shadow-check a local candidate
/watch list|add|remove        watched projects
/brief                        four-surface session brief
/eyes [on|off|status|inspect] opt-in read-only workspace inspection
/voice warm|unload            voice model lifecycle
/mode /context /habits /status
/quit
```

## Retraining and shadow evaluation

The isolated trainer can build either the micro-cortex or the Cortex-v2
4-encoder, 3-decoder pointer-copy model from local data. The live process runs
NumPy inference. An admitted Cortex-v2 model proposes typed action DAGs and
the independent blast gate checks authorization. The micro-cortex remains
available as the fallback.

```powershell
& 'python.exe' -B scripts/asr_roundtrip.py
& 'python.exe' -B -m xaip_bridge.promotion_gate --model cortex_v2
& 'python.exe' -B -m xaip_bridge.promotion_gate --model micro
```

CUDA on the GTX 1070 is the default. `--cpu` explicitly selects CPU
training. The acoustic command uses the local Piper and Whisper weights to
record a calibration confusion table and a separate held-out transcript set.
A candidate must pass all six shadow gates before it can become active.
The reports and rejected checkpoints stay under the ignored mind directory.

The terminal shows a grounded summary with details where available. Spoken
DAG replies use the same execution evidence with a 30-word cap. To print the
voice transcript and step outcomes, launch with `-TraceVoice`.

## Sprint 9 — v30.0 "The AIP Leap"

Ring 1 now carries a persistent ACT-R world model, an honest-pushback stance
engine, an associative P1 memory union, and VoiceRealizer-v1.2. All four are
local and inspectable:

- `/threads` lists active and stalled entity threads with ACT-R activation.
- `/why <entity>` shows the verified state, linked threads, recent events and
  provenance SHA.
- `/recall <query>` returns only live-dereferenced, SHA-256-verified records;
  every hit carries its provenance and retrieval path.
- Pushback pauses a contradiction with cited evidence and resumes only on an
  explicit "proceed anyway"/"yes". `HARD_REFUSED` and R3 confirmation are
  immutable.
- VoiceRealizer-v1.2 is promoted only after six shadow gates and falls back to
  the deterministic SFG realizer on any unsafe or unverified output.

Measured budgets on the 8 GB laptop: CLI 64.2 MiB, HUD/tray ambient 105.9 MiB,
voice-warm 276.1 MiB (limits 115 / 155 / 320 MiB). The core gate is under
15 seconds wall. Exact numbers, the six-gate table and the verbatim replay are
in `SPRINT9_REPORT.md`.

## Sprint 11.1.1 — v32.1.1 "Live Desktop Bug-Fix Patch"

- Full slash-command parity in the HUD through the shared dispatcher
  (`/teach`, `/skills`, `/sleep[ status|rollback]`, `/causes`, …) on the
  background worker; deictic eyes/brief phrases routed in `BridgeSession` too.
- Automatic voice idle unload polling in the HUD/tray loop
  (`maybe_unload_idle()`) so WARM drops to COLD after the idle timeout.
- HUD session now wires P1MemoryUnion + StanceEngine + SleepConsolidator
  (pushback/`/recall`/`/sleep` were silently absent in the HUD before).
- Core-test runner timeout 30 s → 120 s (injectable).
- Bare `cancel`/`nevermind` with nothing pending is a crisp no-op.
- Badge colors: ERROR/BLOCKED dark red (never green), CONFIRM/PUSHBACK amber,
  THINKING/WARMING muted blue; bulleted replies break after `ProjectX:`.
- Evidence: `SPRINT11_1_REPORT.md` (addendum).

## Sprint 11.1 — v32.1 "Live Audit, Defect Fixes & Desktop HUD Craft"

- Dark canvas scrollbar (slate thumb on near-black track) replacing the
  bright-white native `tk.Scrollbar`, with drag/page/mousewheel sync.
- `Brief` and `Eyes: OFF/ON` pills in the HUD action bar (opt-in default OFF,
  one shared `WorkspaceEyes` synced with `/eyes` and deictic queries).
- Grounded startup card + never-submitted input placeholder; INT8 precision
  (`cortex_v2·INT8 | VR1·INT8`) in the header.
- Robust external-window capture: Z-order walk past the HUD's own HWND and
  `Shell_TrayWnd` so `Active:` names the real app behind the HUD.
- Colored transcript tags for user/reply/PUSHBACK/R3/HARD_REFUSED/`[REDACTED]`.
- Deictic routing: `"what broke here?"`/`"explain this error"` inspect via
  Workspace Eyes; `"brief me"`/`"what should I do next?"` show the brief.
- Evidence: `SPRINT11_1_REPORT.md`.

## Sprint 11 — v32.0 "The Sovereign Mind"

The native mind is now quantized, cached and correctable entirely offline:

- **INT8 + KV-cache dual core.** Cortex-v2 and VoiceRealizer run INT8 weights
  (10.9 MiB combined, down from ~35.7 MiB of FP32) with a persistent decoder
  slab and per-layer K/V cache. The FP32 master checkpoints stay on disk;
  promotion writes `weights_int8.npz` beside `weights.npz`, and a missing or
  SHA-mismatched INT8 file falls back to FP32 instead of failing.
- **Workspace Eyes.** `/eyes on` opts into a read-only snapshot of watched
  repositories, clipboard and recent edits. Secrets are scrubbed before any
  text is stored, and Ring 0 paths are never inspected.
- **Dual-brain certified sleep.** `SleepConsolidator` trains both candidates,
  runs gates 1–7 on each, writes pre-sleep backups and promotes both brains
  atomically. Any failed gate keeps the live weights byte-identical; `rollback`
  restores either brain or both.
- **Causal intent graph.** Observed transitions (`EDITED_FILE -> TEST_FAILED`,
  `ACTION_EXECUTED -> ACTION_REVERSED`, ...) persist as SHA-256-provenanced
  edges and are re-verified before they enter `/brief` or `/why`.
- **Epistemic ledger.** Accepted/overridden pushbacks, engaged/dismissed
  heartbeats, sleep outcomes and corrections are recorded per class with O(1)
  bounds so the companion can calibrate its own confidence.

Live inference stays pure Python 3.11 + NumPy: `torch` and `transformers` are
never imported by the shipped process. Measured budgets on this 8 GB laptop are
in `SPRINT11_REPORT.md`.

## Memory

```
goals.json  notes.json  aliases.json  workspaces.json  reflections.json
episodes.jsonl  corpus.jsonl
micro_cortex.npz  micro_cortex_meta.json  last_retrain.json
```

JSON stores are atomic (temp → `fsync` → `os.replace`) with SHA-256 digests.
Corpus rows redact credential-shaped hex before storage.

## Test gate

```powershell
& 'python.exe' -B -m pytest -m "not audio and not slow" -p no:cacheprovider
```

The core gate targets under 15 seconds wall time. Run the real Git subprocess
checks and the checkpoint replay with `-m slow`. Real Piper → WAV →
faster-whisper loopback runs under `-m audio`. All three suites must stay
fully green; the core gate never weakens a test to hit its wall target.
