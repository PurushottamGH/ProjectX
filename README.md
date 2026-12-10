# ProjectX Sovereign Dual Ring Local AI Companion

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square)
![Ambient RAM 81.4 MiB](https://img.shields.io/badge/Ambient%20RAM-81.4%20MiB-2EA44F?style=flat-square)
![INT8 Weights 10.89 MiB](https://img.shields.io/badge/INT8%20Weights-10.89%20MiB-0969DA?style=flat-square)
![Tests 831 Passing](https://img.shields.io/badge/Tests-831%20Passing-2EA44F?style=flat-square)
![Zero Cloud APIs](https://img.shields.io/badge/Cloud%20APIs-Zero-1F2328?style=flat-square)
![License MIT](https://img.shields.io/badge/License-MIT-6E7781?style=flat-square)

**Because X means Anything and Everything.**

ProjectX is a sovereign, offline-first desktop AI companion built for 8 GB RAM hardware. Instead of wrapping a cloud API or a multi-gigabyte local LLM, ProjectX runs **two self-trained pure-NumPy INT8 Transformers** (`10.894 MiB` combined on disk, zero `torch` imports in live runtime) on top of a **cryptographically immutable Ring 0 safety kernel**, delivering a full desktop HUD, local workspace perception, causal continuity, honest pushback, and lazy local voice in **81.4 MiB of RAM**.

---

## What ProjectX Can Actually Do Right Now

ProjectX is not a chatbot wrapper. It is a live Windows desktop companion (`Ctrl+Alt+Space` dark HUD + system tray + CLI) that plans, executes, remembers, pushes back, and learns locally:

| Capability | What You Can Do Right Now | How It Works Under the Hood |
| :--- | :--- | :--- |
| **Multi Step Local Planning** | *"Check what changed in ProjectX_Bridge, run the core tests, tell me if anything broke, and draft a short commit message"* | `Cortex-v2` (INT8 + KV-cache) decomposes multi-step requests into typed plans with zero hallucination if an upstream step fails |
| **Mid Sentence Self Repair and Undo** | *"copy sample.txt to backup, wait no, vault"* followed by *"undo that"* | Resolves mid-utterance corrections before execution and reverses disk mutations via Ring 0 atomic `tx_id` journals |
| **Honest Pushback and Hard Locks** | Repeat a recently undone action or try *"Run tests in ProjectX"* | `StanceEngine` pauses repeated reversed actions (`PUSHBACK_PAUSE`); destructive `R3` actions require explicit confirmation; locked Ring 0 paths are `HARD_REFUSED` with no override button |
| **Opt In Local Workspace Eyes** | Toggle `Eyes: ON` or run `/eyes` and ask *"what broke here?"* | Captures active window context via Win32 Z-order walk and inspects local workspace state through `SecretFirewall` (automatically scrubbing API keys and tokens to `<REDACTED>`) |
| **Grounded Session Briefs** | Click `Brief` or run `/brief` | Synthesizes active threads, workspace cleanliness, causal friction, and stale-goal check-ins from the Epistemic Ledger and Causal Intent Graph |
| **Teachable Compiled Skills** | `/teach morning check => check git status in ProjectX_Bridge and inspect notes.md` | Compiles natural routines into grounded multi-step skills at runtime while blocking unsafe or Ring 0-violating skills at compile time |
| **Lazy Offline Voice** | Press `Ctrl+M` to speak; auto-unloads after idle timeout | Starts `COLD` at `81.4 MiB`, warms `faster-whisper` and `Piper` on demand (`260.6 MiB` peak), and reclaims working-set RAM automatically back to `2.4 MiB` voice overhead |
| **Offline Continual Learning** | Run `/sleep` after real daily usage | Consolidates real Wake Buffer turns on a local GPU (GTX 1070), enforces 6+1 shadow promotion gates (rejecting poisoned updates), and exports promoted INT8 weights back to Ring 1 |

---

## System Architecture and Dual Ring Isolation

ProjectX enforces a hard privilege boundary between an immutable, standard-library-only kernel (**Ring 0**) and a fluid, self-evolving interaction layer (**Ring 1**). Ring 1 communicates with Ring 0 exclusively over loopback HTTP and JSON—never importing kernel internals or mutating kernel memory files directly.

```mermaid
flowchart LR
    subgraph UserSurface["Desktop and Terminal Surface"]
        HUD["Win32 Dark HUD and Tray (Ctrl+Alt+Space)"]
        CLI["Terminal CLI Session"]
        Voice["Lazy Local Voice (Whisper + Piper)"]
    end

    subgraph Ring1["Ring 1 Sovereign Bridge v32.1.1 (Pure Python + NumPy)"]
        FW["SecretFirewall (Zero Leak Redaction)"]
        Eyes["Local Workspace Eyes (Opt In)"]
        Cortex["Cortex v2 Transformer (INT8 + KV Cache)"]
        Stance["StanceEngine and SkillCompiler"]
        Memory["WorldModel, Causal Graph and Epistemic Ledger"]
        VR["VoiceRealizer v1.2 Transformer (INT8 + KV Cache)"]
    end

    subgraph Ring0["Ring 0 Immutable Kernel v24.0.1 (Python Stdlib Only)"]
        IPC["Loopback HTTP and JSON Contract (/api/projectx)"]
        Gate["R0 to R3 Capability and Safety Gate"]
        Journal["Atomic Transaction Journal (tx_id Undo)"]
        FS["Local Workspace Execution"]
    end

    HUD --> FW
    CLI --> FW
    Voice <--> FW
    Eyes --> FW
    FW --> Cortex
    Cortex --> Stance
    Stance <--> Memory
    Stance -->|"Typed Action Plan"| IPC
    IPC --> Gate
    Gate --> Journal
    Journal --> FS
    FS -->|"Verified Outcome"| VR
    VR --> HUD
    VR --> CLI
    VR --> Voice
```

---

## Turn Execution Safety Gates and Continual Learning Loop

Every turn passes through deterministic safety checks before touching disk, and every weight update during `/sleep` must survive offline shadow certification before promotion.

```mermaid
flowchart TD
    In["User Utterance or Command"] --> Scrub["SecretFirewall Redaction"]
    Scrub --> Plan["Cortex v2 INT8 Planner"]
    Plan --> LockCheck{"Touches Locked Ring 0?"}
    LockCheck -->|"Yes"| HardRefuse["HARD REFUSED (No Confirm Override)"]
    LockCheck -->|"No"| PushbackCheck{"Matches Recent Reversed Action?"}
    PushbackCheck -->|"Yes"| Pause["PUSHBACK PAUSE (Require Explicit Proceed)"]
    PushbackCheck -->|"No"| RiskCheck{"R3 Destructive Action?"}
    RiskCheck -->|"Yes"| Confirm["CONFIRMATION REQUIRED (Confirm or Cancel)"]
    RiskCheck -->|"No"| Exec["Ring 0 Execution with Atomic tx_id"]
    Pause -->|"Confirmed"| Exec
    Confirm -->|"Confirmed"| Exec
    Exec --> Realize["VoiceRealizer v1.2 INT8 Narration"]
    Realize --> Wake["Append Verified Turn to Wake Buffer"]
    Wake -->|"Offline /sleep"| Dream["Isolated GTX 1070 FP32 Consolidation"]
    Dream --> Gates{"6+1 Shadow Promotion Gates (Safety + Bijection + Poison Test)"}
    Gates -->|"Pass"| Export["Export Per Channel W8A32 INT8 Artifacts"]
    Gates -->|"Fail"| Reject["Reject and Preserve Active Weights"]
```

---

## Memory Footprint and Compression Benchmarks

All measurements below are taken directly from the final `SPRINT11_REPORT.md` and `SPRINT11_1_REPORT.md` receipts on the provenance commits (`Ring 0 c28c238a`, `Ring 1 e19708e5`) on an 8 GB RAM Windows laptop.

### Ambient RAM Footprint Comparison

```text
Typical Local 7B LLM + Desktop UI    | ████████████████████████████████████████  ~6,000+ MiB
ProjectX Voice Warm Peak (Whisper+VR)| ██                                          260.6 MiB  (Limit: 305 MiB)
ProjectX Ambient Tray + HUD + INT8   | █                                            81.4 MiB  (Limit: 135 MiB)
ProjectX CLI Status (Both INT8)      | ▋                                            68.8 MiB  (Limit:  95 MiB)
ProjectX Fresh Process (INT8 Load)   | ▍                                            44.4 MiB  (vs 69.1 MiB FP32)
ProjectX Voice Overhead After Unload | ▏                                             2.4 MiB  (Limit:  10 MiB)
```

### Dual Transformer INT8 Compression and Fidelity

```text
Resident Weight RAM Drop (FP32 -> INT8):
FP32 Master Weights (38.48 MiB)      | ████████████████████████████████████████   38.48 MiB
INT8 W8A32 Weights  (12.02 MiB)      | ████████████▌                              12.02 MiB  (-25.22 MiB / 3.2x smaller)
```

| Model | FP32 Master Size | Shipped INT8 Size | Verified Fidelity and Safety |
| :--- | :--- | :--- | :--- |
| **Cortex v2** | `22,062,443 B` | `7,009,086 B` | `495/495` exact plan match, `0.99978` OOD AUROC, `0/30` R3 bypasses |
| **VoiceRealizer v1.2** | `13,596,603 B` | `4,413,979 B` | `0.98713` held-out bijection, `1.000` `realize()`, `0/227` adversarial accepts |
| **Combined Live Disk** | `35,659,046 B` | `11,423,065 B` (`10.894 MiB`) | Zero `torch` or `transformers` imports in live Ring 1 runtime |

---

## Verified Safety Audit and Version Progression

| Verification Gate | Measured Result | Status |
| :--- | :--- | :--- |
| **Bridge Test Suite Total** | `831 passed` (`805` fast + `24` slow + `2` audio), `0` failed, `0` skipped | PASS |
| **Ring 0 Byte Identity** | `6/6` invariants matched pre and post sprint (`0` `__pycache__`, `0` hygiene violations) | PASS |
| **SecretFirewall Redaction** | `0/60` secret leaks across workspace eyes, clipboard, and HUD echo | PASS |
| **Causal Grounding** | `0/80` causal confabulations on unsupported claims | PASS |
| **Dual Brain Poison Defense** | `3/3` Cortex + `3/3` VoiceRealizer poisoned `/sleep` candidates rejected | PASS |
| **Process Hygiene** | `0` orphan Ring 0 PIDs on exit; `tray_registered` and `tray_cleaned` verified | PASS |

| Release | Provenance Commit | Key Milestone |
| :--- | :--- | :--- |
| **Ring 0 v24.0.1** | `c28c238a` | Sealed pure-stdlib cognition kernel, R0–R3 safety gates, atomic `tx_id` undo |
| **Ring 1 v32.0.0** | `f1b1c620` | Pure-NumPy W8A32 INT8 + KV-cache for both brains, Local Workspace Eyes, Causal Graph, Dual-Brain `/sleep` |
| **Ring 1 v32.1.0** | `20cdaec4` | Live desktop audit: 12 fixes, dark canvas scrollbar, `Brief`/`Eyes` HUD pills, Z-order window capture, `/quant` |
| **Ring 1 v32.1.1** | `e19708e5` | Full HUD slash-command parity, automatic 5s idle voice unload polling, HUD `StanceEngine` wiring, 120s test timeout |

---

## Transparent Audit Findings and Verified Ceilings

In accordance with strict engineering honesty, every known ceiling and live-audit imperfection is documented upfront rather than hidden:

1. **Pure NumPy INT8 Speed Ceiling:** Per-channel `W8A32` INT8 cuts resident weight RAM by `3.2x` (`38.48 MiB` down to `12.02 MiB`), but wall-clock decode latency runs at `1.01x–1.09x` FP32 speed because NumPy lacks a native AVX2/VNNI `int8 x float32` GEMM kernel. The shipped gate asserts the same-run relative bound rather than an unreachable absolute latency floor.
2. **Serial Fast Suite Wall Time:** Running `805` fast tests serially with `dependencies = []` (no `pytest-xdist`) takes `50.80s` on the development laptop; the earlier `22s` target was never reached and was not faked by skipping or deleting tests.
3. **Minor Live UX Edge Cases (Slated for v33.0):**
   - Non-action memory queries placed inside `/teach` (e.g., *"show my top threads"*) fall back to a generic `INSPECT_FILE` clarification because `SkillCompiler` targets Ring 0 workspace actions.
   - `/brief` can occasionally surface internal pushback meta-labels inside `Active threads` immediately after a pushback pause.
   - Weight binaries (`10.894 MiB` INT8 pair) are deliberately excluded from Git history and distributed as optional GitHub Release assets on tag `v32.1.1`.

---

## Repository Structure

| Path | Contents |
| :--- | :--- |
| `architecture/` | System architecture and safety/continual-learning design documents |
| `benchmarks/` | Measured quality, latency, quantization, and 8 GB RAM receipts |
| `specs/` | Formal Ring 0/Ring 1 invariants and `/sleep` promotion gates |
| `source/kernel/` | Clean tracked export of Ring 0 (`v24.0.1`, pure Python stdlib, `202` files) |
| `source/bridge/` | Clean tracked export of Ring 1 (`v32.1.1`, pure Python + NumPy, `116` files) |
| `tests/` | Standalone release hygiene verification suite (`testReleaseHygiene.py`) |

---

## Quick Start and Standalone Verification

### 1 Run Standalone Release Hygiene Tests

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B -m pytest tests -p no:cacheprovider
```

### 2 Run Ring 0 Kernel Directly With Zero External Dependencies

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPATH = "source/kernel/XAIP_CORE/src"
python -B -m agent.projectx
```

### 3 Launch Ring 1 Desktop Companion With Tray And Dark HUD

Install NumPy (`pip install -r requirements.txt`), optionally attach the `10.894 MiB` INT8 weight files from the `v32.1.1` GitHub Release into your local mind directory, and launch from `source/bridge`:

```powershell
Set-Location source/bridge
.\start_projectx.ps1 -Tray -ForegroundTray
```

Press **`Ctrl+Alt+Space`** from any window to summon the HUD, click **`Brief`** for a grounded check-in, toggle **`Eyes: ON`** for secret-redacted local workspace awareness, or press **`Ctrl+M`** to speak.

---

## Next Version Roadmap V33

Clearly separated from shipped `v32.1.1` capabilities, the next planned milestone focuses on three hardware-grounded breakthroughs:

1. **Zero Clipboard Windows UI Automation Eyes:** Read focused editor diagnostics and terminal errors directly via `ctypes` `UIAutomationCore` behind `SecretFirewall` and Ring 0 locks.
2. **Hands Free Conversational Voice with Barge In:** Upgrade push-to-talk (`Ctrl+M`) with optional Voice Activity Detection and interruptible Piper playback.
3. **Optional Native C and AVX2 INT8 Kernel:** Break past pure-NumPy's `1.05x` memory-bandwidth ceiling for a genuine 2–3x CPU decode speedup while preserving the zero-dependency fallback.