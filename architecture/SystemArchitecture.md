# System Architecture

## Two Ring Overview

ProjectX is split into two rings with a hard boundary between them.

Ring 0 is the sealed kernel at version 24.0.1. It lives in source/kernel and is the only cognition and runtime surface of the kernel. It is pure Python 3.11 standard library with an empty runtime dependency list. It uses no third party language models, no downloaded weights and no external inference service.

Ring 1 is the companion layer at version 32.1.1. It lives in source/bridge. It provides speech, presence, desktop HUD and workspace conversation. It runs from its own virtual environment and is never installed into the interpreter that runs the kernel.

## Boundary Rules

Ring 1 reaches Ring 0 only over loopback HTTP and JSON on 127.0.0.1. It never imports kernel modules to obtain behaviour. It never writes kernel memory or recovery storage directly. It adds no routes, fields or semantics to the kernel contract.

The kernel public entry points are the Python module agent.projectx, the xaip projectx command and the HTTP route /api/projectx.

## Kernel Responsibilities

The kernel owns authenticated transactions with undo receipts, persistent memory with integrity protection, planning with verified evidence and the local execution gate. Cognition and planning code access environment operations only through approved facades. Learning data is authored curriculum, verified local experience, owner corrections and explicitly selected local files.

## Bridge Responsibilities

The bridge owns conversation routing, desktop presence and local observation. Its main surfaces are the following.

| Surface | Job |
| --- | --- |
| HTTP client | Exact loopback wire contract with capability bootstrap and bounded retries |
| Launcher | One command two ring boot with owned kernel shutdown |
| Fuzzy router | Zero syntax parsing, self repair, grounding and learned aliases |
| Blast gate | Blast radius classification before any action runs |
| Native memory | Goals, notes, aliases, episodes and corpus with atomic writes and SHA 256 digests |
| Local retriever | BM25 plus character n gram retrieval with recency |
| Workspace registry | Bounded read only git snapshots across watched repositories |
| Cortex runtime | Self trained intent and action proposal models with calibrated abstention |
| Voice runtime | Local speech synthesis, transcription, warm lifecycle and idle unload |
| World model | Persistent entity threads with verified provenance |
| Stance engine | Evidence cited contradiction detection and honest pushback |
| P1 memory union | Associative recall over local stores with live dereferencing |
| Causal graph | Typed intent edges re verified by hash before use |
| Epistemic ledger | Bounded calibration counters for pushback, nudges, sleep and corrections |

## Inference Isolation

Live inference is pure Python plus NumPy. The shipped bridge process records torch imported as false and transformers imported as false. Torch is imported only inside the isolated trainer subprocess during sleep consolidation and retraining. A candidate model must pass shadow promotion gates before it can become active, and the previous promoted weights remain byte identical when any gate fails.

## Data Flow For One Turn

A user turn enters the bridge router. The router proposes an intent from grounded local entities. The blast gate classifies the action. Read only work runs immediately. Reversible work executes through the kernel and returns an authenticated transaction identifier that enables conversational undo. Irreversible work stops at a hard confirmation lock. Replies are grounded in verified local state and secrets are scrubbed before storage or display.
