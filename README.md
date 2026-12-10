# ProjectX Release Overview

ProjectX is a native local personal companion. Its motto is Because X means Anything and Everything.

This repository is a standalone release packaging of two rings that were developed and verified separately:

| Ring | Version | Provenance commit | Role |
| --- | --- | --- | --- |
| Ring 0 kernel | 24.0.1 | c28c238afaea3d25eb574ca557bf890cbd7fa32f | Sealed cognition kernel, pure Python standard library |
| Ring 1 bridge | 32.1.1 | e19708e5b392b0dfda13511964440ad854e3d7c9 | Interaction layer with native mind, desktop HUD and voice |

## What ProjectX Is

Ring 0 is the sealed kernel. It runs entirely locally with no third party runtime dependencies, no downloaded model weights and no external inference service. Its public entry points are the Python module agent.projectx, the xaip projectx command and the HTTP route /api/projectx.

Ring 1 is the fluid interaction layer. It reaches Ring 0 only over loopback HTTP and JSON. It does not import kernel code to obtain behaviour, does not write kernel memory files directly and does not add routes or semantics to the kernel. Every capability it exposes already exists in the kernel contract.

The live mind is local. Intent comes from models trained from scratch on local data and exported to NumPy artifacts. The shipped process imports neither torch nor transformers. Training code that needs torch runs only in an isolated trainer subprocess.

## Repository Layout

| Path | Contents |
| --- | --- |
| architecture | System architecture and safety design documents |
| benchmarks | Measured quality, latency and memory results |
| specs | Invariants and promotion gates |
| source/kernel | Clean export of Ring 0 at the provenance commit above |
| source/bridge | Clean export of Ring 1 at the provenance commit above |
| tests | Release hygiene tests for this packaging |

## Verified Release Numbers

Every number in this table is taken from the final Sprint 11 and Sprint 11.1 reports of Ring 1, measured on the provenance commits.

| Measurement | Verified value |
| --- | --- |
| Bridge test total at v32.1.1 | 831 tests = 805 fast + 24 slow + 2 audio, all passing |
| Fast suite | 805 passed, 26 deselected, exit 0 |
| Combined INT8 weights on disk | 11,423,065 bytes = 10.894 MiB |
| Cortex INT8 weights | 7,009,086 bytes, FP32 master unchanged at 22,062,443 bytes |
| VoiceRealizer INT8 weights | 4,413,979 bytes, FP32 master unchanged at 13,596,603 bytes |
| Resident weight RAM FP32 to INT8 | 38,480,524 bytes down to 12,022,424 bytes, a 25.22 MiB drop |
| Fresh process RSS FP32 to INT8 | 69.1 MiB down to 44.4 MiB |
| Ambient tray and HUD RSS | 81.4 MiB against a 135 MiB limit |
| CLI status RSS | 68.8 MiB against a 95 MiB limit |
| Voice warm peak RSS | 260.6 MiB against a 305 MiB limit, falling to 2.4 MiB after unload |
| Kernel invariants | 6 of 6 passing at both sprint starts and ends |

## How To Run

The kernel needs Python 3.11 and nothing else:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B -m agent.projectx
```

The bridge needs Python 3.11 with NumPy available in its own virtual environment, because live inference is pure Python plus NumPy while the kernel itself stays standard library only. Start it from the bridge launcher script inside source/bridge. Ring 0 must be running first, or the launcher boots an owned kernel child and stops only that child on exit.

Run the release hygiene tests from the repository root:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B -m pytest tests -p no:cacheprovider
```

## What Is Not In This Repository

This packaging deliberately ships no model weight binaries, no personal memory data and no historical evidence archives.

| Excluded material | Reason |
| --- | --- |
| INT8 and FP32 weight files totalling 11,423,065 INT8 bytes | Provided separately as an optional GitHub Release asset |
| Kernel brain directory with 13 tracked files | Personal runtime memory, not source code |
| Kernel releases directory and evidence archives | Historical receipts totalling 58,755,960 excluded bytes including the largest single archive at 25,009,964 bytes |

The source export contains 202 kernel files and 116 bridge files. Personal absolute paths found in the original documents and launcher scripts were scrubbed in 26 copied text files. No copied file is a weight binary, and the largest shipped file is 1,267,557 bytes.

## Reading Guide

Start with the architecture documents for how the two rings fit together and how safety is enforced. Read the benchmark documents for the measured gates and the honestly recorded negatives. Read the specification document for the invariants that must hold before any future promotion.

## Honest Negatives

Two targets from the original sprints were not reachable on the development laptop and are recorded rather than hidden. The 22 second fast gate target was never reached because the legacy suite alone exceeded it. Absolute INT8 latency bounds sat below the memory bandwidth floor of the machine, so the shipped gate asserts the same run relative bound instead. Neither gate was weakened to approach its target.
