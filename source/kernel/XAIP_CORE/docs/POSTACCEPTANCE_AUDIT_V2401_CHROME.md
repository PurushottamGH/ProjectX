# v24.0.1 patch-release audit and Chrome 157 freeze

Status: frozen evaluator input for the once-only v24.0.1 Chrome check.
Date: 2026-11-20.
Base release: v24.0.0, commit/tag `63829187f0298b418df9727d211a0e9d7d972741`, immutable.
Installed release at freeze time: 24.0.0. Target patch release: 24.0.1.

## Authorized release delta

Runtime logic changed in exactly one file:

- `XAIP_CORE/src/xaip/environment/computer_control.py` lines 404 and 426:
  `410` -> `650` in the transient whole-tree file reservation and scan guard.
  No other runtime logic, API, privacy, owner-edit conflict, Undo or security
  assertion changed.

Version metadata changed in exactly two declarations:

- `XAIP_CORE/pyproject.toml`: `24.0.0` -> `24.0.1`.
- `XAIP_CORE/src/xaip/__init__.py`: `__version__ = "24.0.0"` -> `"24.0.1"`.

Test and tooling cap assertions updated only where they encoded the former
410-file ceiling or the former 58,720,256-byte active cap:

- `XAIP_CORE/tests/test_v2401_capacity_guard.py` (new regression coverage).
- `XAIP_CORE/tests/test_v2400_integrated_companion_speech_and_transfer.py`.
- `XAIP_CORE/tests/test_monorepo_hygiene.py`.
- `XAIP_CORE/tests/test_v1900_rust_accelerator_learning_and_os.py` (version only).
- `XAIP_CORE/tools/repo_hygiene.py` (active category cap only).

The active-only byte cap is strictly below 64 MiB (`< 67,108,864` bytes).
The whole physical tree remains strictly below 146,800,640 bytes. Historical,
memory and recovery caps are unchanged. `releases/` is unchanged and excluded
from the release commit.

## Runtime source map versus v24.0.0

The frozen Rev15 source lock contains 92 runtime paths (90 Python modules and
the native DLL). After normalizing Git's CRLF checkout, 90 of 92 runtime files
are byte-identical to v24.0.0. The two content differences are exactly:

1. `environment/computer_control.py`: two capacity literals (`410` -> `650`).
2. `__init__.py`: package version metadata (`24.0.0` -> `24.0.1`).

Six runtime text files were already checked out with CRLF under the repository's
`core.autocrlf=true`; their normalized content is identical to v24.0.0 and they
are not behavioral changes. Counting the capacity surface alone, 91 of 92
runtime files are unchanged in behavior; the only behavioral edit is the single
`computer_control.py` capacity literal pair, with version metadata recorded
separately above.

## Chrome capacity policy

- Transient whole physical file cap: 650.
- Chrome abort threshold: 620.
- Native write reservation: 10 files.
- Declared safety margin: 20 files.
- Whole physical byte cap: strictly below 146,800,640 bytes.
- Sampling interval: 0.1 seconds; samples exclude only the root `.git/` tree.
- Sampling is evidence, not absolute kernel-write enforcement.

## Required browser assertions

The real Chrome 157 check must observe all of the following:

- all 16 companion controls rendered; the 12 primary controls visible;
- preview is pure (`planned`, no brain or selected-tree bytes changed);
- owner teaching accepted;
- learned copy verified with exact source bytes;
- rendered correction verified with the tree unchanged;
- rendered Undo returns the exact original tree;
- a second copy verifies before restart;
- authenticated restart retains the copy and taught meaning;
- start, status, resume and paused-task refusal function;
- voice status reports a boolean readiness, actual local WAV synthesis succeeds,
  the WAV upload traverses the shared pipeline, recognition is observed at
  confidence >= 0.8 with the exact expected text, reply audio decodes to real
  PCM, and no unattended microphone capture starts;
- stop is functional and the final owner tree is intact;
- zero JavaScript errors;
- Chrome exits with code 0;
- peak whole physical files <= 650 and peak bytes < 146,800,640;
- the file delta ledger has zero unknown additions and zero unknown removals.

## Execution sequence

1. Perform a development functional Chrome 157 run with the same harness. It is
   not the official check and must be fully green; its scratch is removed.
2. Run the capacity dry projection, then freeze its receipt, this audit, the
   owner authorization, the harness, the capacity module, the warm profile and
   the 175-path source map into `V2401_PROTOCOL.json`.
3. Freeze `V2401_EXECUTION_LOCK.json` with `chrome_executed: false`.
4. Execute the official Chrome check exactly once.
5. Preserve the receipt, ledger and supporting evidence under `XAIP_CORE/docs/`,
   remove scratch, run the full repository gate, build and install the 24.0.1
   wheel, then commit and create annotated tag `v24.0.1`.

No 52-row Phase 40 cognitive acceptance is rerun. Rev1-Rev14 evidence remains
immutable. v24.0.0 remains immutable.

## Development and pre-launch negatives

- Development run 001 executed the complete browser flow at Chrome
  157.0.8103.79 and passed 29 of 30 declarations. The sole false declaration
  was `file_delta_unknown_zero`: the harness-created `owner-request.wav` was
  not classified in the file-delta ledger. All functional, voice, undo,
  correction, restart, security and capacity declarations were true. The
  receipt is preserved as `DEV_CHROME_RUN_001_NEGATIVE.json`.
- Repair: the WAV is now a declared run artifact, and the warm-profile growth
  projection uses the measured 88 files / 992,229 bytes. Development run 002
  then passed all 30 declarations with Chrome exit 0 in 26.891 seconds, peak
  494 files / 93,617,231 bytes, profile growth 88 files / 992,289 bytes, zero
  unknown additions and zero unknown removals. It is preserved as
  `DEV_CHROME_RUN_002_PASS.json`.
- Pre-launch attempt 001 reached the frozen-projection admission check and
  stopped before `consume_execution_lock`: the actual pre-launch projection was
  471 files against the frozen dry projection of 468 with a +2 tolerance. The
  execution lock remained `chrome_executed: false`, Chrome never launched
  (`chrome_version` null, `chrome_exit_code` null), and no browser declaration
  was evaluated. The cause was that the dry projection did not reserve the two
  frozen artifacts (protocol and execution lock) that necessarily exist by the
  official pre-launch sample. The receipt is preserved as
  `CHROME_RUN_001_PRELAUNCH_NEGATIVE.json`.
- Repair: the dry projection now reserves those two frozen artifacts. The
  absolute 650-file cap, 620-file abort threshold, 10-file native reservation,
  byte cap, browser assertions and all functional/security assertions are
  unchanged. The dry projection, approval, protocol and lock were re-frozen
  after this accounting repair, and a fresh official check was executed once.

