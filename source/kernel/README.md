# ProjectX — XAIP_CORE

The working XAIP code, active tests, authenticated local brain, and sealed
release wheels live in this workspace. ProjectX means “Because X means Anything
and Everything.” The working candidate is Phase 40 / 24.0.0 / P28; its
verification and release status is recorded in
[the Phase 40 report](XAIP_CORE/docs/PHASE40_REPORT.md).

| Folder | Contents |
| --- | --- |
| `XAIP_CORE/src/xaip` | Local Python intelligence, grounded conversations and stripped Rust accelerator; Python 3.11 or newer; no runtime dependencies |
| `XAIP_CORE/tests` | Retained tests, authored fixtures and one consolidated Phase 40 companion suite |
| `XAIP_CORE/docs` | Final reports, API guide, and phase verification receipts |
| `brain` | Persistent learned state, inbox projects, documents, and tables |
| `releases` | Current release wheel, original historical wheel/evidence archives, consolidation checksums |
| `XAIP_CORE/tools` | Full verification runner and physical repository guard |

Run the active tests from the package directory:

```powershell
& Documents\ProjectX\XAIP_CORE\tools\verify_repository.ps1
```

Run the live brain from any directory after installing XAIP:

```powershell
xaip cycle Documents\ProjectX\brain --max-exercises 0
xaip brain-serve Documents\ProjectX\brain --self-test
```

ProjectX remembers continuing intent in an authenticated, workspace-bound
`conversation_id`. You can teach typed selectors, destinations and constraints,
restart, and use them with another supported operation. `agent.correct_task`
applies task-only corrections by default; explicit workspace/global scopes store
supported preferences. Source changes reopen grounded conclusions, and journaled
undo preserves intervening owner edits by reporting a conflict.

Original sealed v17–v23 wheel bytes remain in `releases/HISTORICAL_WHEELS.tar.xz`.
The candidate wheel path is `releases/v24.0.0-phase40/xaip_core-24.0.0-py3-none-any.whl`.
The approved installation environment is `.xaip_env`.
Install the wheel after the release report confirms acceptance:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
& .xaip_env\Scripts\python.exe -B -m pip install --no-index --no-deps --no-cache-dir --no-compile --force-reinstall Documents\ProjectX\releases\v24.0.0-phase40\xaip_core-24.0.0-py3-none-any.whl
```

Keep `brain/.brain-key` private. It authenticates the checkpoint and status
dossier. Inbox processing identities use paths relative to the brain folder.
Changing the brain location requires authenticating and rebinding its checkpoint.

All 18 original wheel byte streams and signed historical evidence are preserved.
Older wheels, completed recovery, the approved design, execution ledger and original
test modules are root-relative members of `releases/PHASE34_EVIDENCE.tar.xz`.
Python stdlib `tarfile` reads them without extracting hundreds of files.
`PRESERVATION_MANIFEST.json` in the archive gives lengths and SHA256; current wheel
locations are in `releases/CONSOLIDATION_MANIFEST.json`.
Phase 38 preserves the original Phase 37 report/verification/manifest bytes and
all failed and successful qualification evidence in `releases/PHASE38_EVIDENCE.tar.xz`.

At rest, all non-Git physical files, including ignored files, must remain within
the Phase 40 category limits in `AGENTS.md`: active <=250 files/<20 MiB,
historical <=15/<32 MiB, memory <=60/<32 MiB, recovery <=60/<64 MiB,
and whole-tree <=350/<140 MiB. No root scratch/recovery folders or caches
may remain. The runner supplies all required Python flags, deterministic environment
and task-local TEMP/TMP/basetemp, treats warnings as errors, removes its scratch,
then runs the physical guard and actual hygiene assertion. Pending live recovery
must be preserved and handled deliberately. Runtime operations may recreate recovery
records, which the development guard reports until safe preservation is complete.

See `XAIP_CORE/docs/API.md` for the current Python interface and
`CLEANUP_REPORT.md` for consolidation and verification results.


Phase 39 derives bounded outcome missions through `agent.derive_mission(outcome,
root_dir=target, conversation_id="daily")`. Preview with
`agent.pursue_mission(outcome, root_dir=target, mode="plan")`; execute with
`mode="execute"`. Supported clauses include workspace tasks, document audit,
explicit SQLite analysis, finite helper synthesis, bounded repair and reports.
Every material clause must compile before Stage 1. Unknown definitions clarify.

Each unfinished stage reobserves and simulates its operands, executes through the
approved facades, and verifies its receipt. New selections and changed source
evidence can revise remaining stages; completed stages and signed provenance
remain. An intervening owner target edit pauses at an authenticated checkpoint.
`agent.resume_mission({"output":"ALTERNATE.md"}, mission_id=id)` can select an
alternate report. `agent.correct_task(id, "keep originals", scope="stage_1")`
corrects one workspace stage and regenerates its dependent report;
`agent.correct_task(id, "outcome ...")` derives a full corrective replacement.
`agent.undo(id)` reverses journaled mission stages in reverse order. A conflict
retains owner bytes and reports full undo as incomplete; `verified_success`
describes separately verified preservation recovery.

CLI `xaip mission` supports `--derive`, `--plan`, `--simulate`, `--brain-dir`,
`--conversation`, `--mission-id`, `--resume`, `--correct`, `--scope` and `--undo`.
HTTP `/api/mission` accepts `mode`, `action`, `mission_id`, `root_dir`,
`conversation_id` and checkpoint `answer`. Web Mind exposes these same operations.
The calibrated self-model exposes `posterior_p`, observation count, epistemic
shrinkage and uncertainty; unchanged read observations use a bounded ephemeral
metadata/hash cache, and mutation operands receive fresh verification.
