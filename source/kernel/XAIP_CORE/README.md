# ProjectX — XAIP Core 24.0.0 candidate

ProjectX — “Because X means Anything and Everything.” XAIP is a local cognitive engine with bounded Python synthesis and
repair, grounded knowledge retrieval, relational analysis, and an authenticated
persistent brain, journaled workspace tasks and native learning. It requires
Python 3.11 or newer and has no runtime dependencies or external inference.

The active package is under `src/xaip`; functional tests and local fixtures are
under `tests`. Final reports and phase verification receipts are under `docs`.

Run the full active suite followed by physical repository verification:

```powershell
& .\tools\verify_repository.ps1
```

Phase 40 adds an opt-in integrated companion with evidence-linked personal memory,
commitments, typed owner lessons, a resident supervisor, and Windows offline speech.
Release acceptance and installation status are recorded in `docs/PHASE40_REPORT.md`.

Install the Phase 40 wheel only after its release gates pass:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
& .xaip_env\Scripts\python.exe -B -m pip install --no-index --no-deps --no-cache-dir --no-compile --force-reinstall ..\releases\v24.0.0-phase40\xaip_core-24.0.0-py3-none-any.whl
```

Use the public Python facade:

Phase 35 adds a bundled zero-crate Rust accelerator with an exact Python fallback,
verified two/three-hop and forked tool composition, and read-only local RAM, CPU,
disk and workspace perception. `agent.accelerator_status()` reports measured
prepared and complete-call timings; `agent.perceive_system_health(root_dir)` and
`agent.projectx('how is my system health?', root_dir=root_dir)` expose live data.
The authenticated web status shows the same telemetry. `xaip --version` prints
`ProjectX (XAIP_CORE) 24.0.0`. See `docs/PHASE35_REPORT.md` for historical measurements.

Phase 36 adds `agent.simulate_plan(request_or_plan, root_dir=...)`, a deterministic
workspace preview before execution, and authenticated standing goals with a bounded
`agent.run_watch_cycle(brain_dir)` / `xaip watch-once <brain>` invocation. The same
counterfactual and rule status appear in Web Mind. Named candidate feature hashing,
normalization and scoring run in one optional Rust batch call with an exact Python
fallback. See `docs/PHASE36_REPORT.md` for release progress and measured results.

Phase 37 adds authenticated persistent owner preferences, read-only multi-stage mission
simulation and a native Rust identifier/import scanner with an exact Python fallback.
Use `agent.set_preference(scope, rule_text)`, `agent.list_preferences(scope=...)`,
`agent.remove_preference(id)`, and `agent.simulate_mission(mission, root_dir=...)`.
See `docs/PHASE37_REPORT.md` for release evidence and measured results.

Phase 38 adds authenticated conversations, task corrections and reusable taught
selectors, destinations and constraints. Continue a selected task with
`conversation_id="daily"`, correct a retained result with `agent.correct_task`,
and teach a typed meaning with `agent.teach_phrase("briefs", "selector: .txt files")`.
Referenced sources are reobserved; missing or ambiguous references ask for clarification.
Exact task-family estimates report observation counts and uncertainty. Conversations
retain at most 16 active contexts and 32 recent turns each. Explicit plans and
read-only calls save no state. See `docs/PHASE38_REPORT.md` and
`docs/PHASE38_VERIFICATION.json` for the measured gains and negative findings.

```python
from xaip import XAIP

agent = XAIP.open_brain(r'Documents\ProjectX\brain')
result = agent.projectx('Organize this folder; keep backups.',
    root_dir=r'C:\work\selected', mode='plan', conversation_id='daily')
```

The existing live brain resides at `..\brain`. Keep its `.brain-key` private;
it authenticates the checkpoint and status dossier. Resume this initialized
workspace instead of calling initialization on it.

```powershell
xaip cycle Documents\ProjectX\brain --max-exercises 0
xaip brain-serve Documents\ProjectX\brain --self-test
```

See [API](docs/API.md) and [Phase34 report](docs/PHASE34_REPORT.md).
Completed Phase 29–33 reports and verification receipts are preserved byte for byte
in `releases/PHASE40_REV3_EVIDENCE.tar.xz`, under
`revision3-consumed-continuation/XAIP_CORE/docs/`, with their original filenames.
Verification receipts describe finite observed examples and bounded executions.

Set `PYTHONDONTWRITEBYTECODE=1`, `PYTHONHASHSEED=0`, and
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` for test runs. Point TEMP/TMP and pytest
`--basetemp` to a task directory under `../.phase34-tmp`, then remove the task
scratch and run `python -B tools/repo_hygiene.py`. Preserve the local brain
integrity key. Phase34's approved design and execution ledger remain byte-exact
in `../releases/PHASE34_EVIDENCE.tar.xz`; current findings are in
`docs/PHASE34_REPORT.md` and `docs/PHASE34_VERIFICATION.json`.

The parent workspace README documents the current layout. Original sealed
wheels and final manifests are in `..\releases`; their current locations and
SHA-256 checksums are recorded in `CONSOLIDATION_MANIFEST.json` there.
Original v21 wheel bytes are retained in `HISTORICAL_WHEELS.tar.xz`; the original
Phase 37 summaries and the Phase 38 qualification evidence are in
`PHASE38_EVIDENCE.tar.xz`. Read archive members with Python stdlib `tarfile`.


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
