# ProjectX — XAIP_CORE 23.0.0 API

Requires Python 3.11 or newer. The runtime package has no third-party
dependencies. Public entry points are `XAIP` and `Kernel` from `xaip`.

```python
from xaip import XAIP, Kernel

agent = XAIP(32)
```

ProjectX — “Because X means Anything and Everything.” Phase 34 introduces
sovereign workspace intelligence and native learning. Intelligence uses the local
standard-library engine, authored curriculum and verified experience. There are
no third-party language models, downloaded weights, inference servers or API keys.
The local integrity key authenticates storage; it is not a provider credential.

## The unified ProjectX interface

```python
from xaip import XAIP

brain = r"Documents\ProjectX\brain"
target = r"Documents\ProjectX\brain\inbox\projects\my_drop"
agent = XAIP.open_brain(brain)

# Inspect a grounded plan without changing disk, memory or learned state.
plan = agent.projectx('Move "Owner Notes.md" into Notes.', root_dir=target, mode="plan")

# Execute only after supplying an existing selected target with that file.
result = agent.projectx('Move "Owner Notes.md" into Notes.', root_dir=target)
if result.get("tx_id"):
    undo = agent.undo_computer_action(result["tx_id"])
```

`XAIP.open_brain(path, read_only=False)` authenticates an initialized brain and
binds its identity and recovery location. A writable open reconciles interrupted
transactions; a read-only open does not persist migration, recovery or learning.
Keep the existing `.brain-key`. Do not initialize over an existing brain.

`agent.projectx(text, root_dir=..., mode="execute")` connects observed files,
grounded intent, typed actions, execution verification and committed task episodes.
`mode="plan"` works on an unbound agent and makes no persistent changes. Durable
execution requires a writable bound brain. Unclear targets, unsupported material
clauses and missing analytical definitions return a focused clarification.
Constraint and ordering support is deliberately bounded, and skipped material
clauses cannot become a successful task.

`agent.projectx(text, root_dir=..., mode="execute", conversation_id=None)` accepts
an optional 1–128 character identifier using letters, digits, `_`, `.`, `:`, and
`-` (the first character is alphanumeric). Omitted IDs retain the existing task
behavior. A conversation is authenticated to its brain and selected workspace
identity; another root or a replaced directory asks for clarification. At most
16 active conversations retain 32 compact recent turns each, within the existing
memory budget. Verified episodes retain older outcomes.

```python
result = agent.projectx("list .txt files", root_dir=target, conversation_id="daily")
continued = agent.projectx("read those files", conversation_id="daily")
agent.projectx("keep the originals", conversation_id="daily")
copied = agent.projectx('move them into "Archive"', conversation_id="daily")
```

References are reobserved before use. Changed source hashes return `reopened=True`,
`stale_evidence` and an explanation of which evidence changed. Multiple possible
referents produce a focused question. An ordinary writable call can retain that
pending question; explicit `mode="plan"` and read-only calls persist nothing.
A read-only brain rejects durable default execution with `PermissionError`;
explicit `mode="plan"` returns a nonpersistent preview.
Learning-disabled calls without a conversation ID keep their existing
nonpersistent inspection behavior.

`agent.correct_task(task_id, correction_text, scope=None)` routes corrections
through the existing preference, phrase, contradiction and journaled undo facades.
Omitted scope or `"task"` applies a temporary correction. `"workspace"` or
`"global"`/`"*"` explicitly remembers a supported preference. A one-turn include
changes only its selected path, retaining other exclusions and the stored rule.
Unsupported text returns `supported=False`; it is not presented as enforced.

```python
temporary = agent.correct_task(result["task_id"], "exclude beta.txt")
permanent = agent.correct_task(result["task_id"], "exclude beta.txt", scope="workspace")
preference = agent.list_preferences()[0]
revoked = agent.correct_task(result["task_id"], "revoke preference: " + preference["id"])
```

Completed filesystem corrections first check the retained workspace identity and
journal, undo the verified original task, then replan. Later owner edits return a
conflict and remain intact. A successful correction returns the new result in
`task_result`. Repeated corrections and transaction reconciliation do not repeat
verified learning credit.

Teach composable meanings with the existing facade:

```python
agent.teach_phrase("briefs", "selector: .txt files")
agent.teach_phrase("cabinet", 'destination: "Reports"')
agent.teach_phrase("safely", "constraint: keep originals")
# Reopen the brain, introduce new selected files, then:
result = agent.projectx("move briefs to cabinet safely", root_dir=target, conversation_id="daily")
```

Typed meanings apply across supported operations and cite their owner teaching.
Literal filenames and payloads are protected from substitution. Conflicting,
revoked or unsupported meanings clarify. Explicit teachings retain narrow
applicability; automatic generalization without varied verified evidence and
counterexamples remains disabled.

`result["capability"]` reports the exact task family, familiar/novel combination,
source freshness, corrected-failure scope, observation count and uncertainty.
Unseen scopes cite no borrowed domain evidence. Capability scores do not grant
filesystem or learning authority.

`agent.simulate_plan(request_or_plan, root_dir=...)` predicts typed file effects
without writing to the workspace. Execute mode blocks unsafe predictions before
the first checkpoint and returns measured post-state discrepancy and prediction
accuracy in its verified task record.

Standing goals are bound to an authenticated writable brain:

```python
agent.add_standing_goal(
    "sort_notes", "Move note.txt into Notes.",
    target_subdir="inbox/projects/selected",
)
goals = agent.list_standing_goals()
receipt = agent.run_watch_cycle(brain)
```

The bounded watch cycle uses SHA-256 snapshots and persistent receipts. It can
be invoked with `xaip watch-once <brain>` or `POST /api/watch`; the Web Mind
shows the same standing-goal state and counterfactual preview. Unchanged inputs
are not processed twice, and transaction-backed results support exact undo.

`agent.restructure_directory(root_dir, repair_python=False, remove_junk=False,
deduplicate=False, **options)` uses the same planner and executor. Names and
backups are preserved by default. Requested disposable material is quarantined
in authenticated recovery storage, never permanently deleted. Referenced files
and existing projects are preserved; a descriptive organization score is separate
from hash-based verification. Code repair needs explicit intent and a bounded
behavioral contract, and runs through the existing restricted interpreter.

`undo_computer_action(tx_id)` checks original path/volume/root identity and current
file hashes before restoring supported original paths, bytes and empty directories.
Later owner edits cause a conflict, preserving those edits. Recovery records live
outside the target at `ProjectX/recovery/<brain_id>`. They are retained after undo.
The protocol covers tested process interruption and restart; it does not promise
whole-tree atomicity or power-loss durability.

`agent.resolve_contradiction(subject, winning_value, authority=None, reason="")`
records an authenticated owner policy decision. Pass the actual claim type; prose
facts such as `Max retry limit: 7` ordinarily store the value as text `"7"`.
`authority="policy_v2.md"` selects a source only when it uniquely matches that
claim and its current source hash. Superseded claims remain in provenance, and
new conflicting evidence reopens the issue. Relocation deduplication uses a
versioned active index and preserves original FACT/RELATION records and receipts.

```powershell
xaip projectx 'Move "Owner Notes.md" into Notes.' --brain-dir Documents\ProjectX\brain --root-dir C:\work\selected --plan
xaip projectx 'Move "Owner Notes.md" into Notes.' --brain-dir Documents\ProjectX\brain --root-dir C:\work\selected
xaip projectx 'list .txt files' --brain-dir Documents\ProjectX\brain --root-dir C:\work\selected --conversation daily
xaip projectx 'read those files' --brain-dir Documents\ProjectX\brain --conversation daily
xaip correct TASK_ID 'exclude beta.txt' --brain-dir Documents\ProjectX\brain --scope workspace
```

The Web Mind title is **ProjectX — Sovereign Workspace Intelligence & Native
Learning**. `POST /api/projectx`, `/api/restructure`, `/api/undo`, `/api/resolve` and `/api/correct`
use the same public operations and authenticated single-writer execution as the
Python/CLI interfaces. Existing mission and inquiry APIs remain available.
`/api/projectx` accepts `conversation_id`; `/api/correct` accepts `task_id`,
`correction_text`, optional `scope` and optional `mode="plan"`. Web Mind exposes
the same conversation identifier and task-correction controls. All routes retain
loopback authentication, origin checking and single-writer execution.

Resource defaults are 1 GiB/10,000 files per managed target, a 16 MiB legacy repair
working set, 256 MiB memory/research storage and 2 GiB recovery storage. The compact
software-core target is 12 MB; the former global workspace file-count ceiling is
retired. Resource preflight preserves existing recovery data on exhaustion.

## Missions and durable inquiry resolution

```python
from xaip import XAIP
from pathlib import Path

root = Path("workspace").resolve()
agent = XAIP(33)
mission = {"name": "Policy and regional audit", "stages": [
    {"id": "docs", "type": "ingest_docs", "sources": ["docs/policy.md"]},
    {"id": "tables", "type": "analyze_tables", "depends_on": ["docs"],
     "sources": {"orders": "tables/orders.csv", "refunds": "tables/refunds.json"},
     "query": "SELECT o.region, SUM(o.amount-r.amount) AS net FROM orders o JOIN refunds r ON o.region=r.region GROUP BY o.region"},
    {"id": "repair", "type": "repair_code", "directory": "billing_app"},
    {"id": "report", "type": "compose_dossier"}
]}
result = agent.pursue_mission(mission, root_dir=root, auth_key="caller-owned-key")
if result["status"] == "pending_inquiry":
    agent.checkpoint(root.parent / "session.json", auth_key="caller-owned-key")
    # Obtain the expected output for pending_inquiry.inquiry.args from the owner.
    # agent = XAIP.restore(root.parent / "session.json", auth_key="caller-owned-key")
    # result = agent.resume_mission(expected_output, auth_key="caller-owned-key")
```

The five stage types are `ingest_docs`, `analyze_tables`, `invent_tools`,
`repair_code`, and `compose_dossier`. Invent stages require `tool_name`, finite
`examples`, and optional `param_names`, `candidates` and `input_domain`. Repair
stages preserve discovered doctests and optional `goals`; repaired files cross
the proposal airlock before receipt publication. Dossier output defaults to
`MISSION_REPORT.md` and must be the final stage. Existing unowned output files
are refused. `depends_on` defaults to the preceding stage; explicit dependency
references form a validated DAG. Limits: 32 stages, 64 document paths, 8 table
sources and 24 invention candidates. Paths are relative to the caller-owned root.

The Self-Model gates each stage with `p - (1-p)*c_fail >= 0`. A negative first
estimate returns `abstained` without mutation. Exceptions roll back the current
mission invocation's files and memory. A successful pause intentionally commits
prerequisites and retains `working/PENDING_MISSION` and `PENDING_INQUIRY` in the
existing authenticated checkpoint format. Resume rejects changed inputs. For a
repair resolved separately through `resolve_inquiry`, the resolver's retained
workspace hash distinguishes its verified edit from an external stale edit.
Transactions assume exclusive workspace ownership and do not provide a crash journal.

`verify_mission_report(agent, path, auth_key=...)` in
`xaip.planning.mission_planner` reproduces every report byte from its cited memory
records and validates input/repaired-file hashes. With a supplied key, reports
use HMAC-SHA256. Without one, they explicitly use SHA256 memory binding; this is
integrity against the current agent records, not secret-key authentication.
Brain HTTP missions always use the private brain key. User mission names are
quoted as unverified requests, not authenticated narrative claims.

`say(..., root_dir=root)` and `instruct(..., root_dir=root)` accept mission phrases.
Examples: `mission ingest docs then compose dossier`, `ingest docs and compose
dossier`, `mission repair billing_app/ then compose dossier`. The finite natural
grammar supports discovered docs, plain single-table row counts, explicit repair
paths, JSON invention examples and dossiers. Missing documents, unknown clauses,
or a requested aggregation without an explicit structured query fail before
mutation. Multi-table joins and arbitrary mission contracts use structured JSON.
Existing instruction chains retain their existing grammar. Teach mission aliases
with `agent.teach_phrase("audit my evidence", "mission ingest docs then compose dossier")`.

```powershell
xaip mission "ingest docs then compose dossier" --root-dir C:\work\audit --state C:\work\session.json --auth-key owner-key
xaip resume-mission 30 --state C:\work\session.json --auth-key owner-key
```

Keep the generic CLI checkpoint distinct from mission inputs/reports and outside
repaired project roots. Use the Web Mind for an authenticated persistent brain,
which owns `brain.json` metadata and its private `.brain-key`.

## Interactive Web Mind

`xaip brain-serve <brain> --port 8765` binds `127.0.0.1` only. `GET /` contains
the mission/chat stream, live plan tree, pending inquiry card, file drop control,
and memory selector. The original status/ask/propose/cycle routes remain available.
All APIs require the page's ephemeral `X-XAIP-Token`, canonical loopback Host,
and same-origin browser requests. Every mutation authenticates the brain first.

| Route | Request and behavior |
| --- | --- |
| `GET /api/memory` | Record inventories under `FACT|`, `RELATION|`, `CONCEPT|`, `SCHEMA|`, `PHRASE|`, `TOOL|`; hashes, contested claims, preconditions, output contracts, mission and inquiry |
| `POST /api/inbox` | `{"path":"docs/policy.md","content":"Policy: local\n"}`; UTF-8 text, max 256,000 bytes; .md/.txt/.csv/.json/.py only; refuses traversal, aliases, links and overwriting |
| `POST /api/mission` | `{"mission":{...}}` or a supported string; synchronous result by default; `"background":true` enables a live polled plan |
| `POST /api/answer` | `{"answer":30}`; resolves an inquiry and resumes the remaining mission automatically |

Background missions own the single disk/memory mutation transaction. Reads expose
validated durable snapshots plus live stage progress; other mutations return
`409 mission_busy`. Poll `/api/memory` for the terminal `mission_job` response.
Failed jobs roll back and appear in the dialogue. The server joins its worker on
closure. `brain-serve --self-test` exercises the APIs over real loopback HTTP,
signed report/checkpoint tamper rejection, worker termination and socket closure.

## Native candidate generation and learning

`LocalSystem1Proposer` supplies local bounded candidates. Every candidate crosses
the proposal airlock, which checks syntax, imports, lookup shortcuts, input/output
contracts and finite examples. Verified procedural tools can participate in typed
compositions with identity/version/source-hash bindings and shared guest budgets.
Changing a primitive requires reverification of dependent tools.

The native sparse linear ranker and 512×32×1 tanh neural ranker are implemented in
`xaip.learning.native_ranker`. Both train from scratch on supplied pairwise
preferences. Scores only order compatible candidates; they do not authorize file
changes or factual claims. Research selects the architecture on development tasks
before heldout evaluation. The four main groups independently switch learned
ranking and composition. Consult the Phase 34 research receipts for measured
results, including failed/exhausted cases and uncertainty.

The `XAIP` facade supports bounded code learning, workspace diagnosis and
repair, grounded document retrieval, relational analysis, and persistent brain
cycles. Verification receipts describe the finite examples or source data
actually checked.

| Operation | Interface |
| --- | --- |
| Observe code | `agent.observe_code(source)` |
| Learn a tool from examples | `agent.invent_tool(name, examples, param_names, **options)` |
| Execute a learned tool | `agent.execute_tool(name, args)` |
| Inspect a workspace | `agent.explain_failure(path, auth_key=None)` |
| Repair a workspace | `agent.auto_repair_directory(path, task_name, **options)` |
| Ingest local documents | `agent.ingest_knowledge(sources, campaign_name='knowledge_ingest')` |
| Retrieve grounded knowledge | `agent.query_knowledge(query, limit=5)` |
| Analyze local tables | `agent.analyze_tables(sources, query_or_examples, **options)` |
| Verify a proposal | `agent.verify_proposal(proposal, **context)` |
| Verify a proposal batch | `agent.propose_batch(proposals, **context)` |
| Initialize an empty brain | `agent.init_brain_workspace(path, **options)` |
| Process a persistent brain | `agent.run_brain_cycle(path, max_exercises=0)` |
| Save a checkpoint | `agent.checkpoint(path, auth_key=key)` |
| Restore a checkpoint | `XAIP.restore(path, auth_key=key)` |
| Preview workspace effects | `agent.simulate_plan(request_or_plan, root_dir=path)` |
| Register a standing goal | `agent.add_standing_goal(name, instruction, target_subdir='inbox/projects/selected', enabled=True)` |
| List standing goals | `agent.list_standing_goals()` |
| Run one bounded watch cycle | `agent.run_watch_cycle(brain_dir)` |

The live brain is already initialized. Resume it at
`Documents\ProjectX\brain`; initialization requires an
empty target directory.

```python
result = agent.run_brain_cycle(
    r'Documents\ProjectX\brain',
    max_exercises=0,
)
assert result['success']
```

The brain uses a local 32-byte key in `.brain-key`. Its HMAC-authenticated
checkpoint binds the absolute workspace root, cycle number, status dossier
digest, and inbox-state digest. Processed inbox files use relative paths and
SHA-256 content hashes. The status dossier also carries an HMAC signature.

CLI verification:

```powershell
xaip cycle Documents\ProjectX\brain --max-exercises 0
xaip brain-serve Documents\ProjectX\brain --self-test
```

`brain-serve --self-test` runs the server checks and exits. See `xaip --help`
for the complete command interface. Active tests live in `XAIP_CORE/tests`;
their fixtures are self-contained under `tests/fixtures`.

Standing goals belong to the authenticated bound brain and select strict relative
folders under its inbox. A watch invocation examines new or changed SHA-256 content,
simulates each matching goal, and executes safe plans through the existing journal.
Unchanged state returns a no-op; ambiguous or overlapping rules produce a card for
the owner. Verified changes retain their transaction id for exact undo. The watch
cycle is bounded; owners invoke it with `xaip watch-once <brain>` or POST `/api/watch`.

Counterfactual previews report the predicted files/directories, moved, created and
quarantined paths, preserved exclusions, valid/broken local Python imports, estimated
byte delta and risk. Unsafe imports, exclusion overlaps and path collisions block
before writes. Successful execution reports measured `prediction_discrepancy`; the
verified TaskEpisode retains accuracy evidence. `mode='plan'` and `simulate_plan`
remain nonpersistent and return the same preview through `/api/projectx`.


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
## Phase 40 integrated companion (24.0.0 candidate)

`agent.projectx(text, root_dir=..., companion=True, conversation_id="daily")`
uses shared personal meaning and the existing authenticated task authority pipeline.
The default `companion=False` preserves existing task callers and result meanings.
Companion results add `response`, `dialogue`, `goal_refs` and `evidence_refs`.
Claims of completed work require the retained task's verification evidence.
`mode="plan"` and authenticated read-only opening leave memory and selected files
unchanged. Owner teaching and preferences never grant filesystem authority.

Remember facts with ordinary bounded English or `statement={"subject": "owner",
"predicate": "goal", "value": "Move draft.txt into Saved", "kind": "goal",
"provenance": "owner_statement"}`. Supported provenance distinguishes owner
statements/corrections, document claims, observations and inferences. Exact goals
complete only from a matching authorized verified task with `goal_id`; verified
undo reopens their commitments and retains both completion and undo evidence.
`agent.companion("status")` returns the authenticated supervisor state, including
process identity and lifecycle status. A companion text turn such as
`agent.projectx("Companion status", companion=True)` also returns personal facts,
conversation state and commitments through the Companion response API.
`agent.companion_consolidate(work_spec={"max_seconds": 30})` uses bounded local
experience. Structural probes alone cannot promote transferable workflows.

CLI lifecycle: `xaip companion start|status|pause|resume|stop --brain-dir <brain>`.
`start` launches one hidden resident Python supervisor and reports its actual PID.
Queue/dedup state is authenticated, pause survives restart, metadata cadence is
five seconds, reconciliation is one minute, and standing goals are capped at eight.
Use `xaip companion talk "<request>" --brain-dir <brain> --root-dir <selected>` for text.
Use `xaip companion voice-status --brain-dir <brain>` for bounded device readiness;
`xaip companion listen --brain-dir <brain> --root-dir <selected> --input-wav <input.wav> --output-wav <reply.wav>`
for acoustic input, or `xaip companion listen --brain-dir <brain> ... --push-to-talk` for bounded live recording.
`--speak` explicitly enables playback and requires `--output-wav`.
Windows supplies installed System.Speech/SAPI voices and recognition; missing
facilities or low confidence return a voice failure without task dispatch.

Authenticated `POST /api/projectx` accepts `companion: true`; `POST /api/companion`
accepts lifecycle, turn, voice-status and voice actions. Web Mind exposes the same
conversation, current goal, pending question, corrections, undo, pause, PTT, WAV
upload and reply audio controls. Audio uploads use the same meaning/authority path.
Predictable invalid output/collision/capacity errors precede execution. A later
speech failure retains any already verified task and its undo receipt.

Recovery now lives beneath `<brain>/recovery/<brain_id>`, outside watched inputs.
Legacy opening requires `XAIP.migrate_brain_recovery(brain)` or
`xaip companion migrate-recovery --brain-dir <brain>`. Authenticated migration archives original
signed journals and prior metadata, publishes mapped operational references, then
retires only verified preserved source bytes. Authored quotations remain verbatim.
Every physical storage category and the whole tree are bounded by `AGENTS.md`.

### Phase 40 Revision 5 discourse and teaching contracts

`xaip.cognition.companion.classify_companion_turn(text)` is a pure classifier. Its
`acts` retain clause text and typed discourse categories for task/undo questions,
memory/commitment questions, document/freshness questions, teachings, explicit owner
assertions and action/lifecycle commands. Companion turns classify the full utterance
before personal memory or conversation mutation. Execute turns containing an explicit
assertion and a question retain the assertion and answer each clause. Question clauses
create no personal facts; `mode="plan"` persists neither teachings nor commitments.

`agent.teach_phrase(example, canonical, mode="plan")` validates a construction or typed
meaning and returns `status="planned"`, `validated=True`, `stored=False` and its proposed
stable identifier. Execute mode retains it through authenticated learning. Selector
meanings support `files beginning with draft-`, `files ending with -final.txt`,
`files containing the token budget`, `.md files`, and `files in "Notes/sub"`. Keyword
and token selectors match delimited filename-stem words; prefix/suffix match basenames
with case folding. Subdirectory values remain bounded relative paths.

A composed response carries `answer_parts`, each with its text, epistemic status,
evidence identifiers, commitment identifiers, source paths and task/undo references.
Personal assertions, document claims, verified observations and qualified inferences
retain their provenance. Source freshness compares pinned SHA-256 identities with
permitted current disk observations; changed hashes are stale, conflicting claims are
contested, and excluded/unavailable reads leave freshness unverified. Task and undo
questions cite authenticated receipt identities and preserved owner-edit paths.
Follow-up references retain both original provenance paths and current destinations.

Conversational standing rules bind `goal_id` to a public `STANDING_GOAL|name` identity
and return `selected_root` and `paused`. Registration performs no current file action.
The lifecycle commands `Companion start/status/pause/resume/stop` use the authenticated
supervisor. A paused supervisor prevents companion task execution until resumed.
