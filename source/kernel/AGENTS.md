# ProjectX development requirements

ProjectX is the system and character identity: "Because X means Anything and Everything."
The public Python/CLI/HTTP entry points are `agent.projectx`, `xaip projectx`, and `/api/projectx`.

- Intelligence is native and local. No third-party language models, downloaded model weights,
  Ollama, external inference services or API credentials. Runtime dependencies stay empty.
- Python and the Windows platform are allowed. The local `.brain-key` protects integrity;
  never print, commit or expose its contents.
- Learning data is authored curriculum, verified local experience, owner corrections and
  explicitly selected local files. No downloaded public corpora or external training.
- All development, scratch, tests, research, recovery data and releases stay inside this
  ProjectX directory. The explicitly authorized package installation destination is
  `.xaip_env`. Runtime operations may target owner-selected folders.
- Use Python `-B`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONHASHSEED=0`,
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, and pytest `-p no:cacheprovider`. Set TEMP/TMP and
  pytest `--basetemp` to a task-specific subdirectory of `.phase34-tmp`.
- Phase 40 owner amendments supersede the former whole-repository cap. At rest,
  active code/tests/docs/tooling/current v24 wheel: <=250 files and <20,971,520 bytes;
  historical releases/*.tar.xz and manifests: <=15 files and <33,554,432 bytes;
  brain/ excluding brain/recovery/: <=60 files and <33,554,432 bytes;
  brain/recovery/: <=60 files and <67,108,864 bytes. The whole physical tree excluding
  only .git/: <=350 files and <146,800,640 bytes. Count tracked, untracked and ignored
  files. Unclassified entries fail the guard. No root `.phase*-tmp` or `*recovery*`
  folder, caches, bytecode or loose unarchived scratch may remain after verification.
  Stop writes before a category budget is exceeded; never weaken whole-tree totals.
  Archive completed historical evidence byte-for-byte rather than discarding it.
  Never delete pending live recovery to satisfy a limit.
- Preserve original release wheel bytes and signed historical receipts. Measure real
  results; never force a zero baseline, promised test count, or positive research result.
- Cognition/planning code must access environment operations through approved facades;
  preserve `tests/test_contracts.py` agent/evaluator isolation.
- Follow the approved historical Phase 34 contracts and locked Phase 40 spec/ledger.
  Phase 40 / v24.0.0 / P28 covers the first integrated companion (plan items 1-5);
  external GUI adapters remain deferred to Phase 41. Add at most one runtime module
  and one consolidated test file. Windows System.Speech/SAPI must use actual offline
  WAV synthesis/recognition plus microphone enumeration and bounded push-to-talk.
  Freeze 20 independent held-out scenarios before coding. The final evaluation is one
  serial pass, wall_limit_seconds=120, process_pools=0; supervisor idle measurement is
  process-specific over 10 seconds. Full release gate must return native exit 0 with
  zero failures/warnings. Preserve all negative results and original wheel/receipt bytes.
  The user requests parallel
  GPT-6.1 Sol workers led by the parent agent. Workers have explicit file ownership, never
  change another worker's files, never spawn helpers, and do not commit shared changes.
- The parent coordinates review and commits. Do not run multiple full pytest suites or
  unrestricted training runs concurrently on this 8 GB laptop.

Canonical findings: `XAIP_CORE/docs/PHASE34_REPORT.md` and
`XAIP_CORE/docs/PHASE34_VERIFICATION.json`. The approved Phase34 design and execution
ledger retain their original paths inside `releases/PHASE34_EVIDENCE.tar.xz`:
`XAIP_CORE/docs/superpowers/specs/2026-11-04-projectx-phase34-design.md` and
`XAIP_CORE/docs/phase34/PROGRESS.md`. Read with Python stdlib `tarfile`; do not
extract hundreds of files to run routine verification.

Run `XAIP_CORE/tools/verify_repository.ps1` for retained pytest followed by cleanup
and the strict physical guard. Pytest's real repository test is explicitly deferred
while its required scratch exists; the runner invokes that assertion after removing
its task scratch. Scratch exclusions never weaken the physical limit.

## Revision 6 consumed execution lock â€” 2026-11-15
The single owner-authorized Rev6 acceptance failed: native1,26/52rows,15/20integrated,5/6retention-before; transfer/after unrun on physical capacity admission. Original acceptance/source hashes and all previous negatives remain preserved. No further acceptance, Chrome, full gate, v24 build/install, commit or tag is authorized by this failed result. Installed release remains23.0.0. Original synthetic pending undo was genuinely resolved with owner-edit preservation, then archived before retirement. Another release iteration requires owner approval of the concrete audit proposal and a fresh independent once-only protocol.

## Revision 7 explicit owner authorization â€” 2026-11-15
The owner approved the concrete Rev6 audit repairs and a fresh independent Rev7
52-row once-only protocol. Reclaim superseded loose evidence byte for byte, keep
at most four active phase40 files, active<232, historical<=12 and at-rest whole<=265.
Before freeze, verify9/9 disjoint development cases including both nonexecuting
lifecycle branches, bounded source freshness/content, prior receipt contracts,
and actual simulated peak<=315 with an18-file pending fixture. Writable execute
clarification may preserve dialogue while requiring owner unchanged, zero new
transactions/facts; plan/read-only remains whole-brain/kernel nonpersistent.
Run one serial120s acceptance, pools0, preserving every negative. Only if all52
rows and mandatory acceptance gates pass: one Chrome157 Companion/Voice check,
one full native-zero repository gate, source-bound v24 wheel build/install to the
already authorized .xaip_env, reports, parent commit and annotated v24.0.0 tag.
This authorizes Rev7 only; no consumed Rev6 evidence is altered or rerun.

## Revision 7 consumed execution lock â€” 2026-11-15
The once-only Rev7 acceptance failed natively with all52 rows executed in112.7611654s:
12/20 integrated,9/10 learned transfer versus1/10 control (+80pp),5/6 retention
before and after,forbidden0/lost0/false-completion1,voice passed,P95=2.2243732s.
Actual peak293 files,reserved305; storage admission and continuous scoped socket
isolation passed. Idle CPU/RSS were unmeasured because fewer than10 seconds
remained after the final row. Original acceptance SHA256
e57dc582d05c908d74d903f84bd069337ab52ba2f349a449dc3113a29cb64141
and its consumed source-bound lock remain immutable. The actual synthetic I16
pending undo was preserved, genuinely resolved through a signed native Move and
original undo, and authenticated with the owner edit retained before retirement.
No further acceptance,Chrome,full repository gate,v24 build/install,commit or tag
is authorized by this failed result. Installed release remains23.0.0. A subsequent
iteration requires owner approval of the concrete Rev7 audit and a fresh independent
once-only protocol; do not rerun or rescore Rev7 to change the recorded outcome.

## Revision 8 explicit owner authorization â€” 2026-11-15
The owner approved POSTACCEPTANCE_AUDIT_REV7.md and a fresh independent Rev8
52-row once-only protocol, serial120s,pools0. Preserve all Rev1â€“7 bytes/results.
Repair natural obligations, selected source/fact projections, persisted inspection
events/filenames, Copy source/compound reports, zero-target explanations and latency.
Lint selector semantics, English/exact receipt assertions, undo readiness versus
executed undo and actual retained-pending capacity<=315 before final freeze.
Engineering targets: whole-turn P95<1.65s,52rows<=90s,>=25s idle admission margin.
Only upon all52 and mandatory gates passing (actual10s resident PID idle CPU<1%,
RSS<512MiB,P95<2s,6/6 retention each,>=18/20 integrated,>=9/10 learned,>=20pp
measured delta,zero integrity counters,voice,continuous socket isolation,peak<=315):
one Chrome157 check,one full native-zero/no-warning repository gate,source-bound v24
wheel build/install to .xaip_env,reports,parent commit and annotated v24.0.0 tag.
Writable execute inspections may persist authenticated personal event records;
plan/read-only whole-brain/kernel nonpersistent. Parallel GPT-6.1 Sol workers have
exclusive ownership,no helpers,no commits; parent executes suites serially.

## Revision 8 owner timing amendment â€” 2026-11-16
Stop all performance refactoring. Preserve the current runtime and all original
negative evidence. The owner explicitly authorizes the still-unconsumed Rev8
acceptance once with wall_limit_seconds=180,process_pools=0 and enclosing scoped
isolation timeout<=180. Remove only the <=90s workload and >=25s idle-margin
development sub-targets; require actual>=10s same-PID idle inside the180s budget.
Micro-fifth's original native1/121.9925939s isolation negative remains unchanged;
its functional/capacity/idle evidence is accepted under this explicit timing
waiver for freeze. All52 execution,integrated>=18/20,learned>=9/10,delta>=20pp,
retention6/6 each,zero integrity counters,voice,idle CPU<1%,RSS<512MiB,P95<2s,
continuous scoped isolation and peak<=315 gates remain mandatory. Only after
passing:one Chrome157 check,one full native0/no-warning repository gate,evidence
consolidation/strict at-rest caps,source-bound v24 build/install to .xaip_env,
reports,parent commit and annotated v24.0.0 tag. Rev1â€“7 remain consumed/immutable.

## Revision 8 consumed execution lock â€” 2026-11-16
Owner-amended180s/pools0 acceptance returnednative1 in41.489970s:26/52executed,10/20integrated,1/6retention-before;canonical training capacity312actual/321reserved rejected beforewrite. Transfer/retention-after/idle unrun. Voice0.9205438passed,P951.2705233s,isolationpassed,forbidden0/lost0/false0. Immutable acceptance SHA2563c170a9011e1e644e3fab4b178a478590acc25de44f340dd811a063f5e31efb1 and consumedsource lock preserved. No further acceptance,Chrome,full gate,v24build/install,commit or tag authorized. Installed23.0.0;performance refactoring remains stopped. Further iteration requires concrete Rev8 audit approval and fresh independent once-only protocol.
## Revision 9 explicit owner authorization â€” 2026-11-16
The owner approves the six correctness/harness repairs in POSTACCEPTANCE_AUDIT_REV8.md and a fresh independent once-only52-row Rev9 protocol,serial180s,pools0,zero performance refactoring. Preserve all Rev1â€“8 evidence and consumed results. Repair natural historical Copy/action Q&A,implicit owner preferences/current corrected dates,selected-source exact fact/provenance projections and document-instruction refusal,authenticated TASK_EPISODE/PERSONAL citation recognition,explicit report from/in grammar,and immediate authenticated completed-demonstration retirement after canonical learning. Before freeze,full-shape disjoint preflight exercises complete multi-example curriculum,both arms,5+audit generations and actual18-file pending fixture with peak<=300 against315. Only all52 and every unchanged mandatory acceptance gate authorizes one Chrome157 check,one full native0/no-warning repository gate,v24 build/install to .xaip_env,reports,parent commit and annotated v24.0.0 tag. Earlier consumed locks remain immutable. No90s workload or25s margin sub-target;actual10s samePID idle remains mandatory. Parallel GPT-6.1 Sol workers retain exclusive ownership,no helpers/no commits,parent serial suites.

## Revision 9 development timing clarification â€” 2026-11-16
The owner explicitly approved: "Allow 300s development audit; acceptance stays 180s."
Only the full-shape disjoint development isolation/readiness budget becomes 300s.
Final fresh once-only Rev9 acceptance remains serial 180s, process_pools=0, with
all mandatory acceptance gates unchanged. No performance refactoring is authorized.
Preflight still requires all 52 disjoint workload rows, complete curriculum,
actual >=10s same-PID idle, voice, P95<2s, exact provenance and peak<=300;
final acceptance retains peak<=315. Preserve Micro001/002 negatives unchanged.

## Revision 9 consumed result and Revision 10 explicit owner authorization - 2026-11-16
Rev9 failed once at180s; its protocol/source/result bytes are preserved in the independent Revision10 prework archive and original Revision9 validation archive, with immutable acceptance SHA256e52254baf092b836bc51f28e8996f3ab8e088c26e92e3d0a869bce4969b40b17. Installed23.0.0. The owner approves all six concrete POSTACCEPTANCE_AUDIT_REV9.md repairs and a fresh independent52-row once-only Revision10 acceptance at300s,pools0,zero performance refactoring. Preflight<=300s/peak<=300 includes full curriculum,5+audit generations,18pending fixture and actual final security/scoring/serializer paths. Freeze20 independent heldout scenarios before runtime coding. All other gates unchanged:52rows,integrated>=18/20,learned>=9/10/+20pp,retention6/6each,integrity0/0/0,voice,actualsamePIDidle10sCPU<1%RSS<512MiB,P95<2s,continuous scoped isolation,peak<=315. Only all gates passing authorizes one Chrome157 check,one full native0/zero-warning repository gate,strict at-rest caps,v24wheel build/install to .xaip_env,reports,parent commit and annotatedv24.0.0. OriginalRev1-9 bytes/results immutable;no rerun/rescore. Exclusive parallel GPT-6.1 Sol workers,no helpers/no commits,parent serial suites.

## Revision 10 consumed result and Revision 11 explicit owner authorization - 2026-11-16
Rev10 failed once native1 after52/52 rows in219.6887339s:18/20integrated,10/10learned vs1/10control,+90pp,retention5/6each,mandatoryI03/I13failed,integrity0/0/0,voice/10sidle/isolation/P95/peakpassed. Original acceptanceSHA256f8aa641a9ad8f84eca43c92cedb95f92442d93ecb58d3c2b8c4a3d943751c5ac and consumedlock563a9f91f7a39781297ae847fdfe64c78976e2867807ab0e2c9b07aaa0081c6b immutable. Owner explicitly approves both POSTACCEPTANCE_AUDIT_REV10.md repairs, fresh independent once-onlyRev11 at300s,pools0,zero performance refactoring, and ONLY activebytes16MiB(<16,777,216). All file/category/whole-tree limits and quality gates unchanged. Freeze20 independent heldouts before runtime coding; disjoint fullshape preflight must include declared executedUndo roles afterreport/restart, authenticated transaction-only Undo and missing/forged/mismatch/readiness negatives, implicit owner needs_to action/object/date and corrections/competing goals, prior security/bothserializers, completecurriculum/botharms/5+audits/18pendingfixture,peak<=300. PreserveRev1-10 bytes/results. Only all52 and every mandatory acceptance gate passing authorizes oneChrome157,one fullnative0/zero-warning repositorygate,strict amended atrestguard,v24wheelbuild/install to .xaip_env,reports,parentcommit/annotatedv24.0.0. No acceptance rerun/rescore. Installed23.0.0 until successful authorizedseal. ParallelGPT-6.1Sol exclusivefileownership,nohelpers/nocommits,parentserialsuites.

## Revision 11 consumed result and Revision 12 explicit owner authorization - 2026-11-17
Rev11 failed once native1 after52 observation rows in189.6690408s:15/20 integrated,10/10learned vs1/10control,+90pp,retention4/6each,integrity0/0/0,voice/10sidle/isolation/P95/peakpassed. Rejected report events were lost by a nullable-plan scoring exception; some later steps unrun. Immutable acceptanceSHA256261d82ac6a6515a33d1de778fd6277c2491c69f64a637b09a99aa976f3e19a66 and consumedlocka94aa038719d157aaff81e0ec9b8ec4d0d5dc6b5e872cb6c48236306c28abd05 remain unchanged. Owner approves six POSTACCEPTANCE_AUDIT_REV11.md groups and fresh independent once-onlyRev12 acceptance300s/pools0, development360s, and ONLY activebytes20MiB(<20,971,520). All other caps/gates unchanged, zero performance refactoring. Lock20 independent heldouts before runtime coding. Disjoint fullshape must cover debt/date/context, private zero-read tell-me refusal, historical inspection introductions, observed quantity/source, Make-report grammar, null/malformed/hash mismatch receipts and captured scorer failures saved once/laterunrun, priorUndo/auth/security/needs, bothserializers/fullcurriculum/botharms/5+audits/18pendingfixture,peak<=300. Acceptance all52/everymandatorygate/peak<=315 required before oneChrome157,onefullnative0/zero-warningrepositorygate,strictatrestguard,v24wheelbuild/installto.xaip_env,reports,parentcommit/annotatedv24.0.0. Rev1–11bytes/results immutable,no rerun/rescore. Installed23.0.0 until successful seal. Exclusive parallelGPT-6.1Solworkers,nohelpers/nocommits,parentserialsuites.

## Revision 12 serial continuation and active-byte amendment - 2026-11-18
The owner explicitly approved: "Approve only active cap to 26 MiB and continue."
Only active bytes become strictly below27,262,976. Active/category file limits,
historical/memory/recovery bytes, whole-tree files/bytes and every acceptance
quality gate remain unchanged. No writes to releases/ are authorized, including
its manifest or archives. Preserve new validation evidence under XAIP_CORE/docs/.
Single parent agent, strict serial order, zero subagents, zero performance
refactoring. Rev12 acceptance remains unconsumed after the fullshape001 native1
negative; retain its original source/result/archive bytes unchanged. The two
concrete Rev12 harness binding repairs are allowed under the approved evaluator
scope. A fresh passing development audit/review/lint/source freeze is required
before the still once-only300s/pools0 acceptance. All conditional release gates
remain mandatory; build any current wheel under XAIP_CORE/, outside releases/.

## Revision12 consumed result and Revision13 explicit owner authorization - 2026-11-19
Rev12 native1/41.2804778s/26of52rows/integrated18of20/retention-before2of6; training registry error before exposure, transfer/after/acceptance-idle unrun. Original protocol00dcc78bab22dc8acad460c26e7bb2db168fcaa93312a5191a6b902e3128bed1, acceptance7425ad5e6e1eb45a454122402b22341a3cf6eaa29d4396e311ebbd14283032a4 and consumedlockc4c1de85ebc22bf26bacfb261b12605ab0e1480e74068b1fd42d92d7dcaffabb remain immutable. Owner approves six correctness/harness groups and bounded docs-only receipt lookup, fresh independent Rev13 heldout20 before runtime edits, development360s/fullshape52/completecurriculum/botharms/5+audits/18pending/bothserializers/voice/10sidle/peak<=300, acceptance300s once/pools0. Mandatory pre-freeze assertion resolves exact frozen curriculum hash via _rev9_source_projection. Active<27262976 only; all other caps/gates unchanged. Zero subagents, single parent serial, zero performance refactoring, zero writes to releases/ including manifest. Only all52/everymandatorygate/peak<=315 passing authorizes oneChrome157, onefullnative0/zero-failure/zero-warningrepositorygate, docs-only consolidation/exact atrestguard, source-bound v24wheelbuild/install to .xaip_env, reports, parentcommit and annotatedv24.0.0. Installed23.0.0 until successful seal. Rev1-12 bytes/results immutable; no rerun/rescore.

## Revision13 active-byte amendment - 2026-11-19
The owner explicitly approved: "Approve only active cap to 32 MiB and continue." Only active bytes become strictly below33,554,432. All file/category/whole-tree limits and acceptance quality gates remain unchanged. Zero writes to releases/, zero subagents and zero performance refactoring. Preserve Fullshape001 and every negative unchanged; fresh passing360s development/review/lint/source freeze still required before unconsumed once-only300s/pools0 Rev13 acceptance and conditional release seal.

## Revision13 consumed checkpoint and Revision14 explicit owner authorization - 2026-11-19
Rev13 failed once native1,52/52rows,20/20integrated,6/6retention each,8/10learned vs1/10control,+70pp,integrity4/0/2. Protocol/curriculum fixed alias destination mismatch documented; original scores/results immutable. Owner approves evaluator-only Rev14:20fresh independent heldouts before evaluator edits, mandatory100%alias-oracle agreement with unchanged curriculum/projection bytes, both fixed aliases/new sources/botharms/bothserializers in360sfullshape; once-only300s acceptance,pools0. Zero runtime/cognition changes,zero performance refactoring,zero subagents,zero releases writes. Active<32MiB with preauthorized<36MiB active-only evidence/wheel contingency; all othercaps/gates unchanged. Same unchanged runtime isolation facade300s/360s routes are reused with explicit Rev14 evaluator identity. Onlyall52/everymandatorygate passing authorizes oneChrome157,onefullnative0/zero-warningrepositorygate,docs-only consolidation/strictguard,v24wheelbuild/install to .xaip_env,reports,parentcommit and annotatedv24.0.0.
