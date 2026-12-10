# Post-acceptance audit proposal - Revision 15 Chrome storage admission

Status: proposal only. Not approved, not executed. The consumed Revision 15
acceptance and the consumed Chrome negative are immutable. This document does
not rescore, rerun, or reinterpret them as a pass. It identifies the exact
failure mechanism and proposes a bounded harness-only repair for a fresh,
independent, once-only Revision 16 protocol.

Date: 2026-11-19

## 1. Immutable evidence

| Item | Bytes | SHA-256 |
| --- | ---: | --- |
| `XAIP_CORE/docs/PHASE40_REV15_VALIDATION_EVIDENCE.tar.xz` | 4,026,636 | `294dffc8c5be85a3d924c6c0ff9920d85243d42b57de3300736e02949991ff84` |
| Acceptance member `.../acceptance002/ACCEPTANCE_REV15.json` | 4,706,285 | `d5c331bd3e31af055cf40b151287fb1643e85fa39494fb7b0b1cfa3522bd513c` |
| Chrome negative member `.../CHROME_PREPARATION_NEGATIVE_REV15.json` | 9,537 | `3cd8d61e3d318f728b47b68b866df0322f44a1ca3fdd82bc37329813fe31da0a` |
| Chrome harness member `.../chrome_check_rev15.py` | 40,098 | `4303cb6f9b70e9bfe83dfcc53494ec4f317179f7febcee3b8e8df9df707dd528` |
| Chrome receipt member `.../CHROME_VERIFICATION_REV15.json` | 7,382 | `5c395a676cc6cda42a42c1026a85d3b91f0b8e8a4def6f06cf7cf590c47c8e9d` |
| Frozen protocol `XAIP_CORE/docs/phase40/FROZEN_EVALUATION_REV15.json` | 79,344 | `b071371b4862e0754e6ec746407c476c83c7a22f9dc6c5894afb4344e3e4295d` |
| Ready execution lock `XAIP_CORE/docs/phase40/REV15_EXECUTION_LOCK.json` | 640,148 | `e1719402c5a16a5b1e2722be84f0ce308fef48e4a566df8ef8bea90f74a56d81` |
| Consumed execution lock | 640,148 | `3b11b0376b931199a3fef27074a06ef5ca28f45f0148e6b2a22a0de80beac4fa` |

The archive has 186 members: 53 prior members unchanged plus 133 Chrome-negative
members. The ephemeral `.brain-key` was excluded from evidence and deleted from
the retired scratch. The live owner key remains at `brain/.brain-key` and is not
part of this audit.

## 2. Consumed outcome

- Revision 15 acceptance was consumed exactly once, native exit 0, all 52 rows
  and 192 steps executed. The acceptance remains a pass.
- The single authorized Chrome 157 check was consumed once. Chrome product was
  `Chrome/157.0.8103.79`. Native exit was 1 after 2.859 seconds.
- Storage admission aborted at 2.515 seconds with
  `reserved_native_write_slots_reached`. No page load, functional check,
  screenshot, action, push-to-talk, or voice recording completed.
- The top-level error was
  `ConnectionResetError: Independent browser probe did not meet declared outcome`.
  The storage abort is recorded separately inside `whole_physical_storage`.
- No pending recovery and no live private key existed after the run.

## 3. Findings

### F1. The abort was fail-closed reservation arithmetic, not a physical cap breach

The harness declared `PHYSICAL_FILE_CAP = 410`,
`BROWSER_ABORT_FILE_THRESHOLD = 390`, and therefore a
`native_write_file_reservation = 20`. It aborted when the sample reached 393
files because `393 + 20 = 413 > 410`. The owner cap itself was never reached:

| Measure | Value |
| --- | ---: |
| Pre-brain-and-browser sample | 343 files / 87,798,705 bytes |
| Immediately before Chrome launch | 351 files / 87,800,810 bytes |
| Abort sample | 393 files / 89,054,464 bytes |
| Observed peak | 395 files / 89,123,067 bytes |
| Owner file cap | 410 files |
| Owner byte cap | < 146,800,640 bytes |
| Peak file headroom | 15 files |
| Peak byte headroom | 57,677,573 bytes |

The negative receipt itself records `whole_physical_files_at_most410 = true`
and `peak_within_owner_cap = true`. The failure is therefore an admission-policy
failure, not evidence that the repository exceeded the owner cap.

### F2. The 20-file reservation was not derived from the measured native write set

The only native writes observed after the abort were the staged and final
report writes, two files, taking the peak from 393 to 395. The harness reserved
20 slots but did not record which native operations required the other 18.
The reservation may have been a reasonable conservative choice, but it is not
traceable to the actual write set, so the abort point cannot be audited as
minimal or as necessary.

### F3. The starting footprint left only 67 file slots before Chrome

The pre-brain sample was 343 files, only 67 below the owner cap. The restored
warm profile was 76 files / 1,743,966 bytes; it grew to 117 files /
3,058,758 bytes, a growth of 41 files / 1,314,792 bytes. The brain had 7 files
and the selected fixture 3 files. The two report writes add two more files.
The negative does not contain a file-level delta ledger proving every one of
the 52 added files, so the exact contribution of harness scratch versus Chrome
profile state is not fully reconstructed in the receipt.

### F4. The reported error obscures the admission decision

The top-level error is a `ConnectionResetError` raised after the storage abort
terminated Chrome. The decision itself is in `whole_physical_storage.abort_reason`. A negative receipt should name the
storage abort as the primary failure and retain the connection error only as a
secondary shutdown observation. As written, a reader could mistake the failure
for a Chrome/CDP defect rather than the harness's own storage policy.

### F5. The warm profile is the dominant dynamic contributor

The profile grew by 41 files while the browser was running. With a 343-file
baseline and a 390-file abort threshold, the remaining tolerance was 47 files;
profile growth plus the two report writes consumed 43 of those slots. The audit
must determine whether the warm profile can be prepared deterministically with
less growth, or whether the baseline must be reduced before a fresh run.

### F6. Retained scratch reduces headroom and blocks the strict at-rest guard

The current tree retains the pre-Chrome work archive and related Revision 15
scratch. At audit drafting time the categories were approximately:

| Category | Files | Bytes |
| --- | ---: | ---: |
| active | 192 | about 46.67 MB |
| historical | 12 | 33,548,678 |
| memory | 21 | 450,270 |
| recovery | 29 | 216,569 |
| unclassified (retained task scratch) | 13 | 5,303,512 |
| whole | 267 | about 86.19 MB |

The unclassified scratch is intentionally retained for this audit. It cannot
remain at final release. A fresh run must either preserve it in a declared
archive and retire it, or demonstrate that the Chrome projection fits without
retiring it. No pending recovery may be deleted.

### F7. Source binding and runtime scope remain intact

The current 175 source hashes match the consumed Revision 15 execution lock
exactly: zero missing, zero extra, zero changed. No runtime or cognition change
is proposed. The 175-source binding must remain exact in any fresh protocol.

## 4. What this audit does not claim

- It does not claim the Chrome check passed.
- It does not claim the 395-file peak was safe merely because it was below 410;
  the harness's reservation policy is allowed to be stricter than the cap.
- It does not claim the negative should be deleted, rescored, or replaced.
- It does not authorize a retry. A fresh owner-approved protocol is required.

## 5. Proposed harness-only repairs

R1. Replace the fixed `390` threshold with a frozen formula:
`abort_threshold = 410 - native_write_reservation`, where the reservation is
the exact declared native write set plus a declared safety margin. The formula
and every reserved operation must be recorded in the harness and protocol. The
audit must prove the reservation is not smaller than the observed native writes.

R2. Add a pre-launch capacity projection that uses the measured baseline,
measured warm-profile baseline, measured profile growth, brain/selected writes,
report writes, and safety margin. The projection must be <= 410 files and
< 146,800,640 bytes. Abort only when a sample or the projection crosses the
declared threshold, and record the exact trigger.

R3. Emit a file-level delta ledger from the pre-brain baseline, classifying
every added or removed entry as profile, brain, selected fixture, report,
harness scratch, or unknown. Unknown entries fail the audit.

R4. Make the storage abort the primary error. Record the connection reset only
as a secondary shutdown observation. The negative receipt must always expose
`abort_reason`, the trigger sample, the reservation, the owner cap, and whether
the cap was actually breached.

R5. Bound or reduce the warm-profile footprint without changing browser
functionality. Record the profile baseline and growth, and clean only
deterministic nonessential browser cache state. If the profile cannot be bounded
below the admission limit, reduce the retained scratch baseline instead.

R6. Preserve retained Revision 15 scratch in a declared archive, verify every
byte and hash, then retire only the copied scratch before the fresh run. The
strict at-rest guard remains a release gate. No pending recovery and no private
key may be deleted or archived.

## 6. Fresh Revision 16 once-only protocol (proposed scope)

This scope is subject to explicit owner approval. It does not execute now.

1. Freeze this audit and the repaired harness by SHA-256 before any browser
   launch. No runtime or cognition file changes. The 175 frozen source hashes
   must remain exact.
2. Perform a dry capacity projection and a harness self-check without launching
   Chrome. Record the exact baseline, profile baseline, reservation, projection,
   and threshold. A projection above 410 files or at/above 146,800,640 bytes
   fails before launch.
3. Run one Chrome 157 check, once only, with the same functional coverage as
   the Revision 15 harness: page load, screenshots, companion actions,
   push-to-talk, and voice. Storage admission must not abort. Peak must remain
   at most 410 files and strictly below 146,800,640 bytes.
4. If Chrome passes, run one full native zero-failure and zero-warning
   repository gate, then the strict at-rest consolidation guard, then build and
   install the source-bound v24 wheel into the authorized `.xaip_env`, update
   reports, commit, and create the annotated `v24.0.0` tag.
5. If Chrome fails again, halt immediately, preserve all bytes, and do not
   retry, rescore, run the repository gate, build, install, commit, or tag.
6. Preserve Revision 1-15 evidence unchanged. The Revision 15 acceptance
   receipt remains the authoritative acceptance result.

## 7. Approval requested

The owner is asked to approve or amend:

- the findings and repairs in sections 3 and 5; and
- the Revision 16 scope in section 6, including whether a fresh 52-row
  acceptance rerun is required before the Chrome check or whether the immutable
  Revision 15 acceptance remains sufficient because no runtime code changes.

No browser, acceptance, repository gate, wheel build, install, commit, or tag
may run until that approval is recorded.
