# Safety And Continual Learning

## Blast Radius Physics

Every bridge action is classified before execution. When an action could qualify for two classes, the higher class wins.

| Class | Meaning | Friction |
| --- | --- | --- |
| R0 | Read only observe, query, preview or plan | No confirmation and no state change |
| R1 | Staged work in a staging area | Instant and discarded by dropping the staging copy |
| R2 | Reversible mutation with an authenticated undo record | Executes optimistically, then offers conversational undo |
| R3 | Irreversible or external action | Explicit owner confirmation of the concrete action, no auto retry, no batch approval |

An action with no authenticated receipt is never treated as R2. It is R3. Ring 1 invents no R3 capability of its own.

## Workspace Eyes

Workspace Eyes is an explicit opt in surface. The owner turns it on before any snapshot is taken. A snapshot is read only and bounded. It covers watched repositories, recent local edits and clipboard text supplied by the owner. Secrets are scrubbed before storage or display. Kernel paths are refused even when a watch alias tries to reach them.

## Causal Intent Graph

Observed local events persist as typed edges with a canonical SHA 256 over both endpoints and the payload. Before an edge can enter a brief, a why answer or a cause query, the chain is re dereferenced and every hash is re verified. Forged, mismatched or secret bearing chains are dropped. Kernel paths are blocked at ingestion.

## Epistemic Ledger

The ledger records four bounded dimensions with atomic writes and an integrity hash. It tracks accepted and overridden pushbacks per contradiction class, engaged and dismissed heartbeat nudges per signal, sleep promote and reject outcomes and owner corrections. Bounds are constant per class so the file cannot grow without limit. The ledger lets the companion calibrate its own confidence from measured outcomes.

## Certified Dual Brain Sleep

Sleep consolidation runs the same four stage cycle over both brains.

Stage A re verifies wake episodes against the authoritative store and drops any episode that cannot be reproduced.

Stage B synthesizes bounded typed dream rows validated against the real grammar and every frozen split before rehearsal.

Stage C trains the candidate in the isolated subprocess after a memory headroom check, warm started from the promoted checkpoint.

Stage D runs gates 1 to 7 with owner floors and promotes only when every gate passes.

Both brains are backed up before training. A failed gate leaves the live weights byte identical. Rollback restores either brain or both. Voice learning uses a measured novel repeat value of 48, the only swept value that learned the wake row exactly while keeping held out bijection at 0.987132.

## Continual Learning Sources

Learning data is authored curriculum, verified local experience, owner corrections and explicitly selected local files. There are no downloaded public corpora and no external training. Corpus rows redact credential shaped hex before storage. Pushback pauses a contradiction with cited evidence and resumes only on an explicit owner instruction. Hard refusals and R3 confirmation remain immutable.
