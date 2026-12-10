# Post-acceptance audit — Revision17 Chrome157 functional negative

Status: read-only audit and Rev18 proposal. No runtime source was edited. Revision15 acceptance remains consumed and authoritative; Revision16 and Revision17 Chrome negatives are consumed and must not be rerun or rescored.

## Evidence

- Rev17 archive: `XAIP_CORE/docs/PHASE40_REV17_CHROME_NEGATIVE_EVIDENCE.tar.xz`, 1,153,036 bytes, sha256 `50793c5a6bce1b831b9d0aa4bcdc13f837552c3b8ccabab68f07a8de7fea8067`, 188 members, 4,305,475 raw member bytes. The ephemeral `.brain-key` is excluded by name and was deleted with the scratch; no key material remains in the archive.
- Receipt: 74,930 bytes, sha256 `1341bc4790769dcfdd1708932feab59926f8952438574fcbcfbc1281df65bc3b`.
- Delta ledger: 20,629 bytes, sha256 `c8ecb9f58d1da7fff1b14c7bbfa500722ca388fefe634268ad72cee1ed9a75de`.
- Protocol / ready lock / consumed lock: 26,236 / 1,014 / 1,055 bytes; sha256 `f3b51367345ac0873145d055207e1686f1fcff2f757a5920c9181f2f5569283f` / `f65608e838bacb4a803540a3291c506616e3a18aa5f08816e716a8cec43b0b29` / `d2d6e37974969c2d7dce98fa3f7f55859a7ff2a2fd244805f1ec2b047baab90b`.
- Dry projection: 3,038 bytes, sha256 `ee9eba5624945e8d0d23e233e7c5d06206bd62916dc900f3e8a640c457fed8cc`.
- Audit approval: 1,632 bytes, sha256 `5e349b8ddb321030f48e3f844fee422248b681fa97ca678491c4d155c1f4a806`.

## Storage result — passed

Chrome157 (`Chrome/157.0.8103.79`) ran once. The host Chrome process exited 0 after 23.890 seconds. The harness exited 1 because the functional checks failed.

The amended transient policy passed:

- Peak: 457 physical files / 85,942,906 bytes.
- File cap: 650; abort threshold: 620; native-write reservation: 10; safety margin: 20.
- Byte cap: strictly below 146,800,640 bytes.
- Storage admission did not abort; file and byte caps were not breached; the physical monitor completed with no scan errors.
- Warm profile: 76 files / 1,743,966 bytes to 164 files / 2,736,185 bytes; growth 88 files / 992,219 bytes. The frozen projection used 67 files / 1,941,618 bytes; the actual file growth exceeded that by 21 files, but the absolute peak remained 163 files below the 620 abort threshold.
- Dry projection: 438 files / 92,987,431 bytes, margin 182. Actual pre-launch projection: 439 files / 92,894,551 bytes, margin 181.

The 650/620/10 policy is therefore validated for the file-count class of failure. No storage or byte-cap change is required for Rev18.

## Functional result — failed

The pure preview passed: `status=planned`, `success=true`, no brain or selected-tree mutation. The next three authenticated actions returned `invalid_request`:

1. `authored owner teaching`: `teach meaning: sketches => selector: .txt files`.
2. `verified learned companion copy`: `Copy sketches into "BrowserCopies" and keep originals.`
3. `owner correction`: `keep originals`.

The rendered undo control remained disabled because no verified task existed. The probe then timed out waiting for the disabled undo action. The failing checks are `owner_teaching_accepted`, `verified_copy_exact_bytes`, and `rendered_correction_verified`; the timeout is `TimeoutError: Independent browser probe did not meet declared outcome`.

Four actions and four screenshots were captured. The browser log contains three HTTP 400 responses. No push-to-talk click and no microphone recording occurred. The 15 storage/rendering/delta checks that did run were true; only the three functional checks and the overall pass were false.

## Read-only diagnosis

A clean direct HTTP replay of the same sequence — preview (`mode=plan`), `/api/status`, teaching (`mode=execute`), `/api/status`, copy (`mode=execute`) — returned HTTP 200 at every step. The teaching returned `status=taught, success=true`; the copy returned `status=completed, success=true, verified_success=true`. That replay used a fresh scratch brain and selected tree, no Chrome, and was removed after the check. The core teaching grammar accepts `selector: .txt files`; `prevalidate_selector` and `_meaning_content` both accept it.

This isolates the Rev17 failure to the browser probe path or its rendered request sequence, not the storage policy, the core teaching grammar, or a missing selector capability. The exact server rejection message is not in the receipt because the harness's `public()` projection omits the response `message` field. Rev18 must capture, at minimum:

- the exact POST body for each action (mode, conversation, root, text, companion flag),
- the request or response descriptor,
- the server's `status`, `message`, `response`, `task_id`, `tx_id`, and `verified_success`,
- the rendered `busy` state before and after each action.

No runtime edit is proposed. The next browser protocol should keep the 650/620/10 storage policy, use the observed 88-file growth in its projection, and add non-mutating diagnostic capture around the teaching action. The release remains unsealed and installed version remains 23.0.0.

## Required next authorization

A concrete Revision17 audit approval and a fresh independent once-only Revision18 protocol are required before another browser check, repository gate, wheel build, install, commit, or tag. Revision17 is consumed; do not retry or rescore it.
