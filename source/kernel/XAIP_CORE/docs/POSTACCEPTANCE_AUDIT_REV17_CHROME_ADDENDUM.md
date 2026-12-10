# Rev17 Chrome audit addendum — exact runtime capacity cause

Status: dev diagnostic complete. No runtime file was edited. Rev18 is not locked and no Rev18 Chrome run was started.

## Exact finding

The browser sequence is now proven:

- Pure preview: `status=planned`, `success=true`.
- Teaching: `status=taught`, `success=true`.
- Copy: HTTP 400, `status=invalid_request`, message `Request did not satisfy the bounded brain contract`.

The generic HTTP message is only the server's outer error wrapper. The in-process server trace captured the swallowed exception:

`ValueError: whole physical ProjectX file or byte ceiling exceeded before write`

at `XAIP_CORE/src/xaip/environment/computer_control.py`, line 427, inside `check_projectx_capacity`. The call path was `execute_plan` -> `_brain_effect_preflight` -> `check_projectx_capacity`.

The guard hardcodes the old **410-file** whole-tree ceiling in two places:

- line 404: `if extra_files > 410 or extra_bytes >= 140 * 1024 ** 2`
- line 426: `if count + extra_files > 410 or total + extra_bytes >= 140 * 1024 ** 2`

The byte ceiling remains `140 * 1024 ** 2 = 146,800,640`, which the browser run did not reach (`85,942,906` peak). The failure is purely the file-count part of the runtime guard.

## Why the browser failed but the direct replay passed

The runtime guard counts the whole ProjectX physical tree, including the Chrome profile under `.phase34-tmp`. The direct HTTP replays stayed below 410 files and therefore passed. The Rev18 diagnostic browser profile pushed the tree to 457 peak files; the copy's `_brain_effect_preflight` reserves additional audit/atomic files and crossed the hardcoded 410 ceiling. The owner-approved transient cap is 650, but the runtime guard was never amended, so the copy is rejected before any filesystem effect.

This supersedes the earlier “browser-path only” hypothesis in `POSTACCEPTANCE_AUDIT_REV17_CHROME.md`. The browser request itself was correct; the runtime limit was the cause.

## Minimal patch

One file, two numeric literals:

- `XAIP_CORE/src/xaip/environment/computer_control.py` line 404: `410` -> `650`.
- `XAIP_CORE/src/xaip/environment/computer_control.py` line 426: `410` -> `650`.

No byte-limit change, no API change, no test change. A named constant would be cleaner but is not the minimal patch. This is a runtime edit and therefore requires the owner's explicit Option 1 authorization.

## Evidence

- `XAIP_CORE/docs/PHASE40_REV18_DEV_DIAGNOSTIC.json`: 97,352 bytes, sha256 `2724f0033296ef856c2d10e09859ca2f05a47c2769cd76cf3b216cf8ae520aa2`.
- `XAIP_CORE/docs/PHASE40_REV18_DEV_SERVER_TRACE.json`: 83,856 bytes, sha256 `3134e3460697a218279fc2b1baeb8ed4e13a74a1db33f41abb9b86ee4c574438`.
- The trace JSON contains the complete `computer_control.py` traceback and the captured request body.
- No Chrome process, `.phase*` scratch, `__pycache__`, or ephemeral `.brain-key` remains. The 175 Rev15 source hashes were not edited.

## Owner decision required

- **Option 1:** Authorize the two-literal `computer_control.py` patch (`410` -> `650`), rerun the dev diagnostic to 100% green, then lock/run Rev18 and complete the full gate and v24.0.0 seal.
- **Option 2:** Waive the Web Mind browser check from v24.0.0, run `verify_repository.ps1` on the already-passed Rev15 build, install v24.0.0, and defer the browser check to v24.0.1.

No Rev18 lock or release action will start until the owner chooses.
