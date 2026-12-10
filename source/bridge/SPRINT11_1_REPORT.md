# SPRINT 11.1 REPORT — ProjectX v32.1.0 "Live Audit, Defect Fixes & Desktop HUD Craft"

Status: COMPLETE (filled after final serial verification; numbers below are measured).

Repository: `C:\Users\Purushottam\Documents\ProjectX_Bridge` (Ring 1).
Base commit: `f1b1c620ed10089ce46c27aed3d0b51745004d6f` (v32.0.0).
Ring 0 (`C:\Users\Purushottam\Documents\ProjectX`, HEAD
`c28c238afaea3d25eb574ca557bf890cbd7fa32f`) was never written.

## Ring 0 byte-identity (6/6 PASS, before and after)

| Invariant | Expected | Measured before | Measured after |
| --- | --- | --- | --- |
| HEAD | `c28c238afaea3d25eb574ca557bf890cbd7fa32f` | match | match |
| `git status --porcelain` SHA-256 (UTF-8 BOM + CRLF) | `a1de07a4d1c5ac801b9bbbcefbcdcfe072bb92285d80bf31fc1238683b0d0187` | match (12 pre-existing owner entries) | match |
| `.git/index` SHA-256 | `c57650f2f1d6624f282f357d87f44ba2e16759124191c7b45f83bc2166fe7fb9` | match | match |
| `__pycache__` under `XAIP_CORE/src/xaip` | 0 | 0 | 0 |
| Non-`.git` files / bytes | 274 / 92,907,308 | 274 / 92,907,308 | 274 / 92,907,308 |
| `repo_hygiene.py --json` violations | 0 | 0 | 0 |

Promoted model artifacts byte-identical (FP32 + INT8, before == after):

| Artifact | Bytes | SHA-256 |
| --- | --- | --- |
| Cortex-v2 `weights.npz` | 22,062,443 | `4B3F90904074F0817ADD95D51249C60260199CB05B008BC41C56BBA77BF426EF` |
| Cortex-v2 `weights_int8.npz` | 7,009,086 | `8DB84DD87897EEFFB0848BE161FF27557CCB7203C3E2AE4BAB99ED899A495282` |
| VoiceRealizer `weights.npz` | 13,596,603 | `DF6471353AF7E7E44201726EA14E9DADC7A1C24581FF3528E08F61F67215A393` |
| VoiceRealizer `weights_int8.npz` | 4,413,979 | `22F28785B4B83F53B6B640A824B80A2C41E498C2B4382F644016B6F9A57B8FA3` |

## Phase 1 audit findings (v32.0.0) and fixes

Audit method: full read of `SPRINT11_REPORT.md`, `hud_app.py`, `win32_tray.py`,
`win32_context.py` (the desktop-eyes primitives; there is no `desktop_eyes.py`),
`workspace_eyes.py`, `live_chat.py`, `causal_graph.py`,
`epistemic_ledger.py`, `voice_lifecycle.py`, `launcher.py`,
`start_projectx.ps1`, plus a live headless probe
(`.scratch/sprint11_1/audit_probe.py`) exercising a real `HudWindow`/
`HudController` and the tray capture path.

| # | Defect (measured) | Root cause | Fix in v32.1 | Regression test |
| --- | --- | --- | --- | --- |
| 1 | Bright-white native `tk.Scrollbar` against the dark HUD | `tk.Scrollbar(output_frame, ...)` | `DarkScrollbar` canvas widget: slate `#2a3444` thumb on `#0f141c` track, drag `moveto`, trough paging, mousewheel `scroll`, thumb auto-hides when all fits | `test_v321_dark_scrollbar_replaces_native_and_syncs` |
| 2 | No `Brief` or `Eyes` controls in the action bar | Only Hide/Voice/Clipboard buttons existed | `Brief` button (`trigger_brief`, async) + `Eyes: OFF/ON` pill (teal when ON), one shared `WorkspaceEyes` mirrored to `session.eyes` | `test_v321_brief_button_runs_brief_async_without_blocking`, `test_v321_eyes_pill_default_off_syncs_and_keeps_ring0_lock` |
| 3 | Blank startup void: transcript opened as `"\n"` | Nothing rendered until the first turn | Grounded startup card (version, router·precision, voice, RSS hints, quiet heartbeat cue, active window) tagged `startup` | `test_v321_startup_card_and_placeholder_never_submits` |
| 4 | No input placeholder; placeholder-shaped text would submit as a user turn | Empty `Entry`, submit read raw text | Muted placeholder `Ask ProjectX, /brief, /eyes, or press Ctrl+M to speak...`; clears on focus/keypress, restores on empty blur, stripped in `_on_submit` and rejected in `HudController.submit` | same test |
| 5 | `Active: (no external window)` on initial `-ForegroundTray` open and after tray/hotkey when the HUD/taskbar owned the foreground | `show()` with `snapshot=None` captured nothing; tray read HWND and title/process in two separate racy queries; no Z-order walk; `Shell_TrayWnd` never skipped | `walk_z_order` + `external_foreground` (`GetWindow(GW_HWNDNEXT)`, class/visibility/title from the *same* HWND); tray `capture_foreground` uses adapter primitives when present; `HudWindow.show()` captures before stealing focus; controller rejects own-HWND/`Shell_TrayWnd` snapshots | `test_v321_zorder_walk_skips_own_hwnd_and_shell_tray` |
| 6 | Deictic eyes phrases (`"what broke here?"`, `"explain this error"`) fell through to generic chat | `HudController` never consulted `is_eyes_query` | Routes to `WorkspaceEyes.inspect(query=text)` (single-turn activation, opt-in switch untouched), secret-scrubbed, Ring 0 blocked | `test_v321_deictic_eyes_and_brief_phrases_route_locally` |
| 7 | `"brief me"` / `"what should I do next?"` fell through to generic chat | No natural-language brief route in the HUD | `_BRIEF_QUERY_RE` routes to the four-surface brief (`_execute_brief`, shared with `/brief`) | same test |
| 8 | Header showed `Router: cortex_v2` with no precision; `VR1` only when the realizer was already active | No precision surface in HUD labels | `cortex_v2·INT8 | VR1·INT8` (FP32 when applicable) via model `int8_active`/`precision`; `status_bar_text` keeps `VoiceRealizer-v1·INT8` | `test_v321_precision_header_and_voice_badge_live` |
| 9 | HUD `/eyes` created a private `WorkspaceEyes` never synced with the session | Lazy `getattr(self, "eyes")` on the controller only | `_ensure_eyes()` adopts/creates once and mirrors `session.eyes`; `eyes_enabled()` peeks without creating | eyes pill test |
| 10 | `/quant` did not exist as a command (CLI or HUD) despite being a documented surface | Only `quant_info()` on the models | `/quant` in CLI (`_print_quant`, `_quant_line`) and HUD (`intent="quant"`), guarded for inactive/fake models | `test_v321_quant_command_reports_int8_state` |
| 11 | Transcript had no visual distinction for user/reply/PUSHBACK/R3/HARD_REFUSED/redacted | `_append_line` inserted untagged text | Dark tags: `user`, `reply`, `pushback`, `confirm`, `blocked`, `redacted` (both `<REDACTED>` and `[REDACTED]`/`[SecretFirewall`), `startup`, `diagnostics`, `voice`, `muted`. `HARD_REFUSED` still never shows Confirm | `test_v321_transcript_tags_redacted_blocked_and_confirm` |
| 12 | (Found by the new tag test) redacted-span tagging missed the text: Tk inserts at `"end"` *before* the implicit final newline | Searched from `index("end")`, past the inserted line | Search from `index("end-1c")` | same test |

Checked and **not** defects (recorded honestly):

- Voice button / `Ctrl+M`: enqueues on the worker (non-blocking), `DEGRADED_LOW_MEM`
  surfaces via the existing lifecycle copy, header re-reads voice state every
  pump. No freeze found.
- `Esc` hide vs Quit: hide only withdraws; tray `close()` unregisters the
  hotkey, deletes the icon (`NIM_DELETE`), destroys the window — existing
  tests cover exception/SIGINT teardown; smoke proof shows `tray_cleaned`.
- `/brief` on an empty/fresh mind: graceful bullets, no raw ISO stamps
  (`strip_raw_iso_for_voice` verified; it preserves a user-typed `..` in echo
  text, which is input, not generated copy).
- Secret redaction in the transcript path: user/reply text passes
  `redact_secrets`; diagnostics intentionally keep SHA-256 prefixes visible
  (same as Sprint 11 `/cortex` output).
- `start_projectx.ps1`: `-Tray` hidden launches `pythonw.exe` (`-WindowStyle
  Hidden`); foreground/smoke modes use `python.exe` so telemetry reaches the
  console. No race or Ring 0 cleanup bug found. Untouched.

## v32.1 HUD craft summary

- Dark canvas `DarkScrollbar` (see #1).
- `Brief` + `Eyes: OFF/ON` pills alongside Hide/Voice/Clipboard, compact
  right-aligned group; Eyes ON is muted teal (`#123a44`/`#39c5cf`).
- Header: `ProjectX v32.1` | `Router: cortex_v2·INT8 | VR1·INT8 | Voice: COLD | <RSS> MiB` | `READY` badge.
- Startup card + placeholder (see #3/#4).
- Z-order external capture (see #5): captured HWND/title/process/class always
  describe the same window; locked Ring 0 windows may be *named* as read-only
  context but `WorkspaceEyes` still hard-blocks Ring 0 paths (firewall test).

| 13 | `/recall` printed raw ISO timestamps live (`2026-12-09T12:29:34Z`) | CLI called `format_recall` with no `now=` and no sanitizer | Pass `now=time.time()` and run `strip_raw_iso_for_voice` at the print surface (replay now shows `Dec 9`) | `test_recall_cli_surface_never_prints_raw_iso` (`tests/test_temporal_format.py`) |

## Verification (serial, after final edit)

Command env: `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`, BLAS pins `1`,
TEMP under the system temp (never `.scratch`), venv
`C:\Users\Purushottam\.xaip_bridge_env`, all suites strictly serial.

| Suite | Final recorded result | Wall |
| --- | --- | --- |
| Fast (`-m "not slow and not audio"`) | **797 passed, 0 failed, 0 skipped, 26 deselected, exit 0** (44.04 s pytest) | 45.22 s |
| Slow (`-m "slow and not audio"`) | **24 passed, 0 failed, 0 skipped, 799 deselected, exit 0** (397.10 s pytest) | 398.32 s |
| Audio (`-m "audio"`) | **2 passed, 0 failed, 0 skipped, 821 deselected, exit 0** (7.25 s pytest) | ~8 s |
| **Total collected** | **823 = 797 fast + 24 slow + 2 audio** (v32.0: 813; +10 new tests, none deleted/skipped/slowed) | |

Flake disclosure (nothing hidden, nothing loosened):

- Fast attempt 1: `793 passed, 2 failed` — the two pre-existing latency
  micro-benchmarks from SPRINT11 negative 2
  (`test_p1_memory_union.py::test_ram_under_2mib_and_query_latency_under_5ms`,
  `test_quant_and_kv_cache.py::test_quant_engine_per_channel_exactness_and_benchmark`,
  `copyto_matmul 150.648 > astype_dot*1.15`). Both passed in isolation (1.58 s)
  on untouched code paths, and the final fast run above passed with them.
- Slow attempt 2 (after the recall-surface edit): `23 passed, 1 failed` —
  `test_cortex_v2_int8_kv_cache_quality_and_safety` measured INT8/FP32 p95
  ratio `1.1048` vs the `1.10` bound (best of two interleaved passes;
  p95 22.86 ms vs 20.69 ms). Isolated re-run 1 failed identically (1.1048),
  isolated re-run 2 passed (46.13 s), and the final slow run above passed
  24/24. The quant code is untouched by v32.1; this is the documented
  memory-bandwidth floor variance (SPRINT11 recorded 1.047–1.086 on this
  laptop). The gate was **not** loosened.

### Live proofs

**Proof A — ambient tray smoke** (`.\start_projectx.ps1 -Tray -SmokeExitAfter 3`, exit 0):

```json
{"ambient_rss_mib": 76.5, "hotkey": "Ctrl+Alt+Space", "cortex_v2": true,
 "voice_realizer": true, "voice_state": "COLD", "tray_registered": true,
 "tray_cleaned": true, "heartbeat_pending": 2}
```

Ambient RSS **76.5 MiB ≤ 135**; orphan Ring 0 processes after exit: **0**.

**Proof B — CLI + voice-warm RSS:** CLI `/status` process RSS **68.8 MiB ≤ 95**.
Voice probe: baseline 29.9 MiB → Piper+Whisper warm 237.9 MiB → +VoiceRealizer
INT8 245.3 MiB → real synth→transcribe roundtrip **260.6 MiB ≤ 305**
(95,788-byte WAV in 0.334 s; Whisper heard `Project X-Boys is warm and ready.`)
→ `close()` **2.4 MiB ≤ 10**, `warm_count 1`, `unload_count 1`.

**Proof C — verbatim live replay** (25 turns, real Ring 0 transport, scratch
mind; full transcript `.scratch/sprint11_1/live_replay_v321.txt`, exit 0).
Highlights verbatim:

```
turn  2 > delete notes.md
        [R3 | confirmation_required | intent=action_dag | 26 ms] At the moment, please confirm before I delete that file.
turn  3 > confirm
        [R3 | refused | intent=refused | 0 ms] Confirmed. This build still won't perform irreversible actions - please do that one yourself.
turn  4 > copy notes.md into backup
        [R2 | ok | intent=copy | 879 ms] Copied notes.md into backup. Say undo if you didn't want that.
        tx_id=1bc1eac965574969b9293594d4aac59f executed=True
turn  5 > undo that
        [R0 | ok | intent=undo | 267 ms] Undone. That change is reversed.
turn  7 > Run tests in ProjectX
        [R3 | blocked | intent=action_dag | 25 ms] Just wrapped up, that step is blocked because ProjectX is permanently R0-locked and cannot be overridden.
turn  8 > what happened with notes
        [R0 | ok | intent=continuity | 1 ms] You last worked on notes.md just now, copying notes.md into backup.
turn 12 > /eyes OPENAI_API_KEY=sk-proj-abc1234567890xyzFAKE
        No active repository or diagnostic errors detected. Scrubbed 1 secret pattern(s).
        [SecretFirewall scrubbed 1 secret(s)]
turn 15 > /cortex
        Cortex-v2: active (ProjectX v32.1)
          weights_sha256: 4b3f90904074f0817add95d51249c60260199cb05b008bc41c56bba77bf426ef
        VoiceRealizer-v1: active (ProjectX v32.1)
          neural_fallback_count: 0
turn 16 > /quant
        Cortex-v2: INT8+KVCache scheme=w8a32_per_channel int8=7009086B fp32=22062443B keys=58
        VoiceRealizer-v1: INT8+KVCache scheme=w8a32_per_channel int8=4413979B fp32=13596603B keys=48
turn 22 > /teach morning check => check git status in replay_ws
        skill 'morning check' compiled: 1 grounded step(s)
turn 23 > morning check
        [R0 | ok | intent=skill_executed | 75 ms] In short, the tree in replay_ws is clean.
summary: {"backup_exists": false, "cortex_precision": "INT8+KVCache", "notes_restored": true,
"rss_mib": 84.1, "torch_imported": false, "transformers_imported": false, "turns": 25,
"tx_ids": ["1bc1eac965574969b9293594d4aac59f"], "version": "32.1.0", "voice_precision": "INT8+KVCache"}
```

Script assertions (all green): fake key absent from every reply line,
`[SecretFirewall scrubbed 1 secret(s)]` present, `neural_fallback_count: 0`,
zero raw ISO timestamps in replies, skill compiled, notes restored after undo,
`"torch" not in sys.modules` and `"transformers" not in sys.modules`. Orphan
Ring 0 processes after replay: **0**.

## Preserved negatives / honest limitations

- Two pre-existing latency micro-benchmarks flaked once under full-suite load
  and passed in isolation (same phenomenon recorded in `SPRINT11_REPORT.md`
  negative 2; left untouched, not loosened):
  `test_p1_memory_union.py::test_ram_under_2mib_and_query_latency_under_5ms`,
  `test_quant_and_kv_cache.py::test_quant_engine_per_channel_exactness_and_benchmark`.
- Deictic eyes/brief routing is implemented in the HUD controller path. The
  raw CLI session (`BridgeSession.handle`) still answers `"what broke here?"`
  and `"brief me"` as unknown intents (replay turns 10 and 13 above); the HUD
  ships the routing, the bare session does not claim it.
- `/sleep status` in the scratch replay mind reports `rejected … C: refused no
  promoted Cortex-v2 checkpoint to consolidate` because the replay mind is a
  fresh scratch copy without checkpoints (models are loaded read-only from the
  promoted native mind). Expected in the harness, not a shipped-path defect.
- CLI `inspect` replies quote watched-workspace file content verbatim
  (owner-readable files in the owner's own workspace); the HUD transcript
  redacts secrets at display (`<REDACTED>`), and Workspace Eyes scrubs before
  storage/display. No Ring 0 content is ever quoted this way (Ring 0 is
  locked/read-only and blocked by the firewall).
- Tray Z-order walk needs the live Win32 adapter methods; headless doubles
  without them keep the legacy single-query path (covered by the walk unit
  test with injected callables).

## Reproduce

```powershell
$env:PYTHONHASHSEED="0"; $env:PYTHONDONTWRITEBYTECODE="1"
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
$env:TEMP="C:\Users\Purushottam\AppData\Local\Temp\opencode\s11_1"; $env:TMP=$env:TEMP
$py = "C:\Users\Purushottam\.xaip_bridge_env\Scripts\python.exe"
& $py -B -m pytest tests -m "not slow and not audio" -p no:cacheprovider
& $py -B -m pytest tests -m "slow and not audio"    -p no:cacheprovider
& $py -B -m pytest tests -m "audio"                 -p no:cacheprovider
& $py -B .scratch\sprint11_1\live_replay12_base.py
.\start_projectx.ps1 -Tray -SmokeExitAfter 3
```

---

# Addendum � Sprint 11.1.1, ProjectX v32.1.1 "Live Desktop Bug-Fix Patch"

Base commit: `20cdaec4bb6f62a76bb07607f60b42ec41ad8f13` (v32.1.0). Ring 0
byte-identity re-verified 6/6 before and after (same table values as above);
both promoted brains byte-identical (FP32 + INT8 SHA-256 unchanged).

## The six live-desktop bugs and fixes

1. **Slash parity.** HUD `/teach` previously fell through to the session
   "CLI command" refusal. `HudController._handle_slash_command` now keeps its
   HUD-local fast paths (`/cortex`, `/quant`, `/context`, `/voice`, `/brief`,
   `/eyes`) and routes every other slash command through the shared
   `live_chat._handle_command` dispatcher on the background worker
   (`/teach`, `/skills`, `/forget-skill`, `/sleep`, `/heartbeat`, `/snooze`,
   `/threads`, `/recall`, `/why`, `/causes`, `/help`, �; `/quit` is guarded to
   a tray message instead of exiting the HUD). The dispatcher gained the two
   missing surfaces: `/sleep status` / `/sleep rollback [both|cortex|voice]`
   (bare `/sleep` still consolidates) and `/causes [topic]` (verified causal
   chains, ISO-stripped). Deictic eyes/brief phrasing is now routed inside
   `BridgeSession.handle` (`_handle_deictic`, shared `is_brief_query`), so CLI
   and HUD behave identically; the HUD keeps its richer foreground/clipboard
   context on the same single-turn contract. Regression tests:
   `test_v3211_hud_teach_compiles_skill_via_shared_dispatcher`,
   `test_v3211_hud_slash_skills_via_dispatcher`,
   `test_v3211_bare_cancel_noop_and_session_deictic_parity`,
   `test_taught_skill_executes_via_session_handle`.
2. **Voice idle unload.** `VoiceLifecycleManager` had a watcher thread but no
   public poll hook, and a watcher exception would die silently. Added
   `maybe_unload_idle()` (guarded, returns True iff it unloaded), hardened
   `_watch_idle` against exceptions, and the HUD main loop now polls
   `hud.poll_voice_idle()` every `VOICE_IDLE_POLL_S = 5.0`s, refreshing the
   header (`Voice: WARM` -> `Voice: COLD`) and tray tooltip on unload.
   Regression: merged into `test_v321_precision_header_and_voice_badge_live`
   (real manager, `idle_timeout_s=0.15`, fake clock: poll no-ops before idle,
   unloads + refreshes after).
3. **Pushback reversal after self-repaired copy + undo.** Root cause found by
   live reproduction: the matching machinery (world-model FILE thread marked
   `reversed` via `last_tx_id`/`undone_tx_id`, stance class 3 keyed on the
   reversed SOURCE filename + copy verb, destination-agnostic) was correct,
   but the HUD session builder never constructed `P1MemoryUnion`,
   `StanceEngine`, or `SleepConsolidator`, so `session.stance is None` in the
   HUD and pushback could never fire there (also silently disabling `/recall`
   and `/sleep` in the HUD). `_build_session` now wires all three exactly like
   the CLI session. Regression: `test_end_to_end_copy_undo_copy_triggers_pushback_pause`
   (mock Ring 0 + promoted Cortex-v2 + `vault`->`VoiceCopies` alias: copy ->
   undo -> copy pauses with "recently reversed", alias destination pauses too),
   `test_reversed_file_thread_pauses_copy_to_alias_destination`,
   `test_v3211_hud_build_session_wires_stance_p1_sleep`.
4. **Core-test timeout.** `dev_hands.CORE_TEST_TIMEOUT_S = 120` (was a hard-coded
   30s `subprocess` timeout that the ~44-55s core suite now exceeds);
   `run_tests(..., timeout_s=...)` stays injectable. Regression:
   `test_core_timeout_default_120_and_injectable` (fake runner asserts the
   passed timeout value; zero real waiting). The pinned assertion in
   `test_plan_dag_and_dev_hands.py` was updated 30 -> 120. The canned SFG
   "timed out after 30 seconds" cause label in `discourse_planner` is
   grammar-frozen training surface and was deliberately left unchanged
   (detection is substring-based on "timeout").
5. **Bare cancel.** `BridgeSession.handle` intercepts bare
   `cancel`/`nevermind`/`never mind`/`abort` when nothing is pending (no R3,
   no stance pause, no teach/reflection/micro prompt) and returns
   `"Nothing pending to cancel."` (`intent=cancel_noop`) without recording a
   turn � no wake/reflection pollution. Bare `cancel` against a pending
   stance pause cancels it (`"Cancelled. Nothing was run."`); against a
   pending R3 it still falls through to the existing confirmation path.
   Regression: `test_v3211_bare_cancel_noop_and_session_deictic_parity`.
6. **HUD visuals.** Badge mapping is now explicit: `ERROR` dark red
   (`error_bg #4a2226`), `BLOCKED`/`REFUSED`/� dark red (`blocked_bg`), never
   the green OK palette; `CONFIRMATION_REQUIRED` and `pushback` amber;
   `THINKING`/`WARMING`/`CLARIFY` muted blue; only `OK`/`READY` green.
   Bulleted replies (`- `) now break after `ProjectX:` so the first bullet
   aligns with the rest. Regression asserts merged into
   `test_r3_badges_hard_refused_hides_confirm_and_nonblocking_worker`
   (merged, with the voice-poll asserts in the precision test, to keep the
   count of live Tk roots at the v32.1 level: repeated `tk.Tk()` creation in
   one process intermittently fails Tcl msgcat reload under full-suite load �
   observed live, both merged tests pass in full-suite context).

## Verification (serial, after final edit)

| Suite | Final recorded result | Wall |
| --- | --- | --- |
| Fast | **805 passed, 0 failed, 0 skipped**, 26 deselected, exit 0 (50.80 s pytest) | 52.36 s |
| Slow | **24 passed, 0 failed, 0 skipped**, 807 deselected, exit 0 (509.97 s pytest) | 511.59 s |
| Audio | **2 passed, 0 failed, 0 skipped**, exit 0 (17.87 s pytest) | ~19 s |
| Total | **831 = 805 + 24 + 2** (v32.1.0: 823; +8 net new tests, none deleted/skipped/weakened) | |

Ambient tray smoke (`-Tray -SmokeExitAfter 3`, exit 0):
`{"ambient_rss_mib": 81.4, "hotkey": "Ctrl+Alt+Space", "cortex_v2": true,
"voice_realizer": true, "voice_state": "COLD", "tray_registered": true,
"tray_cleaned": true, "heartbeat_pending": 3}` � **81.4 MiB = 135**, 0 orphan
Ring 0 PIDs. Ring 0 invariants 6/6 PASS after; model hashes byte-identical.

Flake disclosure (nothing hidden, nothing loosened):

- Fast attempt 1: p1 latency flake (`test_ram_under_2mib_and_query_latency_under_5ms`,
  p95 6.481 ms vs 5.0 ms budget) + one Tk msgcat `TclError` in the new
  teach test. The Tk failure was a test-structure issue (too many live Tk
  roots per process) and was fixed by merging tests, not by skipping.
  Isolated re-runs of the p1 test went 1 pass / 2 fail while two orphan
  scratch Ring 0 servers from earlier probes were holding RAM on this 8 GB
  laptop; after terminating only those self-spawned processes the final fast
  run above passed 805/805. The same p1 test flaked in SPRINT11 (9.35 ms vs
  5.0 ms) and in v32.1 verification; the bound was not touched.
- Slow attempt 1: `23 passed, 1 failed` � voice-sleep gate-7
  (`test_real_voice_sleep_cycle_learns_wake_cadence_passes_gate7_and_rolls_back`)
  rejected under full-suite load; isolated re-run passed in 164.55 s (cf.
  SPRINT11 negative 6: same test, isolated 164.81 s), and the final slow run
  above passed 24/24. No gate was loosened.
