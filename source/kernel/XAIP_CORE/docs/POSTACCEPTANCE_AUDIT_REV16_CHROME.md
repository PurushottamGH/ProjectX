# Post-acceptance audit — Revision16 Chrome157 storage negative

Status: read-only audit. Owner-approved for the Revision17 Chrome and release protocol. No runtime source was edited.

## Scope

Revision15 acceptance is consumed and authoritative: native exit 0, 52/52 rows, 20/20 integrated, 10/10 learned versus 1/10 control, 6/6 retention before and after, integrity 0/0/0, and all 175 accepted source hashes unchanged. The single owner-authorized Revision16 Chrome-only retry was then consumed once and failed at storage admission. This audit examines that negative only. It does not rerun, rescore, or alter Revision15 or Revision16 bytes.

Evidence preserved byte-for-byte:

- `XAIP_CORE/docs/PHASE40_REV16_CHROME_NEGATIVE_EVIDENCE.tar.xz`: 69,072 bytes, sha256 `6dfca09ff4ad2ff966228b82e37598b6bb00261a32a576aa3bb4c6344713dece`, 162 members, 3,853,450 raw member bytes. The ephemeral `.brain-key` is excluded by name and no key material remains.
- `XAIP_CORE/docs/PHASE40_REV16_PREWORK_EVIDENCE.tar.xz`: 725,104 bytes, sha256 `3fcfd939312702090de4d6b6f4f4542dfa442edbc25a1f2a48b6b24b45676b41`.
- Revision16 receipt: 32,210 bytes, sha256 `7df848acd22a52ec5aa54f2f9c1df7f0fefdf8e392be129d74a79a6713c50fe9`.
- Revision16 delta ledger: 17,827 bytes, sha256 `4d4bc20428c5d9c9bc9a266ad7b2e574121515403e5da03d07388b88e45c2ac7`.
- Revision16 protocol: 26,130 bytes, sha256 `ece8f353b63b352464fbe9e6334ecfcc9cd13df14443e161b3164f8fe9609183`.
- Revision16 consumed lock: 1,055 bytes, sha256 `ada655367170151254fc37d2ffc43ee342ec327ffb14de7e6aa4e4f197258f2a`.
- Revision16 dry projection: 2,777 bytes, sha256 `f5fb5c9736e0e7aa522455339ee75d28846188640589058c38b36a067c33f996`.

## Result

Chrome157 (`Chrome/157.0.8103.79`) was verified. The native process exited 1 after 3.531 seconds. Storage admission aborted at 417 files / 85,398,547 bytes; the observed peak was 418 files / 85,462,153 bytes. The owner file cap was 410, so the file cap was breached. The whole-tree byte cap was 146,800,640, so the byte cap was not breached: the peak used 58.2% of the byte allowance.

The abort threshold was 405 with a 5-file native-write reservation. The restored 76-file warm profile grew to 143 files / 3,685,584 bytes, a growth of 67 files / 1,941,618 bytes. The frozen pre-launch projection had assumed 41 files / 1,314,792 bytes, so it under-projected the profile by 26 files / 626,826 bytes. The pre-launch projection was 399 files / 92,785,476 bytes, only 6 files below the 405 abort threshold. The actual transient peak therefore crossed both the projection and the owner cap.

No browser action, screenshot, push-to-talk click or microphone recording ran: `actions` and `screenshots` are empty, `js_errors` is empty, and `ptt_clicked` and `live_microphone_recording` are false. The secondary shutdown observation was `ConnectionResetError`, not the primary failure. The primary failure was `storage_admission` with reason `reserved_native_write_slots_reached`.

## Root cause

The failure was solely a transient Chrome 157 profile file-count growth. The profile is an in-flight browser artifact set, not ProjectX runtime state. The harness correctly stopped the browser when the measured whole-tree inventory reached its declared threshold. The failure was caused by carrying the 410-file at-rest cap into the browser's transient in-flight state and by projecting 41 profile-growth files when the same warm profile had already demonstrated 67 files of growth.

No runtime defect is indicated. The server and browser launcher reached the storage admission check; the monitor then observed the profile expansion and terminated the browser before the page load and functional checks. The delta ledger classified the run's additions and found zero unknown files and zero removed files. The 175 Revision15 source hashes were independently reverified after the negative and all matched exactly.

## Cap finding and Revision17 requirements

The owner approved these amendments to prevent a repeat storage/file-count abort:

- Transient whole-tree physical file cap for the Revision17 Chrome check and the full repository gate: at most 650 files.
- Chrome abort threshold: 620 files.
- Native-write reservation: 10 files. Because 650 minus 10 equals 640, the declared 620 threshold also carries an explicit 20-file safety margin; the harness records both the reservation and that margin.
- Active-only byte cap: strictly below 58,720,256 bytes (56 MiB).
- Whole-tree byte cap: strictly below 146,800,640 bytes, unchanged.
- `releases/` is untouched; historical remains 12 files / 33,548,678 bytes.
- Zero edits to `XAIP_CORE/src/xaip/`; the 175 Revision15 accepted source hashes remain immutable.
- At-rest cleanup must leave zero `.phase*` scratch, zero `__pycache__`, zero Chrome processes, zero unclassified files, and the genuine 29-file recovery set protected.

Revision17 must use the observed 67-file / 1,941,618-byte profile growth in its pre-launch projection, retain every Companion, Web Mind, screenshot, push-to-talk/voice and non-mutation check, execute exactly once, and require native exit 0 before the full repository gate.

## Conclusion

Revision16 is a consumed harness/capacity negative, not a runtime regression. The bytes stayed well below the byte cap; the file-count cap was breached by transient Chrome profile growth. The corrected transient policy has sufficient file headroom while preserving the runtime acceptance and the 175-source binding. The owner authorization for the fresh once-only Revision17 protocol and the final v24.0.0 seal is recorded separately.
