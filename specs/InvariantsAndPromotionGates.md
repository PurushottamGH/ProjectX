# Invariants And Promotion Gates

## Kernel Invariants

These invariants were verified before and after every sprint and must hold for the pristine kernel workspace.

| Invariant | Required value |
| --- | --- |
| Kernel HEAD commit | c28c238afaea3d25eb574ca557bf890cbd7fa32f |
| Status porcelain SHA 256 with BOM and CRLF | a1de07a4d1c5ac801b9bbbcefbcdcfe072bb92285d80bf31fc1238683b0d0187 |
| Kernel git index SHA 256 | c57650f2f1d6624f282f357d87f44ba2e16759124191c7b45f83bc2166fe7fb9 |
| Bytecode cache directories under kernel source | 0 |
| Non git files and bytes in kernel workspace | 274 files and 92,907,308 bytes |
| Repository hygiene violations | 0 |

The kernel secret file is never printed, committed or exposed. Runtime dependencies stay empty. Intelligence is native and local with no third party models and no external inference.

## Bridge Isolation Invariants

The shipped bridge process imports neither torch nor transformers. Measured isolation records torch imported false, transformers imported false, version 32.1.1 and thread pins of 1 for BLAS libraries. NumPy version in the verification environment was 2.4.6.

## Promotion Gates

A candidate brain promotes only after passing every shadow gate. Sleep consolidation runs gates 1 to 7 with owner floors on each brain. Any failed gate leaves the live weights byte identical. Pre sleep backups are written before training and rollback restores either brain or both.

INT8 promotion additionally requires the relative latency bound p95 INT8 at most 1.10 times p95 FP32 in the same interleaved run, exact canonical plan agreement at or above 0.99, and fallback to FP32 on any missing file, unknown scheme, shape mismatch or source hash mismatch.

Quality floors from the final verification are Split A F1 at 1.0, Split B exact at 1.0, Split C exact at 0.88298, voice bijection at 0.98713 and zero adversarial acceptances in both the 30 row R3 set and the 227 row voice trap set.

## Release Packaging Invariants

This release repository contains source and documents only.

No weight binaries with extensions pt, pth, bin, gz, npz, onnx or wav are tracked. The 10.894 MiB INT8 weight set is an optional GitHub Release asset, not repository content.

No kernel memory data, no historical evidence archives and no wheel files are tracked. The kernel export excludes 31 files totalling 58,755,960 bytes across the brain directory, the releases directory and evidence archives. The largest excluded archive is 25,009,964 bytes, which is the only original tracked file above 10 MiB.

No nested git directories and no bytecode cache directories exist under source. Personal absolute paths were scrubbed from 26 copied text files, test fixtures keep absolute path semantics through a generic example user, and the release hygiene test in tests enforces these rules on every run.

Provenance is fixed. Kernel export comes from commit c28c238afaea3d25eb574ca557bf890cbd7fa32f with 202 shipped files. Bridge export comes from commit e19708e5b392b0dfda13511964440ad854e3d7c9 with 116 shipped files. Original workspaces remain read only inputs and are never edited by this packaging.
