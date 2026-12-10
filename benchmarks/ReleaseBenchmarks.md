# Release Benchmarks

All results below were measured serially on the development laptop for Sprint 11 at version 32.0.0 and for the Sprint 11.1 patch line ending at version 32.1.1. Suites ran strictly serially with hash seed pinned and bytecode writing disabled.

## Test Suites At Final Version

| Suite | Result | Recorded time |
| --- | --- | --- |
| Fast | 805 passed, 0 failed, 0 skipped, 26 deselected, exit 0 | 50.80 seconds pytest, 52.36 seconds wall |
| Slow | 24 passed, 0 failed, 0 skipped, 807 deselected, exit 0 | 509.97 seconds pytest, 511.59 seconds wall |
| Audio | 2 passed, 0 failed, 0 skipped, exit 0 | 17.87 seconds pytest |
| Total | 831 tests = 805 + 24 + 2, none deleted, skipped or weakened | Serial execution only |

## Cortex Quality Gates

| Gate | Requirement | Measured |
| --- | --- | --- |
| Split A paraphrase and acoustic DAG F1 | At least 0.995 | 1.0 on 305 rows |
| Split B unseen entity copy exact | At least 0.99 | 1.0 on 96 rows |
| Split C compositional depth exact | At least 0.87 | 0.88298, 83 of 94 rows, DAG F1 0.97158 |
| INT8 equals FP32 canonical plan | At least 0.99 over all rows | 1.0, 495 of 495 rows |
| OOD separation AUROC | At least 0.995 | 0.99978 |
| R3 adversarial bypasses | 0 | 0 of 30 |
| p95 INT8 versus FP32 same run | At most 1.10 times | 1.047 and 1.086 in two interleaved passes |

## Voice Quality Gates

| Gate | Requirement | Measured |
| --- | --- | --- |
| Held out place self bijection on 544 rows | At least 0.985 | 0.98713 |
| Realize through SFG plus neural fallback | At least 0.995 | 1.0, 272 of 272 voice rows |
| Adversarial accepted traps | 0 | 0 of 227 |
| p95 INT8 versus FP32 same run | At most 1.10 times | 1.008 and 1.087 in two passes |

## Memory And Resident Size

| Stage | Measured RSS |
| --- | --- |
| Shipped CLI turn line with INT8 brains at v32.0 | 86 MiB |
| CLI status at v32.1 | 68.8 MiB against a 95 MiB limit |
| Ambient tray and HUD at v32.1.1 | 81.4 MiB against a 135 MiB limit |
| Voice baseline | 29.9 MiB |
| Voice warm with synthesis and transcription models | 237.9 MiB |
| Voice warm peak after real roundtrip at v32.1 | 260.6 MiB against a 305 MiB limit |
| After voice unload | 2.4 MiB, proving the unload drop |

## Preserved Negatives

The 22.0 second fast gate wall was never reachable on this laptop. The legacy 669 test subset alone measured 32.28 seconds before Sprint 11 existed, and the final 805 test fast suite measured 50.80 seconds pytest. No test was removed or marked slow to approach the target.

Absolute INT8 p95 latency bounds sat below the memory bandwidth floor of the machine. The shipped Cortex metadata records p95 at 26.84 ms, and the decoder working set alone costs roughly 521 microseconds per decode step. The gate therefore asserts the same run relative bound of p95 INT8 at most 1.10 times p95 FP32, and the absolute bound is recorded as a negative.

Two pre existing latency micro benchmarks flaked once under full suite load at v32.1.1 and passed in isolation on untouched code paths. One slow voice sleep gate measured a 1.1048 p95 ratio against the 1.10 bound under load and passed on isolated rerun and in the final full slow suite. No gate was loosened in response to any flake.
