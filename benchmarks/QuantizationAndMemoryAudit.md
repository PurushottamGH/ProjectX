# Quantization And Memory Audit

## Scheme

Both brains use scheme w8a32_per_channel. Weights are symmetric per output channel int8. Activations stay FP32. Output scaling is per channel. No calibration data is required.

Promotion preserves the FP32 master bytes and writes the INT8 file beside them. Metadata is written once for both precisions. Fallback is real: a missing INT8 file, an unknown scheme, a shape mismatch or a source hash mismatch yields the FP32 cached path and never an exception.

## On Disk Sizes

| Artifact | FP32 bytes | INT8 bytes |
| --- | --- | --- |
| Cortex weights | 22,062,443 | 7,009,086 |
| VoiceRealizer weights | 13,596,603 | 4,413,979 |
| Combined INT8 | Not applicable | 11,423,065 bytes = 10.894 MiB |

The combined INT8 size sits under the 12.5 MiB limit from the sprint. FP32 master hashes are unchanged from v31.1. Cortex FP32 begins 4B3F90904074F081 and VoiceRealizer FP32 begins DF6471353AF7E7E4. Cortex INT8 begins 8DB84DD87897EEFF and VoiceRealizer INT8 begins 22F28785B4B83F53.

These weight files are intentionally absent from this repository. They are documented here as an optional GitHub Release asset so that clone size stays small and the repository contains source only.

## Resident Memory

| Measurement | FP32 | INT8 | Drop |
| --- | --- | --- | --- |
| Resident weight RAM | 38,480,524 bytes | 12,022,424 bytes | 25.22 MiB, above the 24 MiB requirement |
| Fresh process RSS | 69.1 MiB | 44.4 MiB | 24.7 MiB, above the 24 MiB requirement |

Live INT8 execution dequantizes one weight at a time into a single 786 KiB thread local scratch buffer and applies the scale to the small output. An earlier persistent FP32 encoder cache measured about 12.6 MiB and pushed the shipped CLI over its RSS gate, so the scratch path replaced it and the cache was removed.

## KV Cache Parity

The decoder keeps one pre scaled weight slab per model instance and a per layer key value cache per utterance. The cache is not a quality shortcut. The FP32 cached and uncached paths are asserted byte identical on all three Cortex splits and on the 544 row voice held out split. The INT8 path reuses the same shape and slab layout.

## Latency Method

Blocked measurement that runs all INT8 rows and then all FP32 rows inflates the ratio through clock drift and cache warmth. Final measurement interleaves per row, alternates which model runs first and takes the best of two passes per ratio. Repeated clean runs over 495 rows measured ratios of 1.052, 1.058 and 1.059. Phase isolation over 150 rows showed encode median rising from 5.02 ms to 6.14 ms, which is the deliberate cost of dequantizing four encoder layers per utterance instead of caching about 12 MiB of FP32 weights.
