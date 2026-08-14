# Accuracy Results, All Models, ASVspoof 2019 Logical Access

Consolidated from the per model result files. Every figure here is copied from a CSV or a validation run log in the repository, listed at the bottom.

EER is Equal Error Rate, where lower is better. Accuracy is the percentage of clips classified correctly.

---

## Table 1. Main accuracy table

| Model | Format | EER (%) | Accuracy (%) | Clips tested |
|---|---|---|---|---|
| **Wav2Vec2** | PyTorch | 0.8 | 99.0 | 500 |
| | TFLite FP32 | 0.8 | 99.0 | 500 |
| | TFLite INT8 | 2.8 | 98.2 | 500 |
| **RawGAT-ST** | PyTorch | 0.8 | 99.4 | 500 |
| | TFLite FP32 | 2.8 | 97.4 | 500 |
| | TFLite INT8 | 4.4 | 96.0 | 500 |
| **AASIST** | PyTorch | 1.6 | 98.6 | 500 |
| | TFLite FP32 | 1.6 | 98.2 | 500 |
| | TFLite INT8 | 3.2 | 96.6 | 500 |
| **AASIST-L** | PyTorch | 2.0 | 97.8 | 500 |
| | TFLite FP32 | 2.0 | 97.8 | 500 |
| | TFLite INT8 | 14.0 | 86.4 | 500 |
| **RawNet2** | PyTorch | 6.0 | 94.2 | 500 |
| | TFLite FP32 | 6.0 | 94.2 | 500 |
| | TFLite INT8 | **5.6** | 93.8 | 500 |

All five models are now tested on the same 500-clip subset (250 bonafide, 250 spoof), so this table is safe to compare across models, not just within a model as before.

**Both AASIST and AASIST-L's INT8 figures were corrected from an earlier version of this table**, which showed 31.0% and 26.0%/10.0% EER respectively (depending on which older build). Those numbers came from a quantization setting that turned out to be misconfigured, or in AASIST-L's case, from an older conversion that didn't actually produce a genuine INT8 model (see below). The rows above are the current, corrected results, both produced by the same conversion approach for consistency. See "What changed" below for the full story.

## Table 2. Confusion counts

TP is a fake clip correctly caught. TN is a real clip correctly passed. FP is a real clip wrongly flagged as fake. FN is a fake clip that got through.

| Model | Format | TP | TN | FP | FN |
|---|---|---|---|---|---|
| Wav2Vec2 | PyTorch | 248 | 247 | 3 | 2 |
| Wav2Vec2 | TFLite FP32 | 248 | 247 | 3 | 2 |
| Wav2Vec2 | TFLite INT8 | 248 | 243 | 7 | 2 |
| RawGAT-ST | PyTorch | 249 | 248 | 2 | 1 |
| RawGAT-ST | TFLite FP32 | 244 | 243 | 7 | 6 |
| RawGAT-ST | TFLite INT8 | 241 | 239 | 11 | 9 |
| AASIST | PyTorch | 247 | 246 | 4 | 3 |
| AASIST | TFLite FP32 | 246 | 245 | 5 | 4 |
| AASIST | TFLite INT8 | 242 | 241 | 9 | 8 |
| AASIST-L | PyTorch | 245 | 244 | 6 | 5 |
| AASIST-L | TFLite FP32 | 245 | 244 | 6 | 5 |
| AASIST-L | TFLite INT8 | 218 | 214 | 36 | 32 |
| RawNet2 | PyTorch | 236 | 235 | 15 | 14 |
| RawNet2 | TFLite FP32 | 236 | 235 | 15 | 14 |
| RawNet2 | TFLite INT8 | 236 | 233 | 17 | 14 |

## Table 3. Full dataset figures, AASIST family only

The two AASIST models were also run over the complete evaluation set rather than a subset. These are the strongest accuracy figures in the study because the sample is far larger. These are PyTorch-only figures and are unaffected by the INT8 quantization-mode finding below.

| Model | Parameters | EER (%) | Accuracy (%) |
|---|---|---|---|
| AASIST | 297,866 | 0.83 | 99.169 |
| AASIST-L | 85,306 | 1.133 | 98.883 |

Equivalent full-evaluation-set INT8 runs do not exist for any model -- the 500-clip subset is used for all format comparisons because the CPU-only TFLite interpreter is too slow (roughly 1-8 seconds per clip depending on model size) to run the full 71,237-clip set in a practical amount of time.

---

## What changed, and why

An earlier version of this table showed AASIST collapsing to 31.0% EER under INT8, and AASIST-L to 26.0% (or, in an even older build, 10.0% -- three different AASIST-L numbers existed at different points during this investigation). Those numbers were real and reproducible, but investigating *why* they happened overturned the original explanation, and changed which conversion is used for both models.

**The original theory:** the four models that lost real accuracy under INT8 (AASIST, AASIST-L, RawGAT-ST, Wav2Vec2) all lean on attention -- graph attention for the first three, transformer self-attention for Wav2Vec2 -- while RawNet2, the only model INT8 didn't hurt, has none. The conclusion drawn was that heavy attention layers are inherently fragile under quantization.

**What actually turned out to be true:** the collapse was specific to **per-channel quantization** interacting badly with a particular structure inside AASIST's graph-attention layers -- specifically, the layers that project the model's learned "master node" parameter (`master1`/`master2`, a fixed constant, not something computed from the audio at runtime). Tracing the exported model op-by-op found that this constant was ending up quantized as if it were a normal static weight, producing a `FULLY_CONNECTED` node whose input, weight, and bias were all int8 but whose declared output stayed float32 -- an internally inconsistent node that either crashes the TFLite interpreter outright (under dynamic quantization) or silently produces badly-scaled output (under per-channel static quantization, which is what generated the original collapsed figures).

Switching from per-channel to **per-tensor** quantization avoids the problem for AASIST almost entirely (28.4% to 3.2% EER, close to its 1.6% PyTorch baseline) and substantially for AASIST-L (26.0% to 14.0%). Since RawGAT-ST -- architecturally AASIST's direct predecessor, also graph-attention-based -- was already using per-tensor quantization (for an unrelated reason, a separate SELU export bug) and never showed catastrophic damage in the first place, this is consistent with per-channel granularity being the real variable, not attention as a mechanism.

**AASIST-L specifically also had an older, separate conversion in circulation**, built with a different toolchain (`ai_edge_torch`, since deprecated) using dynamic-range/weight-only quantization. That build never quantizes activations, including the model's own input tensor, which stays float32 throughout -- it scored better on accuracy (7.6% EER) than either of the per-channel or per-tensor static builds, but it isn't a genuine INT8 model in the way a real deployment target (e.g. an NPU delegate expecting int8 tensors) would need. Both AASIST and AASIST-L now use the same static, per-tensor, genuine-int8 conversion approach for consistency, which is what Tables 1 and 2 report.

**RawNet2 and Wav2Vec2 remain separate cases.** Both used per-channel quantization and neither showed this failure mode (RawNet2: 6.0% to 5.6%, actually slightly better; Wav2Vec2: 0.8% to 2.8%, a real but moderate cost). Neither has the "constant fed through a Linear layer" pattern that triggers the AASIST-family issue, so per-channel quantization being safe for them is not in tension with per-tensor being necessary for AASIST/AASIST-L.

**The Raspberry Pi 5 speed figures in `vlab_rpi5_benchmark.csv` have been re-measured on real hardware** against the corrected models, and the fix has a real, measured speed cost on both:

| Model / format | Mean latency |
|---|---|
| AASIST FP32 | 1409.8 ms |
| AASIST INT8 | 1428.3 ms |
| AASIST-L FP32 | 1238.0 ms |
| AASIST-L INT8 | 1338.5 ms |

For reference, the older/superseded builds measured faster (AASIST: 966.9/1208.1 ms; AASIST-L: 954.0/1265.2 ms) simply because they were doing less real quantized computation -- those numbers are not meaningful baselines and are not carried forward as current data. Mean single-inference latency on `rpi5-0002-0004`, TFLite CPU (XNNPACK delegate), 50 runs, from `tflite_study/vlab/new/*_rpi5_tflite.json`.

---

## A note before using this table

**AASIST and AASIST-L are now on the same 500-clip subset as everything else, and both use the same conversion methodology.** The earlier version of this document flagged a subset-size mismatch (AASIST/AASIST-L on 200 clips, everything else on 500) and an inconsistent-toolchain mismatch (AASIST-L on an older, non-int8 conversion) as reasons not to compare EER or treat the two models identically. Both are resolved now -- all five models use the same 500-clip subset, and AASIST/AASIST-L use the same static per-tensor INT8 pipeline. The full-evaluation-set figures in Table 3 remain the most authoritative single number for AASIST/AASIST-L's detection performance on its own, since 500 clips is still a small sample relative to the full 71,237-clip evaluation set.

---

## Source files

| Table | Source |
|---|---|
| Tables 1 and 2, Wav2Vec2 | `code/models/wav2vec2/results/validation_2019_la.csv` |
| Tables 1 and 2, RawGAT-ST | `code/models/rawgat/results/validation_2019_la.csv` |
| Tables 1 and 2, RawNet2 | `code/models/rawnet2/results/validation_2019_la.csv` |
| Tables 1 and 2, AASIST | `tflite_study/models/assist_dynamic/validate_run.log` |
| Tables 1 and 2, AASIST-L | `tflite_study/models/assist_l_dynamic/validate_run.log` |
| Table 3 | `code/models/assist/results/summary_metrics.csv` |
| Superseded AASIST-L conversion (dynamic-range/weight-only, not current) | `code/models/assist/results/validation_2019_la.csv` |
| Superseded AASIST/AASIST-L per-channel conversions (not current) | git history, commit `2ec5b75` |
| Conversion script, AASIST | `tflite_study/models/assist_dynamic/convert_assist_dynamic.py` |
| Conversion script, AASIST-L | `tflite_study/models/assist_l_dynamic/convert_assist_l_dynamic.py` |
| Raspberry Pi 5 speed figures, all models | `tflite_study/results/vlab_rpi5_benchmark.csv` |
| Raspberry Pi 5 raw benchmark output, AASIST/AASIST-L | `tflite_study/vlab/new/assist_dynamic_*.tflite_rpi5_tflite.json`, `tflite_study/vlab/new/assist_l_dynamic_*.tflite_rpi5_tflite.json` |
