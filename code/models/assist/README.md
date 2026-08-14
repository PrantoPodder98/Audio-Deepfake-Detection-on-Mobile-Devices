## AASIST (full) — benchmark, conversion, and validation

Model-specific artifacts for the full AASIST model (297,866 params). Shares
the training/eval engine and model architecture (`code/aasist/main.py`,
`data_utils.py`, `evaluation.py`, `models/AASIST.py`) and the pre-trained
weights (`code/aasist/models/weights/AASIST.pth`) with AASIST-L — only the
hidden-dim config differs (`code/aasist/config/AASIST.conf` vs
`AASIST-L.conf`). The AASIST-L counterpart to this folder is
`code/models/assist-l/`.

Run everything from the repository root, with `PYTHONPATH=code/aasist` set
(needed so `models.AASIST` and `evaluation` import correctly) and the
project `venv` active:

```bash
export PYTHONPATH=code/aasist
```

### 1. Benchmark the pre-trained PyTorch weights on ASVspoof2019 LA eval

```bash
./venv/bin/python code/models/assist/benchmark_assist.py \
  --dataset 2019 --out-dir code/models/assist/benchmark_results
```

Full 71,237-utterance eval set, CPU-only, ~3.5 utt/s (~5.5h for the full
set). Writes `scores_2019.txt`. `benchmark_report.txt` (EER/accuracy/
confusion) is currently hand-generated from the scores file rather than
by this script — see the report already committed in
`benchmark_results/` for the format to follow if you regenerate it.

### 2. Convert to TFLite FP32 + INT8

```bash
./venv/bin/python code/models/assist/convert_assist_to_tflite.py
```

Uses `litert_torch` directly (PyTorch -> TFLite, no ONNX/TF intermediate).
**Important:** `litert_torch.convert(model, sample, quant_config=...)`
does NOT run a real calibration pass in the currently pinned package
versions (`litert-torch==0.9.2`, `ai-edge-litert==2.1.6`,
`ai-edge-quantizer==0.8.0`) — it silently produces an INT8 file that's the
same size as FP32. This script works around that by manually running
`prepare_pt2e()` -> real calibration audio through the prepared model ->
`convert_pt2e()`, then handing the already-quantized module to
`litert_torch.convert()`. It reuses `tflite_study/models/calibration_data.npy`
for calibration. Output: `tflite_study/models/assist_fp32.tflite` and
`assist_int8.tflite`.

If you ever see an `INT8 size reduction: 1.00x` line again, the
calibration loop isn't actually running — check that first, don't assume
INT8 "worked" just because the script exited without error.

### 3. Validate PyTorch vs TFLite FP32 vs TFLite INT8 (both models)

```bash
./venv/bin/python code/models/assist/validate_2019_tflite.py \
  --max-per-class 100
```

Runs AASIST PyTorch, AASIST-L PyTorch, and all four TFLite variants
(AASIST/AASIST-L x FP32/INT8) on the *same* balanced subset of the 2019 LA
eval set, so EER/accuracy/latency are directly comparable across formats.
Writes `results/validation_2019_la.csv`.

### 4. Comparison chart (params, size, EER across formats)

```bash
./venv/bin/python code/models/assist/collect_metrics.py
```

Combines the full-set benchmark reports (`benchmark_results/`) with the
matched-subset validation CSV to write `results/summary_metrics.csv` and
`results/comparison.png` (parameter count, size by format, EER by format).

### Adding another model later

Follow the same per-model-folder pattern: `code/models/<name>/` for that
model's benchmark/convert/validate scripts and results, reusing
`code/aasist/`'s shared training/eval engine where the architecture is
compatible, or adding a new architecture file under `code/aasist/models/`
if not.
