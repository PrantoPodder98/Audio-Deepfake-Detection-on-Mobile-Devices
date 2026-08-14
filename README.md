<<<<<<< HEAD
# Audio-Deepfake-Detection-on-Mobile-Devices
=======
# Audio Deepfake Detection on Mobile Devices

Code for an MSc project that takes five published audio deepfake detectors, converts
them to TensorFlow Lite, and measures what that conversion costs in accuracy, speed
and energy on ARM hardware.

No model is trained here. Every detector is used exactly as its authors released it.
The work is measurement, not model design.

## What the code does

1. Loads five published PyTorch detectors and scores them on ASVspoof 2019 Logical Access
2. Converts each one to TensorFlow Lite, in 32-bit float (FP32) and 8-bit integer (INT8)
3. Scores the converted files on the same clips, so the cost of each step can be separated
4. Benchmarks every file on two ARM boards for latency, memory, processor load and energy

## Models

| Model | Parameters | Source |
|---|---|---|
| AASIST-L | 85 K | Jung et al. 2022 |
| AASIST | 298 K | Jung et al. 2022 |
| RawGAT-ST | 0.44 M | Tak et al. 2021 |
| RawNet2 | 25 M | Tak et al. 2021 |
| Wav2Vec2 | 318 M | Tak et al. 2022, XLS-R-300M front end with an AASIST back end |

## Layout

```
code/
  aasist/                  AASIST source repository (model definitions)
  models/
    assist/                convert, validate and benchmark scripts for AASIST
    assist-l/              same for AASIST-L
    rawgat/                same for RawGAT-ST
    rawnet2/               same for RawNet2
    wav2vec2/              same for Wav2Vec2, plus model_hf.py

tflite_study/
  config.py                shared paths and settings
  prepare_sample_list.py   draws the fixed calibration and validation lists
  calibration_files.txt    100 clips used to calibrate quantisation
  validation_files.txt     clips used for accuracy
  generate_vlab_benchmark.py   builds the Raspberry Pi 5 results table from raw JSON
  make_figures.py          builds every results figure from the CSV files
  models/                  converted .tflite files and calibration data
    assist_dynamic/        current AASIST conversion, with its own scripts and logs
    assist_l_dynamic/      current AASIST-L conversion
  results/                 accuracy and hardware results
  vlab/                    raw Raspberry Pi 5 benchmark output
  Arm Cortex A53/          raw Cortex-A53 benchmark output

android/VoiceGuard/        Android app that runs AASIST-L INT8 on device
```

## Conversion pipeline

Each model is exported in one step, with no intermediate format:

```
PyTorch  ->  torch.export.export  ->  litert_torch.convert  ->  .tflite
```

The input shape is fixed at conversion time: 64,600 samples (4.0375 s at 16 kHz) for
four models, 64,000 samples (4.0 s) for RawNet2.

INT8 uses post-training static quantisation through the PT2E path, calibrated on real
audio drawn from `calibration_files.txt`.

## Changes needed before the models would export

None of the five exported unmodified. Four kinds of change were required, and all of
them change how an operation is written rather than what it computes:

| Change | Reason |
|---|---|
| Precompute the sinc filter bank | The layer builds its filters inside `forward()` and assigns them to itself, which the exporter cannot trace |
| Rewrite the SELU activation | The converter has no direct lowering for SELU, so it is written out as its defining formula |
| State the pooling stride explicitly | The default stride can be lost during lowering, which changes the output size |
| Replace the top-k node selection | `torch.topk` lowers to a sorting operation the converter cannot translate, so it is replaced by a masked argmax loop that picks the same nodes in the same order |

## Quantisation granularity

This setting is not the same for every model, and the difference matters:

| Model | Granularity |
|---|---|
| AASIST, AASIST-L, RawGAT-ST | per-tensor |
| RawNet2, Wav2Vec2 | per-channel |

Per-channel quantisation corrupts the AASIST family. AASIST carries a learned constant
inside its graph attention layers, the master node, which the quantiser treats as an
ordinary weight. That produces a node whose inputs are integer but whose declared output
is still floating point, and the model either crashes the interpreter or returns badly
scaled scores. Per-tensor quantisation avoids it.

## Running it

```bash
# 1. draw the fixed sample lists (run once)
python tflite_study/prepare_sample_list.py

# 2. convert a model to FP32 and INT8
python code/models/rawnet2/convert_rawnet2_to_tflite.py

# 3. score the converted files
python code/models/rawnet2/validate_2019_tflite.py

# 4. rebuild the results table from the raw benchmark output
python tflite_study/generate_vlab_benchmark.py

# 5. rebuild every figure from the result CSVs
python tflite_study/make_figures.py
```

AASIST and AASIST-L are converted from their own directories, because they need the
per-tensor setting:

```bash
python tflite_study/models/assist_dynamic/convert_assist_dynamic.py
python tflite_study/models/assist_l_dynamic/convert_assist_l_dynamic.py
```

## Results files

| File | Holds |
|---|---|
| `tflite_study/results/results_accuracy_table.md` | Accuracy for every model in all three formats |
| `tflite_study/results/vlab_rpi5_benchmark.csv` | Raspberry Pi 5, Cortex-A76, latency, RTF, memory, size |
| `tflite_study/results/a53_kria_benchmark.csv` | Xilinx Kria, Cortex-A53, latency, RTF, power, energy |

## Requirements

Python 3.12, PyTorch, `litert_torch` (formerly `ai-edge-torch`), `torchao` for the PT2E
quantisation path, NumPy, pandas and matplotlib.

## Notes

Accuracy was measured on a workstation and speed on the ARM boards. Accuracy does not
depend on the processor, so the same file and the same clips give the same result
anywhere. Speed does, which is why no timing in this repository comes from a desktop.

Wav2Vec2 in FP32 is about 1.2 GB and cannot be loaded on either board, so it has
hardware figures in INT8 only.
>>>>>>> 976c79a8ebd761faf338bcf729818b0886278670
