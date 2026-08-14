"""
Convert the AASIST (full, non-L) PyTorch model to TFLite FP32 and INT8.

Mirrors the proven AASIST-L recipe (tflite_study/rebuild_int8_aiedge.py),
ported from the ai_edge_torch API to the current litert_torch / torchao
stack:
  1. export the wrapped model
  2. prepare_pt2e() with a symmetric per-channel dynamic quantizer
  3. run real calibration audio through the prepared model (this step is
     required -- passing quant_config straight to litert_torch.convert()
     does NOT run a real calibrate/convert cycle in this package version
     and silently produces an unquantized (FP32-sized) "INT8" file)
  4. convert_pt2e() to fold in the collected quantization parameters
  5. litert_torch.convert() the already-quantized module to TFLite

A few architecture-level patches (SincConv, MaxPool2d, SELU, GraphPool
top-k) work around torch.export/TFLite-lowering gaps in code/aasist's
model.py. They are config-independent, so the same patches used for
AASIST-L apply unchanged to full AASIST.
"""
import json
import os
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODELS_DIR = ROOT / "tflite_study" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

AASIST_CONFIG = ROOT / "code" / "aasist" / "config" / "AASIST.conf"
AASIST_MODEL_FILE = ROOT / "code" / "aasist" / "models" / "AASIST.py"
AASIST_WEIGHTS = ROOT / "code" / "aasist" / "models" / "weights" / "AASIST.pth"
CAL_NPY = MODELS_DIR / "calibration_data.npy"

FP32_PATH = MODELS_DIR / "assist_fp32.tflite"
INT8_PATH = MODELS_DIR / "assist_int8.tflite"
NB_SAMP = 64600
# Static PT2E calibration observes every activation, not just weights, so each
# calibration sample is much more expensive than under dynamic-range quantization.
# 100 samples did not finish in 2 minutes on AASIST-L (85K params); this model has
# ~3.5x more parameters, so use a smaller calibration set to keep runtime practical.
NUM_STATIC_CALIBRATION_SAMPLES = 20


def load_model():
    with open(AASIST_CONFIG, "r") as f:
        config = json.load(f)
    spec = importlib.util.spec_from_file_location("AASIST", str(AASIST_MODEL_FILE))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model(config["model_config"])
    state = torch.load(AASIST_WEIGHTS, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


class AASISTWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        _, logits = self.model(x, Freq_aug=False)
        return logits


def patch_sincconv(model):
    """SincConv assigns self.filters inside forward(); torch.export forbids
    mutating module attributes. Replace forward to use a pure local variable."""
    for mod in model.modules():
        if mod.__class__.__name__ == "CONV":
            def fwd(self, x, mask=False, _bp=mod.band_pass):
                filt = _bp.clone().to(x.device).view(self.out_channels, 1, self.kernel_size)
                return F.conv1d(x, filt, stride=self.stride, padding=self.padding,
                                dilation=self.dilation, bias=None, groups=1)
            mod.forward = fwd.__get__(mod, mod.__class__)
    return model


def patch_selu(model):
    """Some export/lowering backends lack a direct SELU lowering; replace
    with explicit ops."""
    A, S = 1.6732632423543772, 1.0507009873554805
    for mod in model.modules():
        if isinstance(mod, torch.nn.SELU):
            def fwd(self, x):
                return S * torch.where(x > 0, x, A * (torch.exp(x) - 1))
            mod.forward = fwd.__get__(mod, mod.__class__)
    return model


def patch_maxpool(model):
    """Force explicit stride on MaxPool2d (implicit stride=kernel_size can
    get dropped during lowering)."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.MaxPool2d):
            ks = mod.kernel_size
            st = mod.stride if mod.stride is not None else ks
            def fwd(self, x, _ks=ks, _st=st):
                return F.max_pool2d(x, kernel_size=_ks, stride=_st)
            mod.forward = fwd.__get__(mod, mod.__class__)
    return model


def patch_topk(model):
    """GraphPool.top_k_graph uses torch.topk, which lowers to a sort op the
    TFLite converter can't translate. Replace with iterative masked argmax
    selecting the same nodes without a sort."""
    for mod in model.modules():
        if mod.__class__.__name__ == "GraphPool":
            def top_k_graph(self, scores, h, k):
                _, n_nodes, n_feat = h.size()
                kk = max(int(n_nodes * k), 1)
                s = scores.squeeze(-1)
                cols = []
                for _ in range(kk):
                    a = torch.argmax(s, dim=-1)
                    cols.append(a.unsqueeze(1))
                    s = s.scatter(1, a.unsqueeze(1), float("-inf"))
                idx = torch.cat(cols, dim=1)
                idx = idx.unsqueeze(-1).expand(-1, -1, n_feat)
                h = h * scores
                h = torch.gather(h, 1, idx)
                return h
            mod.top_k_graph = top_k_graph.__get__(mod, mod.__class__)
    return model


def build_model():
    model = AASISTWrapper(load_model()).eval()
    patch_sincconv(model)
    patch_maxpool(model)
    patch_selu(model)
    patch_topk(model)
    return model


def main():
    import litert_torch
    from litert_torch.quantize.quant_config import QuantConfig
    from litert_torch.quantize.pt2e_quantizer import PT2EQuantizer, get_symmetric_quantization_config
    from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
    import warnings
    warnings.filterwarnings("ignore")

    print("Converting AASIST (full) model to TFLite FP32 and INT8")
    model = build_model()
    nb = sum(p.view(-1).size()[0] for p in model.model.parameters())
    print(f"Model params: {nb}")
    sample = (torch.randn(1, NB_SAMP),)

    print("\n  [Step A] FP32 export via litert_torch ...")
    fp32_edge = litert_torch.convert(model, sample)
    fp32_edge.export(str(FP32_PATH))
    print(f"  FP32 TFLite saved: {FP32_PATH}  ({FP32_PATH.stat().st_size/1024:.1f} KB)")

    print("\n  [Step B] PT2E prepare + calibrate + convert (INT8, symmetric, per-channel, static) ...")
    # Static (weight + activation) quantization, unlike dynamic-range, produces a
    # TFLite graph that ai_edge_litert's interpreter can actually load: dynamic-range
    # quantization was tried first and passed conversion, but crashed at
    # allocate_tensors() with "output->type == kTfLiteUInt8 || kTfLiteInt8 ||
    # kTfLiteInt16 was not true" on a FULLY_CONNECTED node -- a mixed-precision graph
    # this interpreter build rejects. Static calibration is far slower per sample
    # (every activation gets observed, not just weights), hence the small sample count.
    quantizer = PT2EQuantizer().set_global(
        get_symmetric_quantization_config(is_per_channel=True, is_dynamic=False)
    )
    exported = torch.export.export(model, sample).module()
    prepared = prepare_pt2e(exported, quantizer)

    cal = np.load(CAL_NPY).reshape(-1, 1, NB_SAMP).astype(np.float32)
    n_cal = min(NUM_STATIC_CALIBRATION_SAMPLES, cal.shape[0])
    print(f"  Running {n_cal} calibration samples through the prepared model ...")
    for i in range(n_cal):
        prepared(torch.from_numpy(cal[i]))

    converted = convert_pt2e(prepared, fold_quantize=False)
    int8_edge = litert_torch.convert(converted, sample, quant_config=QuantConfig(pt2e_quantizer=quantizer))
    int8_edge.export(str(INT8_PATH))
    print(f"  INT8 TFLite saved: {INT8_PATH}  ({INT8_PATH.stat().st_size/1024:.1f} KB)")

    pt_kb = AASIST_WEIGHTS.stat().st_size / 1024
    fp32_kb = FP32_PATH.stat().st_size / 1024
    int8_kb = INT8_PATH.stat().st_size / 1024
    print("\nModel size summary:")
    print(f"  PyTorch AASIST weights : {pt_kb:.1f} KB")
    print(f"  TFLite FP32            : {fp32_kb:.1f} KB")
    print(f"  TFLite INT8            : {int8_kb:.1f} KB")
    print(f"  INT8 size reduction    : {fp32_kb / int8_kb:.2f}x")


if __name__ == "__main__":
    main()
