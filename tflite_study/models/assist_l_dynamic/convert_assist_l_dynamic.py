"""
Experiment: convert AASIST (full, non-L) to TFLite INT8 using DYNAMIC-RANGE
quantization (is_dynamic=True) instead of the STATIC quantization
(is_dynamic=False) used for the main assist_int8.tflite.

Why: AASIST-L's old (pre-restore) INT8 file was built with is_dynamic=True
(tflite_study/rebuild_int8_aiedge.py) and scored 7.6% EER -- far better than
full AASIST's static-quantized INT8 (28.4% EER). This script tests whether
that gap is caused by the quantization mode itself (dynamic vs static) or
by something specific to AASIST-L (e.g. its smaller size): same AASIST
architecture and weights as assist_int8.tflite, only is_dynamic flips to
True. Output goes to this dedicated folder, NOT tflite_study/models/, so the
existing assist_fp32.tflite / assist_int8.tflite are untouched.

Otherwise identical recipe/patches to code/models/assist/convert_assist_to_tflite.py.
"""
import json
import os
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent  # tflite_study/models/assist_l_dynamic/
ROOT = HERE.parents[2]  # repo root
CAL_NPY = ROOT / "tflite_study" / "models" / "calibration_data.npy"

AASIST_CONFIG = ROOT / "code" / "aasist" / "config" / "AASIST-L.conf"
AASIST_MODEL_FILE = ROOT / "code" / "aasist" / "models" / "AASIST.py"
AASIST_WEIGHTS = ROOT / "code" / "aasist" / "models" / "weights" / "AASIST-L.pth"

FP32_PATH = HERE / "assist_l_dynamic_fp32.tflite"
INT8_PATH = HERE / "assist_l_dynamic_int8.tflite"
NB_SAMP = 64600
NUM_CALIBRATION_SAMPLES = 20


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
    for mod in model.modules():
        if mod.__class__.__name__ == "CONV":
            def fwd(self, x, mask=False, _bp=mod.band_pass):
                filt = _bp.clone().to(x.device).view(self.out_channels, 1, self.kernel_size)
                return F.conv1d(x, filt, stride=self.stride, padding=self.padding,
                                dilation=self.dilation, bias=None, groups=1)
            mod.forward = fwd.__get__(mod, mod.__class__)
    return model


def patch_selu(model):
    A, S = 1.6732632423543772, 1.0507009873554805
    for mod in model.modules():
        if isinstance(mod, torch.nn.SELU):
            def fwd(self, x, _A=A, _S=S):
                return _S * F.elu(x, alpha=_A)
            mod.forward = fwd.__get__(mod, mod.__class__)
    return model


def patch_maxpool(model):
    for mod in model.modules():
        if isinstance(mod, torch.nn.MaxPool2d):
            ks = mod.kernel_size
            st = mod.stride if mod.stride is not None else ks
            def fwd(self, x, _ks=ks, _st=st):
                return F.max_pool2d(x, kernel_size=_ks, stride=_st)
            mod.forward = fwd.__get__(mod, mod.__class__)
    return model


def patch_topk(model):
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

    print("Converting AASIST-L to TFLite INT8, per-tensor static config (experiment)")
    model = build_model()
    nb = sum(p.view(-1).size()[0] for p in model.model.parameters())
    print(f"Model params: {nb}")
    sample = (torch.randn(1, NB_SAMP),)

    print("\n  [Step A] FP32 export via litert_torch (for reference/comparison) ...")
    fp32_edge = litert_torch.convert(model, sample)
    fp32_edge.export(str(FP32_PATH))
    print(f"  FP32 TFLite saved: {FP32_PATH}  ({FP32_PATH.stat().st_size/1024:.1f} KB)")

    print("\n  [Step B] PT2E prepare + calibrate + convert (INT8, symmetric, default config) ...")
    quantizer = PT2EQuantizer().set_global(
        get_symmetric_quantization_config()
    )
    exported = torch.export.export(model, sample).module()
    prepared = prepare_pt2e(exported, quantizer)

    cal = np.load(CAL_NPY).reshape(-1, 1, NB_SAMP).astype(np.float32)
    n_cal = min(NUM_CALIBRATION_SAMPLES, cal.shape[0])
    print(f"  Running {n_cal} calibration samples through the prepared model ...")
    for i in range(n_cal):
        prepared(torch.from_numpy(cal[i]))

    converted = convert_pt2e(prepared, fold_quantize=False)
    int8_edge = litert_torch.convert(converted, sample, quant_config=QuantConfig(pt2e_quantizer=quantizer))
    int8_edge.export(str(INT8_PATH))
    print(f"  INT8 (dynamic) TFLite saved: {INT8_PATH}  ({INT8_PATH.stat().st_size/1024:.1f} KB)")

    pt_kb = AASIST_WEIGHTS.stat().st_size / 1024
    fp32_kb = FP32_PATH.stat().st_size / 1024
    int8_kb = INT8_PATH.stat().st_size / 1024
    print("\nModel size summary:")
    print(f"  PyTorch AASIST weights      : {pt_kb:.1f} KB")
    print(f"  TFLite FP32                 : {fp32_kb:.1f} KB")
    print(f"  TFLite INT8 (dynamic)       : {int8_kb:.1f} KB")
    print(f"  INT8 size reduction         : {fp32_kb / int8_kb:.2f}x")


if __name__ == "__main__":
    main()
