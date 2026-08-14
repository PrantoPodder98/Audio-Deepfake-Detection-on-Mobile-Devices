"""
Convert AASIST-L to TFLite FP32 and INT8 using the canonical litert_torch/PT2E
recipe -- the SAME script logic as code/models/assist/convert_assist_to_tflite.py
(full AASIST), just pointed at AASIST-L's config and weights.

Why this exists: AASIST-L's previously-shipped INT8 file
(tflite_study/models/aasist_l_int8.tflite) came from an older, separate
toolchain (tflite_study/rebuild_int8_aiedge.py, built on the now-deprecated
ai_edge_torch API rather than litert_torch). A full op-graph audit found its
first SincConv layer was only weight-quantized (activations stayed float32
throughout that layer) -- a weaker scheme than what full AASIST, RawGAT-ST,
RawNet2, and Wav2Vec2 all got from the litert_torch/PT2E pipeline in this
session. This script rebuilds AASIST-L through that same pipeline so all five
models in the benchmark go through one consistent conversion methodology.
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

AASIST_CONFIG = ROOT / "code" / "aasist" / "config" / "AASIST-L.conf"
AASIST_MODEL_FILE = ROOT / "code" / "aasist" / "models" / "AASIST.py"
AASIST_WEIGHTS = ROOT / "code" / "aasist" / "models" / "weights" / "AASIST-L.pth"
CAL_NPY = MODELS_DIR / "calibration_data.npy"

FP32_PATH = MODELS_DIR / "aasist_l_fp32.tflite"
INT8_PATH = MODELS_DIR / "aasist_l_int8.tflite"
NB_SAMP = 64600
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
            def fwd(self, x):
                return S * torch.where(x > 0, x, A * (torch.exp(x) - 1))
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

    print("Converting AASIST-L model to TFLite FP32 and INT8 (canonical litert_torch/PT2E recipe)")
    model = build_model()
    nb = sum(p.view(-1).size()[0] for p in model.model.parameters())
    print(f"Model params: {nb}")
    sample = (torch.randn(1, NB_SAMP),)

    with torch.no_grad():
        ref = load_model()
        _, ref_logits = ref(sample[0], Freq_aug=False)
        patched_out = model(*sample)
        max_diff = (ref_logits - patched_out).abs().max().item()
        print(f"  patch sanity check: max |ref - patched| = {max_diff:.3e}")

    print("\n  [Step A] FP32 export via litert_torch ...")
    fp32_edge = litert_torch.convert(model, sample)
    fp32_edge.export(str(FP32_PATH))
    print(f"  FP32 TFLite saved: {FP32_PATH}  ({FP32_PATH.stat().st_size/1024:.1f} KB)")

    print("\n  [Step B] PT2E prepare + calibrate + convert (INT8, symmetric, per-channel, static) ...")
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
    print(f"  PyTorch AASIST-L weights : {pt_kb:.1f} KB")
    print(f"  TFLite FP32              : {fp32_kb:.1f} KB")
    print(f"  TFLite INT8              : {int8_kb:.1f} KB")
    print(f"  INT8 size reduction      : {fp32_kb / int8_kb:.2f}x")


if __name__ == "__main__":
    main()
