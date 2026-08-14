"""
Convert the RawGAT-ST (mul) PyTorch model to TFLite FP32 and INT8.

Mirrors the proven AASIST / AASIST-L recipe (code/models/assist/convert_assist_to_tflite.py):
  1. export the wrapped model
  2. prepare_pt2e() with a symmetric per-channel static quantizer
  3. run real calibration audio through the prepared model
  4. convert_pt2e() to fold in the collected quantization parameters
  5. litert_torch.convert() the already-quantized module to TFLite

RawGAT-ST shares the same export-blocking patterns as AASIST (it is AASIST's
direct predecessor / the architecture AASIST is built on top of), so the same
four patch categories are needed:
  - CONV (SincConv): assigns self.filters inside forward() -> precompute the
    (input-independent) band-pass filter bank once, forward becomes a pure
    F.conv1d with a captured constant.
  - SELU: replaced with the explicit elu-based formula.
  - nn.MaxPool2d: forced explicit stride (implicit stride=kernel_size can be
    dropped during lowering).
  - Pool.top_k_graph: uses torch.topk, which lowers to a sort op the TFLite
    converter can't translate; replaced with an iterative masked-argmax loop
    that selects the same nodes in the same (descending-score) order.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODELS_DIR = ROOT / "tflite_study" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RAWGAT_DIR = ROOT / "code" / "RawGAT-ST-antispoofing"
sys.path.insert(0, str(RAWGAT_DIR))
from model import RawGAT_ST  # noqa: E402

RAWGAT_CONFIG = RAWGAT_DIR / "model_config_RawGAT_ST.yaml"
RAWGAT_WEIGHTS = RAWGAT_DIR / "Pre_trained_models" / "RawGAT_ST_mul" / "Best_epoch.pth"
CAL_NPY = MODELS_DIR / "calibration_data.npy"  # shared across models: (N, 1, 64600) f32

FP32_PATH = MODELS_DIR / "rawgat_fp32.tflite"
INT8_PATH = MODELS_DIR / "rawgat_int8.tflite"
NB_SAMP = 64600
NUM_STATIC_CALIBRATION_SAMPLES = 20


def load_model():
    with open(RAWGAT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    model = RawGAT_ST(cfg["model"], "cpu")
    state = torch.load(RAWGAT_WEIGHTS, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


class RawGATWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x, Freq_aug=False)


def patch_sincconv(model):
    """CONV assigns self.filters inside forward(); torch.export forbids
    mutating module attributes. The filter bank only depends on fixed
    (sample_rate, kernel_size, out_channels) constants, not on x, so
    precompute it once and make forward a pure F.conv1d."""
    for mod in model.modules():
        if mod.__class__.__name__ == "CONV":
            for i in range(len(mod.mel) - 1):
                fmin, fmax = mod.mel[i], mod.mel[i + 1]
                hHigh = (2 * fmax / mod.sample_rate) * np.sinc(2 * fmax * mod.hsupp / mod.sample_rate)
                hLow = (2 * fmin / mod.sample_rate) * np.sinc(2 * fmin * mod.hsupp / mod.sample_rate)
                hideal = hHigh - hLow
                mod.band_pass[i, :] = torch.Tensor(np.hamming(mod.kernel_size)) * torch.Tensor(hideal)
            fixed_filters = mod.band_pass.clone().view(mod.out_channels, 1, mod.kernel_size)

            def fwd(self, x, mask=False, _filt=fixed_filters):
                return F.conv1d(x, _filt.to(x.device), stride=self.stride,
                                padding=self.padding, dilation=self.dilation,
                                bias=None, groups=1)
            mod.forward = fwd.__get__(mod, mod.__class__)
    return model


def patch_selu(model):
    # AASIST's torch.where-based rewrite (x>0, x, A*(exp(x)-1)) traces fine
    # here in FP32 but breaks PT2E's quantization trace: one of the two
    # branches ends up dequantized in a transposed layout ([...,32] vs
    # [32,...]), a layout-propagation issue specific to this architecture's
    # larger intermediate tensors (23x21490, vs AASIST's smaller ones).
    # F.elu is a single ATen op (no explicit multi-branch torch.where for
    # the quantizer to reason about independently) and sidesteps it.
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


def patch_pool_topk(model):
    """Pool.top_k_graph uses torch.topk (sort op, unsupported by the TFLite
    lowering). Replace with an iterative masked-argmax loop that selects the
    same indices in the same descending-score order."""
    for mod in model.modules():
        if mod.__class__.__name__ == "Pool":
            def top_k_graph(self, scores, h, k):
                # Original: idx = topk(scores, kk, dim=1).indices has shape
                # (bs, kk, 1) (scores' trailing singleton dim survives the
                # topk over dim=1); H[i, idx[i], :] then fancy-indexes to
                # (kk, 1, dim), stacked to (bs, kk, 1, dim). Downstream layers
                # (proj1/proj2 transpose(1,3)) expect exactly that 4D shape,
                # so the argmax replacement below must reproduce it.
                num_nodes = h.shape[1]
                H = h * scores
                kk = max(2, int(k * num_nodes))
                s = scores.squeeze(-1)
                cols = []
                for _ in range(kk):
                    a = torch.argmax(s, dim=-1)
                    cols.append(a.unsqueeze(1))
                    s = s.scatter(1, a.unsqueeze(1), float("-inf"))
                idx = torch.cat(cols, dim=1)  # (bs, kk), descending-score order
                idx_exp = idx.unsqueeze(-1).expand(-1, -1, H.shape[-1])
                gathered = torch.gather(H, 1, idx_exp)  # (bs, kk, dim)
                return gathered.unsqueeze(2)  # (bs, kk, 1, dim)
            mod.top_k_graph = top_k_graph.__get__(mod, mod.__class__)
    return model


def build_model():
    model = RawGATWrapper(load_model()).eval()
    patch_sincconv(model)
    patch_maxpool(model)
    patch_selu(model)
    patch_pool_topk(model)
    return model


def main():
    import litert_torch
    from litert_torch.quantize.quant_config import QuantConfig
    from litert_torch.quantize.pt2e_quantizer import PT2EQuantizer, get_symmetric_quantization_config
    from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
    import warnings
    warnings.filterwarnings("ignore")

    print("Converting RawGAT-ST (mul) model to TFLite FP32 and INT8")
    model = build_model()
    nb = sum(p.view(-1).size()[0] for p in model.model.parameters())
    print(f"Model params: {nb}")
    sample = (torch.randn(1, NB_SAMP),)

    # sanity check patched model still matches original numerically
    with torch.no_grad():
        ref = load_model()
        ref_out = ref(sample[0], Freq_aug=False)
        patched_out = model(*sample)
        max_diff = (ref_out - patched_out).abs().max().item()
        print(f"  patch sanity check: max |ref - patched| = {max_diff:.3e}")

    print("\n  [Step A] FP32 export via litert_torch ...")
    fp32_edge = litert_torch.convert(model, sample)
    fp32_edge.export(str(FP32_PATH))
    print(f"  FP32 TFLite saved: {FP32_PATH}  ({FP32_PATH.stat().st_size/1024:.1f} KB)")

    print("\n  [Step B] PT2E prepare + calibrate + convert (INT8, symmetric, per-tensor, static) ...")
    # Per-channel (the AASIST recipe's default) fails during prepare_pt2e's
    # trace here: the fake-quant observer inserted around the patched SELU's
    # torch.where broadcasts against a transposed shape ([1,24,21490,32] vs
    # [1,32,24,21490]), a PT2E/SELU-patch interaction specific to this
    # architecture's Residual_block layout. Per-tensor quantization avoids
    # the per-axis broadcast entirely; the tradeoff is slightly coarser INT8
    # weight quantization than AASIST/AASIST-L got with per-channel.
    quantizer = PT2EQuantizer().set_global(
        get_symmetric_quantization_config(is_per_channel=False, is_dynamic=False)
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

    pt_kb = RAWGAT_WEIGHTS.stat().st_size / 1024
    fp32_kb = FP32_PATH.stat().st_size / 1024
    int8_kb = INT8_PATH.stat().st_size / 1024
    print("\nModel size summary:")
    print(f"  PyTorch RawGAT-ST weights : {pt_kb:.1f} KB")
    print(f"  TFLite FP32               : {fp32_kb:.1f} KB")
    print(f"  TFLite INT8               : {int8_kb:.1f} KB")
    print(f"  INT8 size reduction       : {fp32_kb / int8_kb:.2f}x")


if __name__ == "__main__":
    main()
