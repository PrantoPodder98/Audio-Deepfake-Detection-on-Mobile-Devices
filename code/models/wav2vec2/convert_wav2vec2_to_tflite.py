"""
Convert the fine-tuned Wav2Vec2/XLS-R (HF front-end) PyTorch model to TFLite
FP32 and INT8. Mirrors the AASIST/RawGAT-ST/RawNet2 recipe.

This is a different architecture family from the other four models: a
transformer (HF `Wav2Vec2Model`, 24 self-attention layers + conv feature
extractor) instead of a CNN or GRU. The AASIST-style graph-attention back-end
(GraphAttentionLayer / HtrgGraphAttentionLayer / GraphPool) is shared with
RawGAT-ST's lineage and needs the same two patch categories already proven
there:
  - SELU -> F.elu rewrite (avoids the PT2E/layout bug found in RawGAT-ST)
  - GraphPool.top_k_graph's torch.topk -> argmax-loop rewrite (sort op
    unsupported by the TFLite lowering)
Whether the 300M-parameter transformer front-end itself converts cleanly is
the open question this script answers.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODELS_DIR = ROOT / "tflite_study" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from model_hf import Model  # noqa: E402

WEIGHTS_PATH = HERE / "models" / "model_LA_100_14_1e-06_full_run" / "best.pth"
CAL_NPY = MODELS_DIR / "calibration_data.npy"  # (N, 1, 64600) f32

FP32_PATH = MODELS_DIR / "wav2vec2_fp32.tflite"
INT8_PATH = MODELS_DIR / "wav2vec2_int8.tflite"
NB_SAMP = 64600
NUM_STATIC_CALIBRATION_SAMPLES = 5  # 300M-param model: static PT2E observes every
                                    # activation, keep this small to stay practical


def load_model():
    model = Model(None, "cpu")
    state = torch.load(WEIGHTS_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def patch_selu(model):
    A, S = 1.6732632423543772, 1.0507009873554805
    for mod in model.modules():
        if isinstance(mod, torch.nn.SELU):
            def fwd(self, x, _A=A, _S=S):
                return _S * F.elu(x, alpha=_A)
            mod.forward = fwd.__get__(mod, mod.__class__)
    return model


def patch_graphpool_topk(model):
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
                idx_exp = idx.unsqueeze(-1).expand(-1, -1, n_feat)
                h = h * scores
                h = torch.gather(h, 1, idx_exp)
                return h
            mod.top_k_graph = top_k_graph.__get__(mod, mod.__class__)
    return model


def build_model():
    model = load_model()
    patch_selu(model)
    patch_graphpool_topk(model)
    return model


def main():
    import litert_torch
    from litert_torch.quantize.quant_config import QuantConfig
    from litert_torch.quantize.pt2e_quantizer import PT2EQuantizer, get_symmetric_quantization_config
    from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
    import warnings
    warnings.filterwarnings("ignore")

    print("Converting Wav2Vec2/XLS-R (fine-tuned, best.pth) model to TFLite FP32 and INT8")
    model = build_model()
    nb = sum(p.view(-1).size()[0] for p in model.parameters())
    print(f"Model params: {nb}")
    sample = (torch.randn(1, NB_SAMP),)

    with torch.no_grad():
        ref = load_model()
        ref_out = ref(sample[0])
        patched_out = model(*sample)
        max_diff = (ref_out - patched_out).abs().max().item()
        print(f"  patch sanity check: max |ref - patched| = {max_diff:.3e}")

    print("\n  [Step A] FP32 export via litert_torch ...")
    fp32_edge = litert_torch.convert(model, sample)
    fp32_edge.export(str(FP32_PATH))
    print(f"  FP32 TFLite saved: {FP32_PATH}  ({FP32_PATH.stat().st_size/1024/1024:.1f} MB)")

    print("\n  [Step B] PT2E prepare + calibrate + convert (INT8, symmetric, per-channel, static) ...")
    quantizer = PT2EQuantizer().set_global(
        get_symmetric_quantization_config(is_per_channel=True, is_dynamic=False)
    )
    exported = torch.export.export(model, sample).module()
    prepared = prepare_pt2e(exported, quantizer)

    cal = np.load(CAL_NPY).reshape(-1, 1, 64600)[:, 0, :NB_SAMP].astype(np.float32)
    n_cal = min(NUM_STATIC_CALIBRATION_SAMPLES, cal.shape[0])
    print(f"  Running {n_cal} calibration samples through the prepared model ...")
    for i in range(n_cal):
        prepared(torch.from_numpy(cal[i:i+1]))

    converted = convert_pt2e(prepared, fold_quantize=False)
    int8_edge = litert_torch.convert(converted, sample, quant_config=QuantConfig(pt2e_quantizer=quantizer))
    int8_edge.export(str(INT8_PATH))
    print(f"  INT8 TFLite saved: {INT8_PATH}  ({INT8_PATH.stat().st_size/1024/1024:.1f} MB)")

    pt_mb = WEIGHTS_PATH.stat().st_size / 1024 / 1024
    fp32_mb = FP32_PATH.stat().st_size / 1024 / 1024
    int8_mb = INT8_PATH.stat().st_size / 1024 / 1024
    print("\nModel size summary:")
    print(f"  PyTorch Wav2Vec2 weights : {pt_mb:.1f} MB")
    print(f"  TFLite FP32              : {fp32_mb:.1f} MB")
    print(f"  TFLite INT8              : {int8_mb:.1f} MB")
    print(f"  INT8 size reduction      : {fp32_mb / int8_mb:.2f}x")


if __name__ == "__main__":
    main()
