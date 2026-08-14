"""
Convert the (locally-trained) RawNet2 PyTorch model to TFLite FP32 and INT8.

Mirrors the AASIST/RawGAT-ST recipe (code/models/assist/convert_assist_to_tflite.py,
code/models/rawgat/convert_rawgat_to_tflite.py):
  1. export the wrapped model
  2. prepare_pt2e() with a symmetric quantizer
  3. run real calibration audio through the prepared model
  4. convert_pt2e() to fold in the collected quantization parameters
  5. litert_torch.convert() the already-quantized module to TFLite

RawNet2 needs a different patch set than AASIST/RawGAT-ST: it has no graph
attention/top-k pooling, but adds a 3-layer, 1024-unit GRU (confirmed
separately that both torch.export and litert_torch lower nn.GRU without
issue) and uses LeakyReLU instead of SELU in its residual blocks (LeakyReLU
needs no workaround). What does need patching:
  - SincConv: same self.filters-mutated-in-forward pattern as AASIST/
    RawGAT-ST's CONV; precompute the (input-independent) filter bank once.
  - The single top-level SELU (after first_bn, before block0): F.elu-based
    rewrite, learned from RawGAT-ST's PT2E/layout bug to sidestep it
    pre-emptively rather than hit it again.
  - nn.MaxPool1d(3): force explicit stride, same rationale as the MaxPool2d
    patch elsewhere (implicit stride=kernel_size can be dropped on lowering).
"""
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

RAWNET2_DIR = ROOT / "code" / "rawnet2-antispoofing"
sys.path.insert(0, str(RAWNET2_DIR))
from model import RawNet  # noqa: E402

RAWNET2_CONFIG = RAWNET2_DIR / "model_config_RawNet2.yaml"
RAWNET2_WEIGHTS = (RAWNET2_DIR / "models" /
                   "model_logical_weighted_CCE_100_32_0.0001_full_run" / "epoch_99.pth")
CAL_NPY = MODELS_DIR / "calibration_data.npy"  # (N, 1, 64600) f32, truncated to NB_SAMP below

FP32_PATH = MODELS_DIR / "rawnet2_fp32.tflite"
INT8_PATH = MODELS_DIR / "rawnet2_int8.tflite"
NB_SAMP = 64000  # RawNet2's nb_samp (not 64600 like AASIST/RawGAT-ST)
NUM_STATIC_CALIBRATION_SAMPLES = 20


def load_model():
    with open(RAWNET2_CONFIG) as f:
        cfg = yaml.safe_load(f)
    model = RawNet(cfg["model"], "cpu")
    state = torch.load(RAWNET2_WEIGHTS, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


class RawNet2Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x, is_test=False)


def patch_sincconv(model):
    """SincConv assigns self.filters/self.band_pass inside forward(); the
    filter bank only depends on fixed (sample_rate, kernel_size, freq)
    constants, not on x, so precompute it once and make forward a pure
    F.conv1d."""
    for mod in model.modules():
        if mod.__class__.__name__ == "SincConv":
            for i in range(len(mod.freq) - 1):
                fmin, fmax = mod.freq[i], mod.freq[i + 1]
                hHigh = (2 * fmax / mod.sample_rate) * np.sinc(2 * fmax * mod.hsupp.numpy() / mod.sample_rate)
                hLow = (2 * fmin / mod.sample_rate) * np.sinc(2 * fmin * mod.hsupp.numpy() / mod.sample_rate)
                hideal = hHigh - hLow
                mod.band_pass[i, :] = torch.Tensor(np.hamming(mod.kernel_size)) * torch.Tensor(hideal)
            fixed_filters = mod.band_pass.clone().view(mod.out_channels - 1, 1, mod.kernel_size)

            def fwd(self, x, _filt=fixed_filters):
                return F.conv1d(x, _filt.to(x.device), stride=self.stride,
                                padding=self.padding, dilation=self.dilation,
                                bias=None, groups=1)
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


def patch_maxpool1d(model):
    for mod in model.modules():
        if isinstance(mod, torch.nn.MaxPool1d):
            ks = mod.kernel_size
            st = mod.stride if mod.stride is not None else ks
            def fwd(self, x, _ks=ks, _st=st):
                return F.max_pool1d(x, kernel_size=_ks, stride=_st)
            mod.forward = fwd.__get__(mod, mod.__class__)
    return model


def build_model():
    model = RawNet2Wrapper(load_model()).eval()
    patch_sincconv(model)
    patch_selu(model)
    patch_maxpool1d(model)
    return model


def main():
    import litert_torch
    from litert_torch.quantize.quant_config import QuantConfig
    from litert_torch.quantize.pt2e_quantizer import PT2EQuantizer, get_symmetric_quantization_config
    from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
    import warnings
    warnings.filterwarnings("ignore")

    print("Converting RawNet2 (locally trained, epoch 99) model to TFLite FP32 and INT8")
    model = build_model()
    nb = sum(p.view(-1).size()[0] for p in model.model.parameters())
    print(f"Model params: {nb}")
    sample = (torch.randn(1, NB_SAMP),)

    with torch.no_grad():
        ref = load_model()
        ref_out = ref(sample[0], is_test=False)
        patched_out = model(*sample)
        max_diff = (ref_out - patched_out).abs().max().item()
        print(f"  patch sanity check: max |ref - patched| = {max_diff:.3e}")

    print("\n  [Step A] FP32 export via litert_torch ...")
    fp32_edge = litert_torch.convert(model, sample)
    fp32_edge.export(str(FP32_PATH))
    print(f"  FP32 TFLite saved: {FP32_PATH}  ({FP32_PATH.stat().st_size/1024:.1f} KB)")

    print("\n  [Step B] PT2E prepare + calibrate + convert (INT8, symmetric, per-channel, static) ...")
    # litert_torch's own GRU annotator (_annotate_gru_io_only) unconditionally
    # indexes input_nodes[1] for every GRU partition get_source_partitions()
    # finds -- before any filter_fn gets a chance to exclude it -- and our
    # export's GRU partition only has one input node, so it crashes with
    # IndexError regardless of whether hx is passed explicitly (confirmed:
    # PyTorch's default GRU decomposition already inserts an explicit zeros
    # hx node either way) or the GRU module is routed through
    # set_module_type(..., None) (confirmed: still crashes, since the crash
    # happens inside the source-partition scan itself, not the per-node
    # annotation step the filter_fn/None-config path guards). This is a bug
    # in the library, not something fixable from the model side (tried
    # passing an explicit hx, and routing GRU through set_module_type(...,
    # None) -- neither changes where the crash happens), so patch the
    # registered annotator directly: same logic, skip partitions with fewer
    # than 2 input nodes instead of crashing. Those GRU layers are then
    # simply left unannotated -- FP32 inside an otherwise-INT8 graph.
    import itertools
    import litert_torch.quantize.pt2e_quantizer_utils as _ptu
    from torch.fx.passes.utils.source_matcher_utils import get_source_partitions
    from torchao.quantization.pt2e.quantizer import QuantizationAnnotation
    _is_annotated = _ptu._is_annotated
    get_input_act_qspec = _ptu.get_input_act_qspec
    get_output_act_qspec = _ptu.get_output_act_qspec
    _mark_nodes_as_annotated = _ptu._mark_nodes_as_annotated

    def _patched_annotate_gru_io_only(gm, quantization_config, filter_fn=None):
        """Same as litert_torch's _annotate_gru_io_only, except partitions
        with fewer than 2 input nodes (our export's GRU shape) are skipped
        instead of crashing on input_nodes[1] -- see the comment above this
        function for why. Skipped GRU layers stay FP32."""
        gru_partitions = get_source_partitions(gm.graph, [torch.nn.GRU], filter_fn)
        gru_partitions = list(itertools.chain(*gru_partitions.values()))
        annotated_partitions = []
        n_skipped = 0
        for gru_partition in gru_partitions:
            output_nodes = gru_partition.output_nodes
            input_nodes = gru_partition.input_nodes
            if len(input_nodes) < 2:
                n_skipped += 1
                continue
            if _is_annotated(input_nodes + output_nodes):
                continue
            annotated_partitions.append(gru_partition.nodes)
            input_act = input_nodes[0]
            input_act_user = next(iter(input_act.users.keys()))
            input_act_user.meta["quantization_annotation"] = QuantizationAnnotation(
                input_qspec_map={input_act: get_input_act_qspec(quantization_config)},
                _annotated=True,
            )
            hidden_state = input_nodes[1]
            hidden_state_user = next(iter(hidden_state.users.keys()))
            hidden_state_user.meta["quantization_annotation"] = QuantizationAnnotation(
                input_qspec_map={hidden_state: get_input_act_qspec(quantization_config)},
                _annotated=True,
            )
            for output in output_nodes:
                output.meta["quantization_annotation"] = QuantizationAnnotation(
                    output_qspec=get_output_act_qspec(quantization_config), _annotated=True,
                )
            _mark_nodes_as_annotated(list(gru_partition.nodes))
        if n_skipped:
            print(f"    (skipping INT8 annotation for {n_skipped} GRU partition(s) -- "
                  f"litert_torch annotator bug, see comment in this script; stays FP32)")
        return annotated_partitions

    _ptu.OP_TO_ANNOTATOR["gru_io_only"] = _patched_annotate_gru_io_only

    quantizer = PT2EQuantizer().set_global(
        get_symmetric_quantization_config(is_per_channel=True, is_dynamic=False)
    )
    exported = torch.export.export(model, sample).module()
    prepared = prepare_pt2e(exported, quantizer)

    cal = np.load(CAL_NPY).reshape(-1, 1, 64600)[:, :, :NB_SAMP].astype(np.float32)
    n_cal = min(NUM_STATIC_CALIBRATION_SAMPLES, cal.shape[0])
    print(f"  Running {n_cal} calibration samples through the prepared model ...")
    for i in range(n_cal):
        prepared(torch.from_numpy(cal[i]))

    converted = convert_pt2e(prepared, fold_quantize=False)
    int8_edge = litert_torch.convert(converted, sample, quant_config=QuantConfig(pt2e_quantizer=quantizer))
    int8_edge.export(str(INT8_PATH))
    print(f"  INT8 TFLite saved: {INT8_PATH}  ({INT8_PATH.stat().st_size/1024:.1f} KB)")

    pt_kb = RAWNET2_WEIGHTS.stat().st_size / 1024
    fp32_kb = FP32_PATH.stat().st_size / 1024
    int8_kb = INT8_PATH.stat().st_size / 1024
    print("\nModel size summary:")
    print(f"  PyTorch RawNet2 weights : {pt_kb:.1f} KB")
    print(f"  TFLite FP32             : {fp32_kb:.1f} KB")
    print(f"  TFLite INT8             : {int8_kb:.1f} KB")
    print(f"  INT8 size reduction     : {fp32_kb / int8_kb:.2f}x")


if __name__ == "__main__":
    main()
