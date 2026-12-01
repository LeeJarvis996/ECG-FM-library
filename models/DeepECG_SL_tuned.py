"""
DeepECG-SL  (supervised foundation model from HeartWise-AI / Montreal Heart Institute)

Reference
- Paper : Nolin-Lapalme, Sowa et al. "Foundation models for electrocardiogram
          interpretation: clinical implications." European Heart Journal (2026)
          47:2174-2186. https://doi.org/10.1093/eurheartj/ehaf1119
- Code  : https://github.com/HeartWise-AI/DeepECG_Docker
          (architecture: notebooks/EfficientNetv2.py ; best config: Supp. Table S8)

The released DeepECG-SL best model is a 1-D EfficientNet-V2-S ("s_v2") with the
Squeeze-and-Excitation / (Fused-)MBConv block design optimised on the MHI dataset.
~1.51 M parameters. The whole architecture is vendored below so this single file is
self-contained, matching the convention of the other *_tuned models in this repo.

Checkpoint
----------
HeartWise releases several artefacts; this loader auto-detects all of them from
``configs.pretrained_model_path``:
  * ``sl_model.h5``                  -> full pickled EfficientNet1DV2 module
                                        (HF: heartwise/EfficientNetV2_SL_Model_Tunable)
  * ``efficientnetv2_*.pt``          -> TorchScript (jit) task checkpoints
                                        (HF: heartwise/efficientnetv2_77_classes, ...)
  * a plain ``state_dict`` / ``{'state_dict': ...}`` / ``{'model': ...}``
In every case the convolutional backbone is loaded and the classification head is
re-initialised for ``configs.num_class`` outputs (partial name+shape matching).

The architecture has no size variants in the released weights (only "s_v2" was kept),
but the variant is auto-selected from the checkpoint file name if it contains
``_m_``/``medium`` or ``_l_``/``large`` so that future medium/large releases load
without code changes.
"""
import os
import math
import torch
import torch.nn as nn

from layers.Pretrained_Alignment import resampling


# ----------------------------------------------------------------------------- #
#  EfficientNet-V2 1-D building blocks (vendored from DeepECG_Docker)            #
# ----------------------------------------------------------------------------- #
def _find_optimal_num_groups(num_channels):
    target_num_groups = num_channels // 2
    best_diff = num_channels
    best_divisor = 1
    for divisor in range(1, num_channels + 1):
        if num_channels % divisor == 0:
            diff = abs(divisor - target_num_groups)
            if diff < best_diff:
                best_diff = diff
                best_divisor = divisor
            elif diff == best_diff and divisor > best_divisor:
                best_divisor = divisor
    return best_divisor


def get_backbone_config(variant):
    configs = {
        'b0_v1': {'width_coefficient': 1.0, 'depth_coefficient': 1.0},
        'b1_v1': {'width_coefficient': 1.0, 'depth_coefficient': 1.1},
        'b2_v1': {'width_coefficient': 1.1, 'depth_coefficient': 1.2},
        'b3_v1': {'width_coefficient': 1.2, 'depth_coefficient': 1.4},
        'b4_v1': {'width_coefficient': 1.4, 'depth_coefficient': 1.8},
        'b5_v1': {'width_coefficient': 1.6, 'depth_coefficient': 2.2},
        'b6_v1': {'width_coefficient': 1.8, 'depth_coefficient': 2.6},
        'b7_v1': {'width_coefficient': 2.0, 'depth_coefficient': 3.1},
        'b0_v2': {'width_coefficient': 1.0, 'depth_coefficient': 1.0},
        'b1_v2': {'width_coefficient': 1.0, 'depth_coefficient': 1.1},
        'b2_v2': {'width_coefficient': 1.1, 'depth_coefficient': 1.2},
        'b3_v2': {'width_coefficient': 1.2, 'depth_coefficient': 1.4},
        'b4_v2': {'width_coefficient': 1.4, 'depth_coefficient': 1.8},
        'b5_v2': {'width_coefficient': 1.6, 'depth_coefficient': 2.2},
        'b6_v2': {'width_coefficient': 1.8, 'depth_coefficient': 2.6},
        'b7_v2': {'width_coefficient': 2.0, 'depth_coefficient': 3.1},
        's_v2':  {'width_coefficient': 1.0, 'depth_coefficient': 2.0},
        'm_v2':  {'width_coefficient': 1.1, 'depth_coefficient': 2.1},
        'l_v2':  {'width_coefficient': 1.2, 'depth_coefficient': 2.2},
    }
    return configs[variant]


def get_activation(name='relu'):
    activations = {
        'relu': nn.ReLU(),
        'swish': nn.SiLU(),
        'mish': nn.Mish(),
        'selu': nn.SELU(),
        'gelu': nn.GELU(),
        'leaky_relu': nn.LeakyReLU(0.01),
    }
    return activations[name]


class CustomNorm(nn.Module):
    def __init__(self, num_features, norm_type="batch"):
        super().__init__()
        if norm_type == "batch":
            self.norm = nn.BatchNorm1d(num_features)
        elif norm_type == "group":
            optimal_groups = _find_optimal_num_groups(num_features)
            self.norm = nn.GroupNorm(num_groups=optimal_groups, num_channels=num_features)
        elif norm_type == "layer":
            self.norm = nn.LayerNorm(normalized_shape=[num_features])
        elif norm_type == "instance":
            self.norm = nn.InstanceNorm1d(num_features)
        else:
            raise ValueError(f"Unsupported norm_type {norm_type}")

    def forward(self, x):
        return self.norm(x)


class SEBlock(nn.Module):
    def __init__(self, in_channels, reduced_dim, activation_func=nn.ReLU(inplace=True)):
        super(SEBlock, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(in_channels, reduced_dim, 1),
            activation_func,
            nn.Conv1d(reduced_dim, in_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x)


class StochasticDepth(nn.Module):
    def __init__(self, drop_prob):
        super(StochasticDepth, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.training and self.drop_prob > 0.:
            keep_prob = 1 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
            random_tensor.floor_()
            return x.div(keep_prob) * random_tensor
        return x


class FusedMBConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, activation='relu',
                 use_se=False, se_ratio=4, dropout_rate=0.0, stochastic_depth_prob=0.0, norm_type="batch"):
        super(FusedMBConv1d, self).__init__()
        self.use_residual = in_channels == out_channels and stride == 1
        activation_func = get_activation(activation)

        self.fused_conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2, bias=False),
            CustomNorm(out_channels, norm_type),
            activation_func,
        )

        self.stochastic_depth = StochasticDepth(stochastic_depth_prob) if self.use_residual else nn.Identity()
        self.se = SEBlock(out_channels, max(1, int(out_channels // se_ratio)), activation_func) if use_se else nn.Identity()
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, x):
        identity = x if self.use_residual else None
        x = self.fused_conv(x)
        x = self.se(x)
        x = self.dropout(x)
        if self.use_residual:
            x = self.stochastic_depth(x) + identity
        return x


class MBConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expansion=1, activation='relu',
                 use_se=False, se_ratio=4, dropout_rate=0.0, stochastic_depth_prob=0.0, norm_type="batch"):
        super(MBConv1d, self).__init__()
        self.use_residual = in_channels == out_channels and stride == 1
        activation_func = get_activation(activation)
        mid_channels = in_channels * expansion

        self.expand_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, 1, bias=False),
            CustomNorm(mid_channels, norm_type),
            activation_func,
        ) if expansion > 1 else nn.Identity()

        self.depthwise_conv = nn.Sequential(
            nn.Conv1d(mid_channels, mid_channels, kernel_size, stride=stride, padding=kernel_size // 2, groups=mid_channels, bias=False),
            CustomNorm(mid_channels, norm_type),
            activation_func,
        )

        self.se = SEBlock(mid_channels, max(1, int(mid_channels // se_ratio)), activation_func) if use_se else nn.Identity()
        self.project_conv = nn.Sequential(
            nn.Conv1d(mid_channels, out_channels, 1, bias=False),
            CustomNorm(out_channels, norm_type),
        )

        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.stochastic_depth = StochasticDepth(stochastic_depth_prob) if self.use_residual else nn.Identity()

    def forward(self, x):
        identity = x if self.use_residual else None
        x = self.expand_conv(x)
        x = self.depthwise_conv(x)
        x = self.se(x)
        x = self.project_conv(x)
        x = self.dropout(x)
        if self.use_residual:
            x = self.stochastic_depth(x) + identity
        return x


class EfficientNet1DV2(nn.Module):
    def __init__(
        self,
        variant='s_v2',
        input_channels=12,
        num_classes=77,
        activation='leaky_relu',
        se_ratio=[4, 4, 4, 4, 4, 4, 4],
        base_depths=[1, 1, 2, 2, 3, 4, 5],
        base_channels=[12, 12, 24, 32, 64, 80, 128, 640],
        expansion_factors=[1, 2, 2, 2, 2, 2, 2],
        stochastic_depth_prob=0.304,
        dropout_rate=0.1193,
        use_se=True,
        kernel_sizes=[3, 3, 5, 3, 5, 3, 3, 3],
        strides=[1, 1, 2, 2, 2, 2, 2, 2],
        norm_type="batch",
    ):
        super(EfficientNet1DV2, self).__init__()
        config = get_backbone_config(variant)
        width_coefficient, depth_coefficient = config['width_coefficient'], config['depth_coefficient']

        channels = [max(1, int(c * width_coefficient)) for c in base_channels]
        depths = [max(1, math.ceil(d * depth_coefficient)) for d in base_depths]

        self.initial_conv = nn.Sequential(
            nn.Conv1d(input_channels, channels[0], kernel_size=kernel_sizes[0], stride=strides[0], padding=kernel_sizes[0] // 2, bias=False),
            CustomNorm(channels[0], norm_type),
            get_activation(activation),
        )

        self.features = self._make_layers(channels, depths, kernel_sizes, strides, expansion_factors,
                                          se_ratio, activation, stochastic_depth_prob, dropout_rate,
                                          use_se, norm_type, variant=variant)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(channels[-1], num_classes),
        )

        self.final_conv = nn.Conv1d(channels[-2], channels[-1], kernel_size=1, stride=1, padding=0)
        self.final_norm = CustomNorm(channels[-1], norm_type)

    def _make_layers(self, channels, depths, kernel_sizes, strides, expansion_factors, se_ratio,
                     activation, stochastic_depth_prob, dropout_rate, use_se, norm_type, variant):
        layers = []
        in_channels = channels[0]
        for i, (out_channels, num_blocks) in enumerate(zip(channels[1::], depths[1::])):
            stride = strides[i]
            if 'v2' in variant:
                for j in range(num_blocks):
                    if j > 0:
                        stride = 1
                    block = MBConv1d(in_channels, out_channels, kernel_sizes[i], stride, expansion_factors[i],
                                     activation, use_se, se_ratio[i], dropout_rate, stochastic_depth_prob, norm_type) \
                        if i > 3 else \
                        FusedMBConv1d(in_channels, out_channels, kernel_sizes[i], stride, activation,
                                      use_se, se_ratio[i], dropout_rate, stochastic_depth_prob, norm_type)
                    layers.append(block)
                    in_channels = out_channels
            else:
                for j in range(num_blocks):
                    if j > 0:
                        stride = 1
                    block = MBConv1d(in_channels, out_channels, kernel_sizes[i], stride, expansion_factors[i],
                                     activation, use_se, se_ratio[i], dropout_rate, stochastic_depth_prob, norm_type)
                    layers.append(block)
                    in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.initial_conv(x)
        x = self.features(x)
        x = self.final_conv(x)
        x = self.final_norm(x)
        x = self.classifier(x)
        return x


# ----------------------------------------------------------------------------- #
#  Benchmark wrapper                                                            #
# ----------------------------------------------------------------------------- #
# Best DeepECG-SL configuration (Supplementary Table S8). Only "s_v2" weights are
# released; medium/large entries are provided so future releases load by file name.
_SIZE_CONFIGS = {
    's': dict(variant='s_v2', base_channels=[12, 12, 24, 32, 64, 80, 128, 640]),
    'm': dict(variant='m_v2', base_channels=[12, 12, 24, 32, 64, 80, 128, 640]),
    'l': dict(variant='l_v2', base_channels=[12, 12, 24, 32, 64, 80, 128, 640]),
}


def _infer_size(path):
    """Auto-select the architecture variant from the official checkpoint file name."""
    name = os.path.basename(str(path)).lower()
    if any(k in name for k in ['_l_', '_large', 'large', 'l_v2']):
        return 'l'
    if any(k in name for k in ['_m_', '_medium', 'medium', 'm_v2']):
        return 'm'
    return 's'  # default: the only released DeepECG-SL size


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate

        size = _infer_size(getattr(configs, 'pretrained_model_path', '') or '')
        size_cfg = _SIZE_CONFIGS[size]

        # Best-performing DeepECG-SL hyper-parameters (Supp. Table S8).
        self.backbone = EfficientNet1DV2(
            variant=size_cfg['variant'],
            input_channels=12,
            num_classes=configs.num_class,
            activation='leaky_relu',
            se_ratio=[4, 4, 4, 4, 4, 4, 4],
            base_depths=[1, 1, 2, 2, 3, 4, 5],
            base_channels=size_cfg['base_channels'],
            expansion_factors=[1, 2, 2, 2, 2, 2, 2],
            stochastic_depth_prob=0.304,
            dropout_rate=0.1193,
            use_se=True,
            kernel_sizes=[3, 3, 5, 3, 5, 3, 3, 3],
            strides=[1, 1, 2, 2, 2, 2, 2, 2],
            norm_type="batch",
        )

        if not configs.random_initialization:
            self.__initialize_weights(configs.pretrained_model_path)

    def __initialize_weights(self, pretrained_path):
        print(f"Loading pretrained weights from {pretrained_path} ...")

        # The released `sl_model.h5` is a *whole pickled module* saved by the original
        # repo with `from EfficientNetv2 import *`, so the pickle references the classes
        # as `EfficientNetv2.<ClassName>`. We vendor those exact classes in THIS module,
        # so we alias ourselves as `EfficientNetv2` to let the unpickler resolve them.
        import sys
        sys.modules.setdefault('EfficientNetv2', sys.modules[__name__])

        # 1) Try TorchScript first (released task checkpoints are jit-scripted).
        pretrained_dict = None
        try:
            scripted = torch.jit.load(pretrained_path, map_location='cpu')
            pretrained_dict = scripted.state_dict()
            print("[INFO] Loaded TorchScript checkpoint; extracted state_dict.")
        except Exception:
            obj = torch.load(pretrained_path, map_location='cpu', weights_only=False)
            if isinstance(obj, nn.Module):                       # full pickled module (sl_model.h5)
                pretrained_dict = obj.state_dict()
                print("[INFO] Loaded full pickled nn.Module; extracted state_dict.")
            elif isinstance(obj, dict):
                if 'state_dict' in obj:
                    pretrained_dict = obj['state_dict']
                elif 'model' in obj:
                    pretrained_dict = obj['model']
                else:
                    pretrained_dict = obj
            else:
                raise ValueError(f"Unrecognised checkpoint object: {type(obj)}")

        # The released keys may be bare ("initial_conv.0.weight", "classifier.3.weight").
        # Try matching them both directly and under the "backbone." prefix.
        model_dict = self.state_dict()
        matched_dict = {}
        skipped = []
        total_params = sum(p.numel() for p in model_dict.values())
        loaded_params = 0

        for k, v in pretrained_dict.items():
            candidates = [k, f"backbone.{k}", k.replace("backbone.", "")]
            placed = False
            for ck in candidates:
                if ck in model_dict and model_dict[ck].size() == v.size():
                    matched_dict[ck] = v
                    loaded_params += v.numel()
                    placed = True
                    break
            if placed:
                print(f"[LOADED] {k} -> shape: {tuple(v.shape)}")
            else:
                skipped.append((k, tuple(v.shape) if hasattr(v, 'shape') else "N/A"))
                print(f"[SKIPPED] {k} -- shape mismatch or not found (likely the classification head).")

        model_dict.update(matched_dict)
        self.load_state_dict(model_dict)

        print(f"Loaded {len(matched_dict)} tensors with {loaded_params} parameters.")
        print(f"Skipped {len(skipped)} tensors.")
        print(f"Load ratio: {loaded_params / total_params:.2%} ({loaded_params}/{total_params} parameters)")

    def forward(self, x):
        # x: (B, seq_len, 12) -> (B, 12, seq_len)
        x = x.transpose(1, 2)
        # DeepECG operates natively at 250 Hz (Supp. S2 preprocessing, fs=250;
        # 10 s => 2500 samples).
        if self.ecg_sample_rate != 250:
            x = resampling(x, sample_rate=self.ecg_sample_rate, target_sample_rate=250)
        # Official models/efficientnet_wrapper.py converts mV to the MHI
        # amplitude scale before the encoder. Do not normalize per record.
        x = x.float() * (1.0 / 0.0048)
        return self.backbone(x)
