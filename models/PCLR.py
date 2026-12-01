"""
PCLR Model - PyTorch reproduction of the Keras PCLR ECG model.

Architecture: 4-block ResNet-style 1D CNN for ECG signals.
  Stem:   Conv1D(12->64, k=16) -> BN -> ReLU
  Block1: 64->128,  downsample 4x
  Block2: 128->196, downsample 4x
  Block3: 196->256, downsample 4x
  Block4: 256->320, downsample 4x
  GlobalAvgPool -> Linear(320 -> num_class)
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────
# Utility functions (ECG preprocessing)
# ──────────────────────────────────────────────────────────────────────

def preprocess_ecg(x: torch.Tensor) -> torch.Tensor:
    """Interpolate the complete (B, C, L) record to 4096 endpoint-aligned samples.

    Matches ml4h/model_zoo/PCLR/preprocess_ecg.py, which uses np.interp
    over [0, 1]. Pretraining used 10-second, 12-lead ECGs in mV.
    This does not impose a separate 500 Hz resampling or truncate the record.
    """
    if x.shape[-1] == 4096:
        return x
    return F.interpolate(x, size=4096, mode='linear', align_corners=True)


# ──────────────────────────────────────────────────────────────────────
# Same-padding Conv1D (replicates TF/Keras "same" padding behaviour)
# ──────────────────────────────────────────────────────────────────────

class Conv1dSame(nn.Module):
    """Conv1D with TensorFlow-style 'same' padding."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, stride: int = 1, bias: bool = False):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=0, bias=bias)
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_len = x.shape[2]
        out_len = math.ceil(in_len / self.stride)
        pad_total = max((out_len - 1) * self.stride + self.kernel_size - in_len, 0)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        if pad_left > 0 or pad_right > 0:
            x = F.pad(x, (pad_left, pad_right))
        return self.conv(x)


# ──────────────────────────────────────────────────────────────────────
# Same-padding MaxPool1D
# ──────────────────────────────────────────────────────────────────────

class MaxPool1dSame(nn.Module):
    """MaxPool1D with TensorFlow-style 'same' padding."""

    def __init__(self, kernel_size: int, stride: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_len = x.shape[2]
        out_len = math.ceil(in_len / self.stride)
        pad_total = max((out_len - 1) * self.stride + self.kernel_size - in_len, 0)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        if pad_left > 0 or pad_right > 0:
            x = F.pad(x, (pad_left, pad_right), value=-float('inf'))
        return F.max_pool1d(x, self.kernel_size, self.stride)


# ──────────────────────────────────────────────────────────────────────
# Residual block
# ──────────────────────────────────────────────────────────────────────

class ResBlock(nn.Module):
    """
    One residual block of the PCLR architecture.

    Main path:
        Conv1D(in_ch -> out_ch, k=16, s=1, same) -> BN -> ReLU
        -> Conv1D(out_ch -> out_ch, k=16, s=4, same)

    Skip path:
        MaxPool1D(4, 4, same)
        -> Conv1D(in_ch -> out_ch, k=1, s=1, same)

    Merge: Add -> BN -> ReLU. The next skip path receives the raw sum,
    whereas the next main path receives the post-activation tensor.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 16, stride: int = 4):
        super().__init__()
        # Main path
        self.conv_main1 = Conv1dSame(in_channels, out_channels, kernel_size, stride=1, bias=False)
        self.bn_main1 = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)
        self.relu_main1 = nn.ReLU(inplace=True)
        self.conv_main2 = Conv1dSame(out_channels, out_channels, kernel_size, stride=stride, bias=False)

        # Skip path
        self.pool_skip = MaxPool1dSame(kernel_size=stride, stride=stride)
        self.conv_skip = Conv1dSame(in_channels, out_channels, kernel_size=1, stride=1, bias=False)

        # After add
        self.bn_out = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)
        self.relu_out = nn.ReLU(inplace=True)

    def forward(self, inputs):
        x, residual = inputs
        # Main path
        main = self.conv_main1(x)
        main = self.bn_main1(main)
        main = self.relu_main1(main)
        main = self.conv_main2(main)

        # Skip path
        skip = self.pool_skip(residual)
        skip = self.conv_skip(skip)

        # Merge
        residual = main + skip
        out = self.bn_out(residual)
        out = self.relu_out(out)
        return out, residual


# ──────────────────────────────────────────────────────────────────────
# Full PCLR model
# ──────────────────────────────────────────────────────────────────────

class Model(nn.Module):
    """
    PCLR ECG model (PyTorch).

    Args:
        configs: configuration object with attributes:
            - num_class (int): number of output classes
            - ecg_sample_rate (int): input ECG sample rate
            - random_initialization (bool): if False, load weights from .h5
            - pretrained_model_path (str): path to the .h5 weight file
    """

    def __init__(self, configs):
        super().__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate

        # Stem
        self.stem_conv = Conv1dSame(12, 64, kernel_size=16, stride=1, bias=False)
        self.stem_bn = nn.BatchNorm1d(64, eps=1e-3, momentum=0.01)
        self.stem_relu = nn.ReLU(inplace=True)

        # Residual blocks
        self.block1 = ResBlock(64,  128, kernel_size=16, stride=4)
        self.block2 = ResBlock(128, 196, kernel_size=16, stride=4)
        self.block3 = ResBlock(196, 256, kernel_size=16, stride=4)
        self.block4 = ResBlock(256, 320, kernel_size=16, stride=4)

        # Classification head
        self.classifier = nn.Linear(320, configs.num_class)

        # Weight initialisation from pretrained .h5
        if not configs.random_initialization:
            self.__initialize_weights(configs.pretrained_model_path)

    # ----------------------------------------------------------------
    # Weight loading from Keras .h5
    # ----------------------------------------------------------------

    def __initialize_weights(self, pretrained_path: str):
        """Load weights from the Keras .h5 file into the PyTorch model."""
        import h5py

        f = h5py.File(pretrained_path, 'r')
        w = f['model_weights']

        loaded_params = 0
        failed_layers = []

        def _get(layer_name: str, weight_name: str) -> np.ndarray:
            return np.array(w[layer_name][layer_name][f'{weight_name}:0'])

        def _load_conv(module: Conv1dSame, layer_name: str):
            """
            Keras Conv1D kernel shape: (kernel_size, in_ch, out_ch)
            PyTorch Conv1d weight shape: (out_ch, in_ch, kernel_size)
            """
            nonlocal loaded_params
            try:
                kernel = _get(layer_name, 'kernel')  # (K, Cin, Cout)
                kernel = np.transpose(kernel, (2, 1, 0))  # (Cout, Cin, K)
                module.conv.weight.data = torch.from_numpy(kernel.copy())
                loaded_params += kernel.size
            except Exception as e:
                failed_layers.append((layer_name, str(e)))

        def _load_bn(module: nn.BatchNorm1d, layer_name: str):
            nonlocal loaded_params
            try:
                gamma = _get(layer_name, 'gamma')
                beta = _get(layer_name, 'beta')
                mean = _get(layer_name, 'moving_mean')
                var = _get(layer_name, 'moving_variance')
                module.weight.data = torch.from_numpy(gamma.copy())
                module.bias.data = torch.from_numpy(beta.copy())
                module.running_mean.data = torch.from_numpy(mean.copy())
                module.running_var.data = torch.from_numpy(var.copy())
                loaded_params += gamma.size + beta.size + mean.size + var.size
            except Exception as e:
                failed_layers.append((layer_name, str(e)))

        # --- Stem ---
        _load_conv(self.stem_conv, 'conv1d')
        _load_bn(self.stem_bn, 'batch_normalization')

        # --- Block 1 ---
        _load_conv(self.block1.conv_main1, 'conv1d_2')
        _load_bn(self.block1.bn_main1, 'batch_normalization_1')
        _load_conv(self.block1.conv_main2, 'conv1d_3')
        _load_conv(self.block1.conv_skip, 'conv1d_1')
        _load_bn(self.block1.bn_out, 'batch_normalization_2')

        # --- Block 2 ---
        _load_conv(self.block2.conv_main1, 'conv1d_5')
        _load_bn(self.block2.bn_main1, 'batch_normalization_3')
        _load_conv(self.block2.conv_main2, 'conv1d_6')
        _load_conv(self.block2.conv_skip, 'conv1d_4')
        _load_bn(self.block2.bn_out, 'batch_normalization_4')

        # --- Block 3 ---
        _load_conv(self.block3.conv_main1, 'conv1d_8')
        _load_bn(self.block3.bn_main1, 'batch_normalization_5')
        _load_conv(self.block3.conv_main2, 'conv1d_9')
        _load_conv(self.block3.conv_skip, 'conv1d_7')
        _load_bn(self.block3.bn_out, 'batch_normalization_6')

        # --- Block 4 ---
        _load_conv(self.block4.conv_main1, 'conv1d_11')
        _load_bn(self.block4.bn_main1, 'batch_normalization_7')
        _load_conv(self.block4.conv_main2, 'conv1d_12')
        _load_conv(self.block4.conv_skip, 'conv1d_10')
        _load_bn(self.block4.bn_out, 'batch_normalization_8')

        f.close()

        # --- Report ---
        total_params = sum(p.numel() for p in self.parameters()) + \
                       sum(b.numel() for b in self.buffers())
        classifier_params = sum(p.numel() for p in self.classifier.parameters())
        # Keras has no PyTorch num_batches_tracked buffers to import.
        batch_counters = sum(b.numel() for name, b in self.named_buffers()
                             if name.endswith('num_batches_tracked'))
        backbone_params = total_params - classifier_params - batch_counters
        ratio = loaded_params / backbone_params * 100 if backbone_params > 0 else 0

        print(f'[PCLR] Loaded pretrained weights from {pretrained_path}')
        print(f'[PCLR] Successfully loaded {loaded_params:,} / {backbone_params:,} backbone weight/statistic values ({ratio:.2f}%)')
        print(f'[PCLR] {batch_counters} PyTorch BatchNorm counters initialized locally (not pretrained weights).')
        if failed_layers:
            print(f'[PCLR] Failed to load {len(failed_layers)} layer(s):')
            for name, err in failed_layers:
                print(f'       - {name}: {err}')
            raise RuntimeError('PCLR pretrained backbone loading is incomplete; see failed layers above.')
        else:
            print(f'[PCLR] All backbone layers loaded successfully.')
    # ----------------------------------------------------------------
    # Forward pass
    # ----------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, length_of_ecg, num_lead)  — e.g. (B, L, 12)
        Returns:
            logits: (batch, num_class)
        """
        # (B, L, C) -> (B, C, L)  — PyTorch channels-first
        x = x.transpose(1, 2)
        x = preprocess_ecg(x)

        # Backbone
        x = self.stem_conv(x)
        x = self.stem_bn(x)
        x = self.stem_relu(x)

        # Official ResidualUnit propagates both the activation and raw sum.
        x, residual = self.block1((x, x))
        x, residual = self.block2((x, residual))
        x, residual = self.block3((x, residual))
        x, residual = self.block4((x, residual))

        # Global average pooling
        x = x.mean(dim=2)  # (B, 320)

        # Classification head
        x = self.classifier(x)  # (B, num_class)
        return x
