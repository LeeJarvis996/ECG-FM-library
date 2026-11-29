"""
CPC (Contrastive Predictive Coding) ECG Model

Reproduces the CPC model from:
  Mehari & Strodthoff, "Self-supervised representation learning from 12-lead ECG data"
  https://github.com/tmehari/ecg-selfsupervised

Architecture (fc_encoder variant, as used in cpc_on_all.pt):
  Encoder: 4 × [Conv1d(k=1,s=1) + BN + ReLU]   (12 -> 512 -> 512 -> 512 -> 512)
  RNN:     2-layer LSTM, hidden=512
  Head:    AdaptiveConcatPool -> BN -> Dropout -> Linear -> ReLU -> BN -> Dropout -> Linear
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────
# ECG preprocessing
# ──────────────────────────────────────────────────────────────────────

def resampling(x: torch.Tensor, sample_rate: int, target_sample_rate: int = 100) -> torch.Tensor:
    """
    Resample ECG signal from sample_rate to target_sample_rate.
    x: (batch, channels, length)
    """
    if sample_rate == target_sample_rate:
        return x
    target_length = int(x.shape[2] * target_sample_rate / sample_rate)
    return F.interpolate(x, size=target_length, mode='linear', align_corners=False)


def reshape_ecg(length: int, new_len: int, input: torch.Tensor) -> torch.Tensor:
    """
    Pad or crop ECG signal to new_len.
    input: (batch, channels, length)
    """
    if length >= new_len:
        return input[:, :, :new_len]
    else:
        pad_size = new_len - length
        return F.pad(input, (0, pad_size), mode='constant', value=0)


# ──────────────────────────────────────────────────────────────────────
# Helper modules (from clinical_ts.basic_conv1d and clinical_ts.cpc)
# ──────────────────────────────────────────────────────────────────────

def _conv1d(in_planes, out_planes, kernel_size=3, stride=1, bn=True):
    layers = []
    layers.append(nn.Conv1d(in_planes, out_planes,
                            kernel_size=kernel_size, stride=stride,
                            padding=(kernel_size - 1) // 2, bias=not bn))
    if bn:
        layers.append(nn.BatchNorm1d(out_planes))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def _listify(p, n):
    if not isinstance(p, (list, tuple)):
        p = [p]
    if len(p) == 1:
        p = p * n
    return list(p)


def _bn_drop_lin(n_in, n_out, bn=True, p=0., actn=None):
    layers = []
    if bn:
        layers.append(nn.BatchNorm1d(n_in))
    if p > 0:
        layers.append(nn.Dropout(p))
    layers.append(nn.Linear(n_in, n_out))
    if actn is not None:
        layers.append(actn)
    return layers


class AdaptiveConcatPoolRNN(nn.Module):
    def forward(self, x):
        # x: (batch, channels, seq)
        t1 = nn.AdaptiveAvgPool1d(1)(x).squeeze(-1)
        t2 = nn.AdaptiveMaxPool1d(1)(x).squeeze(-1)
        t3 = x[:, :, -1]
        return torch.cat([t1, t2, t3], dim=1)  # (batch, 3*channels)


# ──────────────────────────────────────────────────────────────────────
# CPC Encoder
# ──────────────────────────────────────────────────────────────────────

class CPCEncoder(nn.Sequential):
    """
    CPC Encoder: sequence of Conv1d blocks.
    For fc_encoder: strides=[1,1,1,1], kss=[1,1,1,1], features=[512,512,512,512]
    """
    def __init__(self, input_channels, strides, kss, features, bn=True):
        assert len(strides) == len(kss) == len(features)
        layers = []
        for i, (s, k, f) in enumerate(zip(strides, kss, features)):
            in_ch = input_channels if i == 0 else features[i - 1]
            layers.append(_conv1d(in_ch, f, kernel_size=k, stride=s, bn=bn))
        super().__init__(*layers)
        self.output_dim = features[-1]

    def encode(self, x):
        return self.forward(x).transpose(1, 2)


# ──────────────────────────────────────────────────────────────────────
# Full CPC Model with classification head
# ──────────────────────────────────────────────────────────────────────

class Model(nn.Module):
    # Fixed architecture params matching cpc_on_all.pt
    INPUT_CHANNELS = 12
    STRIDES = [1, 1, 1, 1]
    KSS = [1, 1, 1, 1]
    FEATURES = [512, 512, 512, 512]
    N_HIDDEN = 512
    N_LAYERS = 2
    LIN_FTRS_HEAD = [512]
    DROPOUT_HEAD = 0.5
    DISCRIMINATIVE_LR_FACTOR = 0.1

    def __init__(self, configs):
        super().__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate

        # --- Encoder ---
        self.encoder = CPCEncoder(
            input_channels=self.INPUT_CHANNELS,
            strides=self.STRIDES,
            kss=self.KSS,
            features=self.FEATURES,
            bn=True
        )

        # --- RNN (2-layer LSTM) ---
        self.rnn = nn.LSTM(
            input_size=self.FEATURES[-1],
            hidden_size=self.N_HIDDEN,
            num_layers=self.N_LAYERS,
            batch_first=True
        )

        # --- Classification head ---
        # AdaptiveConcatPool -> [BN, Dropout, Linear, ReLU] -> [BN, Dropout, Linear]
        head_layers = [AdaptiveConcatPoolRNN()]

        nf = 3 * self.N_HIDDEN  # concat pooling triples the features
        lin_ftrs = [nf] + self.LIN_FTRS_HEAD + [configs.num_class]
        ps = _listify(self.DROPOUT_HEAD, len(lin_ftrs) - 1)
        if len(ps) == 1:
            ps = [ps[0] / 2] * (len(lin_ftrs) - 2) + ps
        else:
            ps = [self.DROPOUT_HEAD / 2] * (len(lin_ftrs) - 2) + [self.DROPOUT_HEAD]
        actns = [nn.ReLU(inplace=True)] * (len(lin_ftrs) - 2) + [None]

        for ni, no, p, actn in zip(lin_ftrs[:-1], lin_ftrs[1:], ps, actns):
            head_layers += _bn_drop_lin(ni, no, bn=True, p=p, actn=actn)
        self.head = nn.Sequential(*head_layers)

        # --- Weight initialization ---
        if not configs.random_initialization:
            self.__initialize_weights(configs.pretrained_model_path)

    def __initialize_weights(self, pretrained_path: str):
        """Load pretrained CPC weights from a pytorch-lightning checkpoint (.pt)."""
        import sys
        import types

        _pl_mocks = {}
        for mod_name in [
            'pytorch_lightning',
            'pytorch_lightning.callbacks',
            'pytorch_lightning.callbacks.model_checkpoint',
        ]:
            if mod_name not in sys.modules:
                _pl_mocks[mod_name] = types.ModuleType(mod_name)
                sys.modules[mod_name] = _pl_mocks[mod_name]

        # Add a dummy ModelCheckpoint class that unpickling expects
        sys.modules['pytorch_lightning.callbacks.model_checkpoint'].ModelCheckpoint = type(
            'ModelCheckpoint', (), {}
        )

        try:
            checkpoint = torch.load(pretrained_path, map_location='cpu', weights_only=False)
        finally:
            # Clean up mocks
            for mod_name in _pl_mocks:
                sys.modules.pop(mod_name, None)

        pretrained_dict = checkpoint['state_dict']

        # Strip "model_cpc." prefix from checkpoint keys
        pretrained_dict = {
            k.replace('model_cpc.', ''): v
            for k, v in pretrained_dict.items()
            if k.startswith('model_cpc.')
        }

        # Filter: only load encoder + rnn weights (skip proj / head)
        model_dict = self.state_dict()
        loaded_params = 0
        failed_layers = []

        for k, v in pretrained_dict.items():
            if k.startswith('proj.'):
                continue
            if k.startswith('head.'):
                continue
            if k in model_dict:
                if v.shape == model_dict[k].shape:
                    model_dict[k] = v
                    loaded_params += v.numel()
                else:
                    failed_layers.append((k, f'shape mismatch: ckpt {v.shape} vs model {model_dict[k].shape}'))
            else:
                failed_layers.append((k, 'key not found in model'))

        self.load_state_dict(model_dict)

        # --- Report ---
        backbone_params = sum(p.numel() for p in self.encoder.parameters()) + \
                          sum(p.numel() for p in self.rnn.parameters()) + \
                          sum(b.numel() for b in self.encoder.buffers()) + \
                          sum(b.numel() for b in self.rnn.buffers())
        ratio = loaded_params / backbone_params * 100 if backbone_params > 0 else 0

        print(f'[CPC] Loaded pretrained weights from {pretrained_path}')
        print(f'[CPC] Successfully loaded {loaded_params:,} / {backbone_params:,} backbone parameters ({ratio:.2f}%)')
        if failed_layers:
            print(f'[CPC] Failed to load {len(failed_layers)} layer(s):')
            for name, err in failed_layers:
                print(f'       - {name}: {err}')
        else:
            print(f'[CPC] All backbone layers loaded successfully.')

    def get_layer_groups(self):
        """
        Return layer groups for discriminative learning rates (A2 strategy).
        """
        return (self.encoder, self.rnn, self.head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, L, C) -> (B, C, L) — PyTorch channels-first
        x = x.transpose(1, 2)

        # Resample to 100 Hz if needed (CPC pretrained at 100 Hz)
        if self.ecg_sample_rate != 100:
            x = resampling(x, sample_rate=self.ecg_sample_rate, target_sample_rate=100)

        # Pad / crop to fixed length (10 s × 100 Hz = 1000 samples)
        x = reshape_ecg(length=x.shape[2], new_len=10 * 100, input=x)

        # Encoder: (B, 12, 1000) -> (B, 1000, 512) via encode()
        x = self.encoder.encode(x)

        # RNN: (B, 1000, 512) -> (B, 1000, 512)
        x, _ = self.rnn(x)

        # Transpose for pooling: (B, 512, 1000)
        x = x.transpose(1, 2)

        # Head: AdaptiveConcatPool -> classifier -> (B, num_class)
        x = self.head(x)

        return x