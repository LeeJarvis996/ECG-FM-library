"""
LFBT - Lead-Fusion Barlow Twins (Liu et al., Information Fusion 2025)

Reference
- Paper : Liu, Pan, Li, Chang, Huang, Jiang. "Lead-fusion Barlow twins: A fused
          self-supervised learning method for multi-lead electrocardiograms."
          Information Fusion 114 (2025) 102698.
          https://doi.org/10.1016/j.inffus.2024.102698
- Code   : https://github.com/Aiwiscal/ECG_SSL_LFBT
           (models/vgg_1d.py = per-lead encoder ; models/mbn.py = MBC fusion)

Architecture (downstream = multi-branch concatenation, MBC)
-----------------------------------------------------------
LFBT pretrains one independent VGG16-style 1-D CNN encoder per lead via a fused
intra-/inter-lead Barlow-Twins loss. For downstream tasks the projector is discarded and
the per-lead encoder GAP outputs are concatenated (MBC), then a single linear classifier
maps them to the classes:

  8 leads  : II, III, V1, V2, V3, V4, V5, V6   (I, aVR, aVL, aVF are linear combinations
             of II/III and are dropped by the paper to cut computation)
  encoder  : VGG16-1D, alpha = 0.125  -> GAP output 64-d per lead
  MBC      : concat 8 x 64 = 512  ->  Linear(512, num_class)
  input    : each lead resampled to L = 2048 (2^11) and z-score normalised

Checkpoint
----------
The released `encoder_group_gamma_{0.6,0.8}.pth` store ``{'backbone_state_dict': [m0..m7]}``
where each ``mi`` is a *pickled VGG16 module* (its state_dict has only the backbone, no
``fc``). gamma is the pretraining intra/inter-lead trade-off (0.8 best for PTB-XL/CPSC,
0.6 best for Chapman) -- same architecture, so any file loads without code changes. We
load each backbone (strict=False; the per-lead ``fc`` is intentionally absent) and attach
a fresh MBC linear head for ``num_class``.
"""
import os
import sys
import types
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- #
#  VGG16-1D per-lead encoder (vendored from ECG_SSL_LFBT/models/vgg_1d.py)        #
# ----------------------------------------------------------------------------- #
def conv_layer(ch_in, ch_out, k_size, p_size):
    return nn.Sequential(
        nn.Conv1d(ch_in, ch_out, kernel_size=k_size, padding=p_size),
        nn.BatchNorm1d(ch_out),
        nn.ReLU())


def vgg_conv_block(in_list, out_list, k_list, p_list, pooling_k, pooling_s):
    layers = [conv_layer(int(in_list[i]), int(out_list[i]), k_list[i], p_list[i])
              for i in range(len(in_list))]
    layers += [nn.MaxPool1d(kernel_size=pooling_k, stride=pooling_s)]
    return nn.Sequential(*layers)


class VGG16(nn.Module):
    def __init__(self, ch_in=8, n_classes=1000, alpha=0.5):
        super(VGG16, self).__init__()
        self.alpha = alpha
        self.model = nn.Sequential(
            vgg_conv_block([ch_in, 64 * alpha], [64 * alpha, 64 * alpha], [3, 3], [1, 1], 2, 2),
            vgg_conv_block([64 * alpha, 128 * alpha], [128 * alpha, 128 * alpha], [3, 3], [1, 1], 2, 2),
            vgg_conv_block([128 * alpha, 256 * alpha, 256 * alpha], [256 * alpha, 256 * alpha, 256 * alpha],
                           [3, 3, 3], [1, 1, 1], 2, 2),
            vgg_conv_block([256 * alpha, 512 * alpha, 512 * alpha], [512 * alpha, 512 * alpha, 512 * alpha],
                           [3, 3, 3], [1, 1, 1], 2, 2),
            vgg_conv_block([512 * alpha, 512 * alpha, 512 * alpha], [512 * alpha, 512 * alpha, 512 * alpha],
                           [3, 3, 3], [1, 1, 1], 2, 2),
            nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Linear(int(512 * alpha), n_classes)

    def forward(self, x):
        x = self.model(x)
        x = x.view(-1, int(512 * self.alpha))
        return self.fc(x)


# Make the pickled `models.vgg_1d.VGG16` instances in the checkpoint resolvable.
_shim = types.ModuleType('models.vgg_1d')
_shim.VGG16 = VGG16
_shim.conv_layer = conv_layer
_shim.vgg_conv_block = vgg_conv_block
sys.modules.setdefault('models.vgg_1d', _shim)


# ----------------------------------------------------------------------------- #
#  Benchmark wrapper (MBC fusion)                                               #
# ----------------------------------------------------------------------------- #
# Indices of II, III, V1..V6 inside the standard 12-lead order
# [I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6].
_LFBT_LEAD_INDICES = [1, 2, 6, 7, 8, 9, 10, 11]
_ALPHA = 0.125
_SEQ_LEN = 2048


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.num_leads = 8
        self.lead_indices = _LFBT_LEAD_INDICES
        self.seq_len = _SEQ_LEN

        path = getattr(configs, 'pretrained_model_path', '') or ''
        backbones = None
        if not configs.random_initialization and os.path.isfile(path):
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            backbones = ckpt['backbone_state_dict']          # list of 8 VGG16 modules
            print(f"Loading pretrained weights from {path} ...")

        # one VGG16 backbone per lead (fc stripped, like the original mbn.py)
        encoders = []
        loaded_tensors = 0
        for i in range(self.num_leads):
            vgg = VGG16(ch_in=1, alpha=_ALPHA)
            if backbones is not None:
                sd = backbones[i].state_dict() if isinstance(backbones[i], nn.Module) else backbones[i]
                missing, unexpected = vgg.load_state_dict(sd, strict=False)
                assert set(missing) == {'fc.weight', 'fc.bias'} and unexpected == [], \
                    f"lead {i}: unexpected mismatch (missing={missing}, unexpected={unexpected})"
                loaded_tensors += len(sd)
            encoders.append(nn.Sequential(*list(vgg.children())[:-1]))   # drop fc
        self.encoders = nn.ModuleList(encoders)

        feat_dim = self.num_leads * int(512 * _ALPHA)        # 8 x 64 = 512
        self.fc = nn.Linear(feat_dim, configs.num_class)

        if backbones is not None:
            total_bb = sum(p.numel() for e in self.encoders for p in e.parameters())
            print(f"Loaded {loaded_tensors} tensors into 8 per-lead backbones; "
                  f"backbone params = {total_bb}. MBC head (Linear {feat_dim}->"
                  f"{configs.num_class}) freshly initialised.")

    def forward(self, x):
        # x: (B, seq_len, 12) -> select 8 leads -> (B, 8, seq_len)
        x = x[:, :, self.lead_indices].transpose(1, 2).float()

        # resample each lead to 2048 samples (paper uses scipy.signal.resample to 2^11)
        if x.shape[2] != self.seq_len:
            x = F.interpolate(x, size=self.seq_len, mode='linear', align_corners=False)

        # per-sample global z-score normalisation (paper Eq. 17)
        mean = x.mean(dim=(1, 2), keepdim=True)
        std = x.std(dim=(1, 2), keepdim=True)
        x = (x - mean) / (std + 1e-6)

        # per-lead encoders -> MBC concat
        feats = []
        for i in range(self.num_leads):
            fi = self.encoders[i](x[:, [i], :])      # (B, 64, 1)
            feats.append(fi.view(fi.shape[0], -1))   # (B, 64)
        feat = torch.cat(feats, dim=1)               # (B, 512)
        return self.fc(feat)