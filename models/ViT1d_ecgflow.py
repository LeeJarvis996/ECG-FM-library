"""
ECGFlow 1dViT — downstream fine-tuning wrapper.

Paper : "A Foundation Transformer Model with Self-Supervised Learning for
         ECG-Based Assessment of Cardiac and Coronary Function" (NEJM AI 2025)
Code   : https://github.com/4dm-labs/ecgflow
         (timm fork: https://github.com/4dm-labs/pytorch-image-models-ecgflow)
Weights: https://huggingface.co/4dm-labs/1dvit_base_patch50_5000.ssl_mimic
         (1dViT-B/50, SSL/MAE pretrained on MIMIC-IV-ECG, N=800,035)

The model is a vanilla timm VisionTransformer with a 1D patch embedding (1dViT):
patch_size=50, embed_dim=800, depth=12, heads=8, mlp_ratio=4, global_pool='avg',
input (8 leads, 5000 samples). We build it from MAINLINE timm + a vendored
PatchEmbed1D (no need for the timm fork), load the HF SSL encoder weights, attach
a fresh linear head, and fine-tune. forward(x) -> (B, num_class) logits, compatible
with the pipeline's BCEWithLogitsLoss.
"""

import torch
import torch.nn as nn
from functools import partial

from layers.Pretrained_Alignment import resampling, reshape_ecg



class PatchEmbed1D(nn.Module):
    """1D sequence -> patch embedding (Conv1d, kernel=stride=patch_size)."""
    def __init__(self, img_size=5000, patch_size=50, in_chans=8, embed_dim=800,
                 norm_layer=None, flatten=True, bias=True, **kwargs):
        super().__init__()
        self.patch_size = patch_size
        self.img_size = img_size
        self.grid_size = (img_size // patch_size) if img_size is not None else None
        self.num_patches = self.grid_size
        self.flatten = flatten
        self.proj = nn.Conv1d(in_chans, embed_dim,
                              kernel_size=patch_size, stride=patch_size, bias=bias)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        B, C, L = x.shape
        if self.img_size is not None:
            assert L == self.img_size, \
                f"Input length ({L}) doesn't match model ({self.img_size})."
        x = self.proj(x)                       # (B, embed_dim, num_patches)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)   # NCL -> NLC
        x = self.norm(x)
        return x


# Standard 12-lead order: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
# ECGFlow uses 8 leads = 2 bipolar (I, II) + 6 precordial (V1-V6)
_DEFAULT_8LEAD_IDX = [0, 1, 6, 7, 8, 9, 10, 11]



class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.ecg_sample_rate = configs.ecg_sample_rate
        self.num_class = configs.num_class

        # 1dViT input spec (fixed by pretraining)
        self.target_rate = getattr(configs, "ecgflow_target_rate", 500)
        self.target_len = getattr(configs, "ecgflow_input_len", 5000)
        self.lead_idx = getattr(configs, "ecgflow_lead_idx", _DEFAULT_8LEAD_IDX)
        self.in_chans = len(self.lead_idx)
        # how many top transformer blocks to fine-tune (paper: 4); 0 disables freezing
        self.ft_top = getattr(configs, "ecgflow_ft_top", 4)

        # ---- build the 1dViT (mainline timm VisionTransformer + 1D patch embed) ----
        from timm.models.vision_transformer import VisionTransformer
        self.vit = VisionTransformer(
            img_size=self.target_len, patch_size=50, in_chans=self.in_chans,
            num_classes=self.num_class, embed_dim=800, depth=12, num_heads=8,
            mlp_ratio=4, qkv_bias=True, global_pool="avg",
            norm_layer=partial(nn.LayerNorm, eps=1e-6), embed_layer=PatchEmbed1D,
        )

        if not configs.random_initialization:
            self._load_pretrained(configs.pretrained_model_path)
            if self.ft_top > 0:
                self._freeze_to_top(self.ft_top)
        else:
            print("[ECGFlow-1dViT] random_initialization=True -> de novo training "
                  "(full model trainable; use peak lr 1e-3).")

    def _load_pretrained(self, path):
        print(f"[ECGFlow-1dViT] loading SSL-pretrained encoder from {path} ...")
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(path)
        else:
            ckpt = torch.load(path, map_location="cpu")
            sd = ckpt
            for k in ("model", "state_dict", "model_state_dict"):
                if isinstance(ckpt, dict) and k in ckpt:
                    sd = ckpt[k]; break
        # strip common prefixes
        sd = { k.replace("module.", "").replace("model.", ""): v for k, v in sd.items() }
        missing, unexpected = self.vit.load_state_dict(sd, strict=False)
        # head is expected to be missing (fresh) for an SSL/encoder-only checkpoint
        print(f"[ECGFlow-1dViT] loaded (missing={len(missing)}, unexpected={len(unexpected)}); "
              f"classifier head randomly initialized.")

    def _freeze_to_top(self, ft_top):
        # freeze everything, then unfreeze head + final norm + top `ft_top` blocks
        for p in self.vit.parameters():
            p.requires_grad = False
        trainable = []
        for name in ("head", "fc_norm", "norm", "head_drop"):
            mod = getattr(self.vit, name, None)
            if isinstance(mod, nn.Module):
                for p in mod.parameters():
                    p.requires_grad = True
                trainable.append(name)
        n_blocks = len(self.vit.blocks)
        assert ft_top < n_blocks, f"ft_top({ft_top}) must be < depth({n_blocks})"
        for j in range(ft_top):
            for p in self.vit.blocks[n_blocks - 1 - j].parameters():
                p.requires_grad = True
        print(f"[ECGFlow-1dViT] partial fine-tune: trainable = top {ft_top} blocks "
              f"+ {trainable} (bottom {n_blocks - ft_top} blocks frozen).")

    def forward(self, x):
        # x: (B, seq_len, enc_in=12)
        x = x.transpose(1, 2)                              # (B, 12, L)
        x = x[:, self.lead_idx, :]                         # (B, 8, L) select I,II,V1-V6
        if self.ecg_sample_rate != self.target_rate:
            x = resampling(x, sample_rate=self.ecg_sample_rate,
                           target_sample_rate=self.target_rate)
        x = reshape_ecg(x.shape[-1], self.target_len, x).float()   # (B, 8, 5000)
        logits = self.vit(x)                               # (B, num_class)
        return logits