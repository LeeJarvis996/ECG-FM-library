"""
ECG-JEPA downstream fine-tuning wrapper.

Paper : "ECG-JEPA: Learning General Representation of 12-Lead Electrocardiogram
        With a Joint-Embedding Predictive Architecture"
Code  : https://github.com/sehunfromdaegu/ECG_JEPA
Weights expected here: ECG-JEPA multi-block masking checkpoint.

Original setup used by the pretrained encoder:
  - 8 leads: I, II, V1, V2, V3, V4, V5, V6
  - 250 Hz, 10 seconds = 2500 samples
  - encoder_embed_dim=768, depth=12, num_heads=16

The official downstream fine-tuning path wraps encoder.representation(x) with a
linear classifier and optimizes all parameters. This wrapper follows that by
default. Set configs.ecg_jepa_freeze_encoder=True externally if a linear-probe
style run is desired later.
"""

import math

import numpy as np
import torch
import torch.nn as nn

from layers.Pretrained_Alignment import resampling, reshape_ecg

try:
    from timm.layers import DropPath
except ImportError:
    from timm.models.layers import DropPath


# Standard 12-lead input order:
# I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
# ECG-JEPA uses I, II, V1-V6, in that order.
_DEFAULT_8LEAD_IDX = [0, 1, 6, 7, 8, 9, 10, 11]


def _get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def _get_2d_sincos_pos_embed(embed_dim, grid_size_h, grid_size_w):
    assert embed_dim % 2 == 0
    grid_h = np.arange(grid_size_h, dtype=float)
    grid_w = np.arange(grid_size_w, dtype=float)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size_h, grid_size_w])
    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def _trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attention_mask):
        bsz, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            bsz, tokens, 3, self.num_heads, channels // self.num_heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if attention_mask is not None:
            attn = attn.masked_fill(attention_mask == 0, float("-inf"))
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(bsz, tokens, channels)
        x = self.proj(x)
        return self.proj_drop(x)


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

    def forward(self, x, attention_mask=None):
        x = x + self.drop_path(self.attn(self.norm1(x), attention_mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class EncoderBlock(nn.Module):
    def __init__(
        self,
        embed_dim=768,
        depth=12,
        num_heads=16,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate,
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

    def forward(self, x, pos, attention_mask=None):
        for block in self.blocks:
            x = block(x + pos, attention_mask)
        return x


class MaskTransformer(nn.Module):
    def __init__(
        self,
        embed_dim=768,
        depth=12,
        num_heads=16,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        pos_type="sincos",
        c=8,
        p=50,
        t=50,
        leads=None,
    ):
        super().__init__()
        self.init_std = init_std
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.encoder_blocks = EncoderBlock(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=dpr,
            norm_layer=norm_layer,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.c = c
        self.p = p
        self.t = t
        self.embed_dim = embed_dim
        self.W_P = nn.Linear(t, embed_dim)
        self.leads = leads if leads is not None else list(range(c))

        if pos_type == "learnable":
            pos_embed = torch.empty((c * p, embed_dim))
            nn.init.uniform_(pos_embed, -0.02, 0.02)
            self.pos_embed = nn.Parameter(pos_embed, requires_grad=True)
        elif pos_type == "sincos":
            self.pos_embed = nn.Parameter(torch.zeros(c * p, embed_dim), requires_grad=False)
            pos_embed = _get_2d_sincos_pos_embed(embed_dim, c, p)
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())
        else:
            raise ValueError(f"Unsupported pos_type: {pos_type}")

        self.apply(self._init_weights)
        self.fix_init_weight()

    def fix_init_weight(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.encoder_blocks.blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            _trunc_normal_(module.weight, std=self.init_std)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def _cross_attention_mask(self):
        size = self.c * self.p
        row_mask = torch.zeros((size, size))
        for idx in range(self.c):
            row_mask[idx * self.p : (idx + 1) * self.p, idx * self.p : (idx + 1) * self.p] = 1

        col_mask = torch.zeros((size, size))
        for idx in range(self.p):
            col_mask[idx::self.p, idx::self.p] = 1

        return (row_mask + col_mask).clamp(max=1)

    def restrict_leads(self, vec, kind="vector"):
        assert vec.size(0) == self.p * self.c
        assert vec.dim() == 2
        assert kind in ["vector", "matrix"]

        if kind == "vector":
            vec = vec.reshape(self.c, self.p, -1)
            return vec[self.leads].reshape(-1, vec.size(-1))

        assert vec.size(1) == self.c * self.p
        vec = vec.reshape(self.c, self.p, self.c, self.p)
        vec = vec[self.leads][:, :, self.leads]
        return vec.reshape(len(self.leads) * self.p, len(self.leads) * self.p)

    def representation(self, x):
        assert x.dim() == 3, f"Input should be 3D, got {x.dim()}D"
        assert x.shape[1] == len(self.leads), "lead error"
        assert x.shape[2] == 2500, f"Expected 2500 samples, got {x.shape[2]}"

        pos_embed = self.pos_embed
        attention_mask = self._cross_attention_mask().to(x.device)

        if len(self.leads) < self.c:
            pos_embed = self.restrict_leads(pos_embed, kind="vector")
            attention_mask = self.restrict_leads(attention_mask, kind="matrix")

        bsz, _, _ = x.shape
        x = x.reshape(bsz, -1, 50)
        x = self.W_P(x)
        x = self.encoder_blocks(x, pos_embed, attention_mask)
        x = self.norm(x)
        return torch.mean(x, dim=1)


class FinetuningClassifier(nn.Module):
    def __init__(self, encoder, encoder_dim, num_labels, apply_bn=False):
        super().__init__()
        self.encoder = encoder
        self.apply_bn = apply_bn
        self.bn = nn.BatchNorm1d(encoder_dim, affine=False, eps=1e-6)
        self.fc = nn.Linear(encoder_dim, num_labels)

    def forward(self, x):
        x = self.encoder.representation(x)
        if self.apply_bn:
            x = self.bn(x)
        return self.fc(x)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.ecg_sample_rate = configs.ecg_sample_rate
        self.num_class = configs.num_class

        self.target_rate = getattr(configs, "ecg_jepa_target_rate", 250)
        self.target_len = getattr(configs, "ecg_jepa_input_len", 2500)
        self.lead_idx = getattr(configs, "ecg_jepa_lead_idx", _DEFAULT_8LEAD_IDX)
        self.freeze_encoder = getattr(configs, "ecg_jepa_freeze_encoder", False)

        self.encoder = MaskTransformer(
            embed_dim=768,
            depth=12,
            num_heads=16,
            mlp_ratio=4.0,
            qkv_bias=False,
            pos_type="sincos",
            c=8,
            p=50,
            t=50,
            leads=list(range(8)),
        )
        self.classifier = FinetuningClassifier(self.encoder, encoder_dim=768, num_labels=self.num_class)

        if not configs.random_initialization:
            self._load_pretrained(configs.pretrained_model_path)
        else:
            print("[ECG-JEPA] random_initialization=True -> de novo training.")

        if self.freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            print("[ECG-JEPA] encoder frozen; training classifier head only.")
        else:
            print("[ECG-JEPA] full fine-tuning: encoder + classifier head are trainable.")

    def _load_pretrained(self, path):
        print(f"[ECG-JEPA] loading pretrained encoder from {path} ...")
        ckpt = torch.load(path, map_location="cpu")
        state_dict = ckpt
        for key in ("encoder", "state_dict", "model", "model_state_dict"):
            if isinstance(ckpt, dict) and key in ckpt:
                state_dict = ckpt[key]
                break

        cleaned = {}
        encoder_keys = set(self.encoder.state_dict().keys())
        for key, value in state_dict.items():
            new_key = key.replace("module.", "")
            if new_key.startswith("encoder."):
                new_key = new_key[len("encoder.") :]
            if new_key in encoder_keys:
                cleaned[new_key] = value

        if not cleaned:
            cleaned = {key.replace("module.", ""): value for key, value in state_dict.items()}

        missing, unexpected = self.encoder.load_state_dict(cleaned, strict=False)
        print(
            f"[ECG-JEPA] loaded encoder weights "
            f"(missing={len(missing)}, unexpected={len(unexpected)})."
        )
        if missing:
            print(f"[ECG-JEPA] missing keys: {missing[:8]}{' ...' if len(missing) > 8 else ''}")
        if unexpected:
            print(f"[ECG-JEPA] unexpected keys: {unexpected[:8]}{' ...' if len(unexpected) > 8 else ''}")

    def forward(self, x):
        # Input from the benchmark loader: (B, seq_len, 12)
        x = x.transpose(1, 2)
        x = x[:, self.lead_idx, :]
        if self.ecg_sample_rate != self.target_rate:
            x = resampling(x, sample_rate=self.ecg_sample_rate, target_sample_rate=self.target_rate)
        if x.shape[-1] != self.target_len:
            x = reshape_ecg(x.shape[-1], self.target_len, x)
        x = x.float()
        return self.classifier(x)
