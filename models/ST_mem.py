"""
ST-MEM - Spatio-Temporal Masked Electrocardiogram Modeling (Na et al., ICLR 2024)

Reference
- Paper : Na, Park, Tae, Joo. "Guiding Masked Representation Learning to Capture
          Spatio-Temporal Relationship of Electrocardiogram." ICLR 2024.
          https://arxiv.org/abs/2402.09450
- Code   : https://github.com/bakqui/ST-MEM
           (downstream encoder: models/encoder/st_mem_vit.py + models/encoder/vit.py)

Architecture (downstream = ST_MEM_ViT, the MAE decoder is discarded)
--------------------------------------------------------------------
A ViT operating on *spatio-temporal* patches: each lead is patchified independently,
[SEP] tokens are inserted before/after each lead's patch sequence, learnable per-lead
embeddings are added, all (leads x patches) tokens go through a shared ViT encoder, the
SEP tokens are dropped, the remaining tokens are mean-pooled over (leads, patches),
LayerNorm'd, and passed to a linear classification head.

  seq_len = 2250, patch_size = 75  -> 30 temporal patches per lead (input is 250 Hz, ~9 s)
  ViT-B   : width 768, depth 12, heads 12, mlp_dim 3072   (released model)
  ViT-S   : width 384, depth 12, heads 6,  mlp_dim 1536   (auto-selected if the checkpoint
                                                            has width 384)

Checkpoint
----------
The released encoder weights (Google Drive `encoder.pth`) store the ST_MEM_ViT state dict
under ``checkpoint['model']`` (no classification head). We build the encoder, load those
weights (strict=False), and initialise a fresh ``head`` = Linear(width, num_class). The
architecture width/heads are auto-detected from the checkpoint so ViT-S / ViT-B both load
without code changes.

External dependency: einops (already used by the other ViT models in this repo).
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from layers.Pretrained_Alignment import resampling


# ----------------------------------------------------------------------------- #
#  ViT building blocks (vendored from ST-MEM/models/encoder/vit.py)              #
# ----------------------------------------------------------------------------- #
class DropPath(nn.Module):
    def __init__(self, drop_prob, scale_by_keep=True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        if self.drop_prob <= 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and self.scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, drop_out_rate=0.):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                 nn.GELU(),
                                 nn.Dropout(drop_out_rate),
                                 nn.Linear(hidden_dim, output_dim),
                                 nn.Dropout(drop_out_rate))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, input_dim, output_dim, heads=8, dim_head=64, qkv_bias=True,
                 drop_out_rate=0., attn_drop_out_rate=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == input_dim)
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(attn_drop_out_rate)
        self.to_qkv = nn.Linear(input_dim, inner_dim * 3, bias=qkv_bias)
        if project_out:
            self.to_out = nn.Sequential(nn.Linear(inner_dim, output_dim), nn.Dropout(drop_out_rate))
        else:
            self.to_out = nn.Identity()

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, heads=8, dim_head=32, qkv_bias=True,
                 drop_out_rate=0., attn_drop_out_rate=0., drop_path_rate=0.):
        super().__init__()
        attn = Attention(input_dim, output_dim, heads, dim_head, qkv_bias,
                         drop_out_rate, attn_drop_out_rate)
        self.attn = PreNorm(input_dim, attn)
        self.droppath1 = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()
        ff = FeedForward(output_dim, output_dim, hidden_dim, drop_out_rate)
        self.ff = PreNorm(output_dim, ff)
        self.droppath2 = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x):
        x = self.droppath1(self.attn(x)) + x
        x = self.droppath2(self.ff(x)) + x
        return x


# ----------------------------------------------------------------------------- #
#  ST_MEM_ViT encoder (vendored from ST-MEM/models/encoder/st_mem_vit.py)        #
# ----------------------------------------------------------------------------- #
class ST_MEM_ViT(nn.Module):
    def __init__(self, seq_len, patch_size, num_leads, num_classes=None,
                 width=768, depth=12, mlp_dim=3072, heads=12, dim_head=64, qkv_bias=True,
                 drop_out_rate=0., attn_drop_out_rate=0., drop_path_rate=0.):
        super().__init__()
        assert seq_len % patch_size == 0, 'seq_len must be divisible by patch_size.'
        self.width = width
        self.depth = depth

        num_patches = seq_len // patch_size
        patch_dim = patch_size
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (n p) -> b c n p', p=patch_size),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, width),
            nn.LayerNorm(width))

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 2, width))
        self.sep_embedding = nn.Parameter(torch.randn(width))
        self.lead_embeddings = nn.ParameterList(nn.Parameter(torch.randn(width))
                                                for _ in range(num_leads))

        drop_path_rate_list = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        for i in range(depth):
            self.add_module(f'block{i}', TransformerBlock(
                input_dim=width, output_dim=width, hidden_dim=mlp_dim, heads=heads,
                dim_head=dim_head, qkv_bias=qkv_bias, drop_out_rate=drop_out_rate,
                attn_drop_out_rate=attn_drop_out_rate, drop_path_rate=drop_path_rate_list[i]))
        self.dropout = nn.Dropout(drop_out_rate)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Identity() if num_classes is None else nn.Linear(width, num_classes)

    def reset_head(self, num_classes=None):
        del self.head
        self.head = nn.Identity() if num_classes is None else nn.Linear(self.width, num_classes)

    def forward_encoding(self, series):
        num_leads = series.shape[1]
        if num_leads > len(self.lead_embeddings):
            raise ValueError(f'Number of leads ({num_leads}) exceeds lead embeddings')

        x = self.to_patch_embedding(series)
        b, _, n, _ = x.shape
        x = x + self.pos_embedding[:, 1:n + 1, :].unsqueeze(1)

        sep_embedding = self.sep_embedding[None, None, None, :]
        left_sep = sep_embedding.expand(b, num_leads, -1, -1) + self.pos_embedding[:, :1, :].unsqueeze(1)
        right_sep = sep_embedding.expand(b, num_leads, -1, -1) + self.pos_embedding[:, -1:, :].unsqueeze(1)
        x = torch.cat([left_sep, x, right_sep], dim=2)
        lead_embeddings = torch.stack([le for le in self.lead_embeddings]).unsqueeze(0)
        lead_embeddings = lead_embeddings.unsqueeze(2).expand(b, -1, n + 2, -1)
        x = x + lead_embeddings
        x = rearrange(x, 'b c n p -> b (c n) p')

        x = self.dropout(x)
        for i in range(self.depth):
            x = getattr(self, f'block{i}')(x)

        x = rearrange(x, 'b (c n) p -> b c n p', c=num_leads)
        x = x[:, :, 1:-1, :]                 # drop SEP tokens
        x = torch.mean(x, dim=(1, 2))        # mean-pool over leads & patches
        return self.norm(x)

    def forward(self, series):
        return self.head(self.forward_encoding(series))


# ----------------------------------------------------------------------------- #
#  Benchmark wrapper                                                            #
# ----------------------------------------------------------------------------- #
# width -> (heads, mlp_dim) for the two released sizes.
_WIDTH_TO_CFG = {384: (6, 1536), 768: (12, 3072)}


def _peek_checkpoint(path):
    """Return the encoder state_dict and inferred (width, depth) from the checkpoint."""
    ckpt = torch.load(path, map_location='cpu')
    sd = ckpt.get('model', ckpt) if isinstance(ckpt, dict) else ckpt
    width = sd['pos_embedding'].shape[-1] if 'pos_embedding' in sd else 768
    depth = 1 + max([int(k.split('.')[0].replace('block', ''))
                     for k in sd.keys() if k.startswith('block')] + [11])
    return sd, width, depth


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate
        self.target_sample_rate = 250          # ST-MEM resamples everything to 250 Hz
        self.seq_len = 2250                     # 30 patches x patch_size 75
        self.patch_size = 75
        self.num_leads = 12

        path = getattr(configs, 'pretrained_model_path', '') or ''

        # Decide architecture: auto-detect width/depth from the checkpoint (ViT-S vs ViT-B);
        # default to ViT-B when initialising from scratch.
        if not configs.random_initialization and os.path.isfile(path):
            sd, width, depth = _peek_checkpoint(path)
        else:
            sd, width, depth = None, 768, 12
        heads, mlp_dim = _WIDTH_TO_CFG.get(width, (12, 3072))

        self.encoder = ST_MEM_ViT(
            seq_len=self.seq_len, patch_size=self.patch_size, num_leads=self.num_leads,
            num_classes=configs.num_class, width=width, depth=depth,
            mlp_dim=mlp_dim, heads=heads, dim_head=64, qkv_bias=True)

        if sd is not None:
            self.__initialize_weights(sd, path)

    def __initialize_weights(self, state_dict, path):
        print(f"Loading pretrained weights from {path} ...")
        # drop a pretrained head if its shape disagrees (we re-init for num_class)
        model_sd = self.encoder.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in state_dict and (k not in model_sd or state_dict[k].shape != model_sd[k].shape):
                del state_dict[k]

        msg = self.encoder.load_state_dict(state_dict, strict=False)

        total = sum(p.numel() for p in self.encoder.parameters())
        head = sum(p.numel() for p in self.encoder.head.parameters())
        loaded = total - head - sum(self.encoder.state_dict()[k].numel()
                                    for k in msg.missing_keys if k in self.encoder.state_dict()
                                    and not k.startswith('head'))
        print(f"Loaded encoder weights; missing keys: {list(msg.missing_keys)}; "
              f"unexpected keys: {list(msg.unexpected_keys)}")
        print(f"Load ratio (excluding fresh head): "
              f"{loaded / max(total - head, 1):.2%} ({loaded}/{total - head} parameters)")

    def forward(self, x):
        # x: (B, seq_len, 12) -> (B, 12, seq_len)
        x = x.transpose(1, 2).float()
        if self.ecg_sample_rate != self.target_sample_rate:
            x = resampling(x, sample_rate=self.ecg_sample_rate,
                           target_sample_rate=self.target_sample_rate)
        # ST-MEM uses a fixed 2250-sample (9 s @ 250 Hz) window; center-crop or zero-pad.
        L = x.shape[2]
        if L > self.seq_len:
            start = (L - self.seq_len) // 2
            x = x[:, :, start:start + self.seq_len]
        elif L < self.seq_len:
            x = F.pad(x, (0, self.seq_len - L))
        return self.encoder(x)