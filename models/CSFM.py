'''
Cardiac Sensing Foundation Model (CSFM)
Gu, X. et al. "Cardiac health assessment across scenarios and devices using a
multimodal foundation model pretrained on data from 1.7 million individuals."
Nature Machine Intelligence 8, 220-233 (2026). https://doi.org/10.1038/s42256-026-01180-5

Official repo: https://github.com/guxiao0822/Cardiac-Sensing-FM
(weights gated behind an Academic Access Agreement)

Three official scales share the same architecture class, differing only in
(dim, depth, heads, mlp_dim):
    Tiny : dim=768,  depth=6,  heads=8,  mlp_dim=1024   (~51M params)
    Base : dim=768,  depth=12, heads=12, mlp_dim=3072   (~117M params)
    Large: dim=1024, depth=16, heads=24, mlp_dim=4096   (~343M params)
All three share: signal_size=2500 (10s @ 250Hz), patch_size=25, channels=13
(12 ECG leads, indices 0-11, + PPG, index 12), dim_head=64, text_len=64,
vocab_size=30522 (BERT WordPiece), pool='cls'.
'''
import numpy as np
import torch
from torch import nn
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from layers.Pretrained_Alignment import resampling, reshape_ecg


# ──────────────────────────────────────────────────────────────────────
# Official architecture (copied from network/model.py, cls path only)
# ──────────────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x, mask=None):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if mask is not None:
            dots_mask = rearrange(mask, 'b i -> b 1 i 1') * rearrange(mask, 'b j -> b 1 1 j')
            mask_value = -torch.finfo(dots.dtype).max
            dots = dots.masked_fill(dots_mask, mask_value)

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                FeedForward(dim, mlp_dim, dropout=dropout)
            ]))

    def forward(self, x, mask=None):
        for attn, ff in self.layers:
            x = attn(x, mask=mask) + x
            x = ff(x) + x
        return self.norm(x)


class CSFM(nn.Module):
    def __init__(self, *, signal_size, patch_size, text_len, num_classes, dim, depth, heads,
                 mlp_dim, pool='cls', channels=13, dim_head=64, dropout=0., emb_dropout=0.,
                 vocab_size=30522):
        super().__init__()
        assert signal_size % patch_size == 0, 'Dimensions must be divisible by the patch size.'
        num_patches = signal_size // patch_size
        patch_dim = patch_size

        self.num_patches = num_patches
        self.num_text = text_len
        self.num_channels = channels
        self.encoder_dim = dim
        self.vocab_size = vocab_size

        assert pool in {'cls', 'mean'}

        # Kept as an nn.Sequential (indices 0-3) to exactly match the official
        # checkpoint's state_dict keys (ts_to_patch_embedding.1 / .2 / .3);
        self.ts_to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) -> b c h p1', p1=patch_size),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.text_to_embedding = nn.Sequential(
            nn.Embedding(vocab_size, dim),
            nn.LayerNorm(dim),
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.ts_channel_type_embedding = nn.Parameter(torch.randn(1, channels, dim))
        self.text_type_embedding = nn.Parameter(torch.randn(1, 1, dim))
        self.ts_pos_embedding = nn.Parameter(torch.randn(1, num_patches, dim))
        self.text_pos_embedding = nn.Parameter(torch.randn(1, text_len, dim))

        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()
        self.mlp_head = nn.Linear(dim, num_classes)

    def forward(self, ts, channel, mask=None):
        '''
        ts:      (B, C, L)     e.g. (B, 12, 2500)
        channel: 1-D array/tensor of channel indices into [0, num_channels)
        '''
        ts = self.ts_to_patch_embedding(ts)          # (B, C, N, dim)
        b, c, n, _ = ts.shape

        ts_channel_emb = repeat(self.ts_channel_type_embedding[:, channel], '1 c d -> b c n d', n=n, b=b)
        ts = ts + ts_channel_emb

        ts_position_emb = repeat(self.ts_pos_embedding, '1 n d -> b c n d', c=c, b=b)
        ts = ts + ts_position_emb

        ts = rearrange(ts, 'b c n d -> b (c n) d')

        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)
        x = torch.cat((cls_tokens, ts), dim=1)
        x = self.dropout(x)

        x = self.transformer(x, mask=mask)

        x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]
        x = self.to_latent(x)
        return self.mlp_head(x)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {
            'cls_token', 'ts_channel_type_embedding', 'text_type_embedding',
            'ts_pos_embedding', 'text_pos_embedding',
        }


# Shared architecture constants across all three CSFM scales
_CSFM_BASE_ARGS = dict(
    signal_size=2500,
    patch_size=25,
    channels=13,
    dim_head=64,
    dropout=0.1,
    emb_dropout=0.1,
    text_len=64,
    pool='cls',
    vocab_size=30522,
)

# variant -> (dim, depth, heads, mlp_dim)
_CSFM_VARIANTS = {
    'tiny':  dict(dim=768,  depth=6,  heads=8,  mlp_dim=1024),
    'base':  dict(dim=768,  depth=12, heads=12, mlp_dim=3072),
    'large': dict(dim=1024, depth=16, heads=24, mlp_dim=4096),
}


def _infer_variant_from_filename(path: str) -> str:
    p = path.lower()
    for name in _CSFM_VARIANTS:
        if name in p:
            return name
    return None


def CSFM_model(variant='Base', num_classes=1):
    variant = variant.lower()
    if variant not in _CSFM_VARIANTS:
        raise ValueError(f"Unknown CSFM variant '{variant}'. Use 'Tiny', 'Base', or 'Large'.")
    return CSFM(num_classes=num_classes, **_CSFM_BASE_ARGS, **_CSFM_VARIANTS[variant])


class Model(nn.Module):
    ECG_CHANNELS = list(range(12))  # 12-lead ECG occupies channel indices 0-11

    def __init__(self, configs):
        super().__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate
        self.signal_size = _CSFM_BASE_ARGS['signal_size']  # 2500 (10s @ 250Hz)
        self.channel_indices = np.array(self.ECG_CHANNELS)

        explicit_variant = getattr(configs, 'csfm_variant', None)
        variant = explicit_variant or _infer_variant_from_filename(configs.pretrained_model_path)
        if variant is None:
            print('[CSFM] Could not infer variant from checkpoint filename '
                  f'("{configs.pretrained_model_path}"); defaulting to "Base". '
                  'Filename must contain "tiny" / "base" / "large" (case-insensitive), '
                  'or set configs.csfm_variant explicitly.')
            variant = 'base'

        self.encoder = CSFM_model(variant, num_classes=configs.num_class)

        if configs.random_initialization:
            print(f'[CSFM] Randomly initialized CSFM-{variant.capitalize()}.')
        else:
            checkpoint = torch.load(configs.pretrained_model_path, map_location='cpu', weights_only=True)
            encoder_state_dict = {
                k.replace('encoder.', ''): v for k, v in checkpoint.items()
                if k.startswith('encoder.') and 'mlp_head' not in k
            }
            # some releases may not use an 'encoder.' prefix at all
            if not encoder_state_dict:
                encoder_state_dict = {k: v for k, v in checkpoint.items() if 'mlp_head' not in k}

            missing, unexpected = self.encoder.load_state_dict(encoder_state_dict, strict=False)
            print(f'[CSFM] Loaded pretrained CSFM-{variant.capitalize()} from {configs.pretrained_model_path}')
            if missing:
                print(f'[CSFM] Missing keys ({len(missing)}): {missing}')
            if unexpected:
                print(f'[CSFM] Unexpected keys ({len(unexpected)}): {unexpected}')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        x: (B, L, 12) -> logits: (B, num_class)
        '''
        x = x.transpose(1, 2)  # (B, 12, L)

        if self.ecg_sample_rate != 250:
            x = resampling(x, sample_rate=self.ecg_sample_rate, target_sample_rate=250)

        x = reshape_ecg(length=x.shape[-1], new_len=self.signal_size, input=x)

        # Official preprocessing z-normalizes each channel independently
        # (utils/preprocess.py) prior to patch embedding.
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        x = (x - mean) / (std + 1e-8)

        return self.encoder(x, self.channel_indices)