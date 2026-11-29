"""
SuPreME ECG encoder fine-tuning wrapper.

Paper : "SuPreME: A Supervised Pre-training Framework for Multimodal ECG
        Representation Learning"
Code  : https://github.com/mingscai/SuPreME

SuPreME is pretrained with ECG signals and clinical text reports. For this
benchmark we use only the ECG encoder branch and fine-tune it end-to-end with a
fresh multilabel classification head.
"""

import torch
import torch.nn as nn
from einops import rearrange
from einops.layers.torch import Rearrange

from layers.Pretrained_Alignment import resampling, reshape_ecg


class DropPath(nn.Module):
    def __init__(self, drop_prob: float, scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and self.scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, drop_out_rate=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop_out_rate),
            nn.Linear(hidden_dim, output_dim),
            nn.Dropout(drop_out_rate),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        heads=8,
        dim_head=64,
        qkv_bias=True,
        drop_out_rate=0.0,
        attn_drop_out_rate=0.0,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == input_dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(attn_drop_out_rate)
        self.to_qkv = nn.Linear(input_dim, inner_dim * 3, bias=qkv_bias)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, output_dim), nn.Dropout(drop_out_rate))
            if project_out
            else nn.Identity()
        )

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)
        attn = (q @ k.transpose(-1, -2)) * self.scale
        attn = self.attend(attn)
        attn = self.dropout(attn)
        out = attn @ v
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        heads=8,
        dim_head=32,
        qkv_bias=True,
        drop_out_rate=0.0,
        attn_drop_out_rate=0.0,
        drop_path_rate=0.0,
    ):
        super().__init__()
        self.attn = PreNorm(
            dim=input_dim,
            fn=Attention(
                input_dim=input_dim,
                output_dim=output_dim,
                heads=heads,
                dim_head=dim_head,
                qkv_bias=qkv_bias,
                drop_out_rate=drop_out_rate,
                attn_drop_out_rate=attn_drop_out_rate,
            ),
        )
        self.droppath1 = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()
        self.ff = PreNorm(
            dim=output_dim,
            fn=FeedForward(
                input_dim=output_dim,
                output_dim=output_dim,
                hidden_dim=hidden_dim,
                drop_out_rate=drop_out_rate,
            ),
        )
        self.droppath2 = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x):
        x = self.droppath1(self.attn(x)) + x
        x = self.droppath2(self.ff(x)) + x
        return x


class ViT1D(nn.Module):
    def __init__(
        self,
        num_leads=12,
        seq_len=5000,
        patch_size=125,
        width=192,
        depth=12,
        mlp_dim=768,
        heads=3,
        dim_head=64,
        qkv_bias=True,
        drop_out_rate=0.0,
        attn_drop_out_rate=0.0,
        drop_path_rate=0.0,
    ):
        super().__init__()
        assert seq_len % patch_size == 0, "seq_len must be divisible by patch_size."
        self.num_leads = num_leads
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.width = width
        self.depth = depth

        self.to_patch_embedding = nn.Sequential(
            Rearrange("b c (n p) -> b n (p c)", p=patch_size),
            nn.LayerNorm(patch_size),
            nn.Linear(patch_size, width),
            nn.LayerNorm(width),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches, width))
        self.lead_embeddings = nn.ParameterList(
            nn.Parameter(torch.randn(width)) for _ in range(num_leads)
        )
        self.dropout = nn.Dropout(drop_out_rate)

        drop_path_rates = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        for i in range(depth):
            self.add_module(
                f"block{i}",
                TransformerBlock(
                    input_dim=width,
                    output_dim=width,
                    hidden_dim=mlp_dim,
                    heads=heads,
                    dim_head=dim_head,
                    qkv_bias=qkv_bias,
                    drop_out_rate=drop_out_rate,
                    attn_drop_out_rate=attn_drop_out_rate,
                    drop_path_rate=drop_path_rates[i],
                ),
            )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Identity()

    def forward_encoding(self, series):
        if series.shape[-1] % self.patch_size != 0:
            raise ValueError(
                f"SuPreME ViT requires input length divisible by patch_size={self.patch_size}; "
                f"got length={series.shape[-1]}. Resampling is applied, but no reshape/padding "
                "is performed by this wrapper."
            )

        n_patches = series.shape[-1] // self.patch_size
        if n_patches != self.pos_embedding.shape[1]:
            raise ValueError(
                f"SuPreME checkpoint expects {self.pos_embedding.shape[1]} patches "
                f"({self.pos_embedding.shape[1] * self.patch_size} samples), "
                f"but got {n_patches} patches ({series.shape[-1]} samples)."
            )

        all_leads = []
        for i in range(series.shape[1]):
            x_lead = self.to_patch_embedding(series[:, i:i + 1, :])
            lead_embedding = self.lead_embeddings[i].unsqueeze(0)
            lead_embedding = lead_embedding.expand(x_lead.shape[0], x_lead.shape[1], -1)
            x_lead = x_lead + lead_embedding + self.pos_embedding
            all_leads.append(x_lead.unsqueeze(1))

        x = torch.cat(all_leads, dim=1)
        x = torch.cat([x[:, i] for i in range(x.size(1))], dim=1)
        for i in range(self.depth):
            x = getattr(self, f"block{i}")(x)
        return self.norm(x)

    def forward(self, series):
        return self.head(self.forward_encoding(series))


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate
        self.num_class = configs.num_class
        self.target_rate = 500
        self.patch_size = 125
        self.pretrained_seq_len = 5000
        self.proj_out = 256

        self.ecg_encoder = ViT1D(
            num_leads=12,
            seq_len=self.pretrained_seq_len,
            patch_size=self.patch_size,
            width=192,
            depth=12,
            heads=3,
            mlp_dim=768,
        )
        self.proj_e = nn.Sequential(
            nn.Linear(192, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.proj_out),
        )
        self.classifier = nn.Linear(self.proj_out, self.num_class)

        if configs.random_initialization:
            print("[SuPreME] random_initialization=True -> de novo full fine-tuning.")
        else:
            self._load_pretrained(configs.pretrained_model_path)
            print("[SuPreME] pretrained ViT ECG encoder loaded -> full fine-tuning.")

    def _load_pretrained(self, path):
        ckpt = torch.load(path, map_location="cpu")
        state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        filtered = {}
        for key, value in state_dict.items():
            key = key.replace("module.", "")
            if key.startswith("ecg_encoder.") or key.startswith("proj_e."):
                filtered[key] = value
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        missing = [k for k in missing if not k.startswith("classifier.")]
        print(
            f"[SuPreME] loaded ECG branch weights "
            f"(missing={len(missing)}, unexpected={len(unexpected)})."
        )
        if missing:
            print(f"[SuPreME] missing keys: {missing[:8]}{' ...' if len(missing) > 8 else ''}")
        if unexpected:
            print(f"[SuPreME] unexpected keys: {unexpected[:8]}{' ...' if len(unexpected) > 8 else ''}")

    def _align_input(self, x):
        # benchmark dataloader shape: (batch, seq_len, 12)
        x = x.transpose(1, 2)
        if self.ecg_sample_rate != self.target_rate:
            x = resampling(
                x,
                sample_rate=self.ecg_sample_rate,
                target_sample_rate=self.target_rate,
            )
        if x.shape[-1] != self.pretrained_seq_len:
            x = reshape_ecg(x.shape[-1], self.pretrained_seq_len, x)
        return x.float()

    def forward(self, x):
        x = self._align_input(x)
        x = self.ecg_encoder(x)
        x = self.proj_e(x)
        x = x.mean(dim=1)
        return self.classifier(x)
