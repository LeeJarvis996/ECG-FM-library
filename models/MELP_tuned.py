"""
MELP ECG encoder fine-tuning wrapper.

Paper : "From Token to Rhythm: A Multi-Scale Approach for ECG-Language
        Pretraining"
Code  : https://github.com/HKU-MedAI/MELP

MELP is an ECG-language model, but this benchmark only uses the ECG branch.
The implementation below mirrors the official MELP ECG path without requiring
the official `melp` Python package to be installed. It still uses the same
fairseq-signals Wav2Vec2/CMSC backbone family that the original ECGFM encoder
is built from.
"""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Pretrained_Alignment import resampling, reshape_ecg


def _get_wav2vec2_cmsc_classes():
    try:
        from fairseq_signals_backbone.models.wav2vec2.wav2vec2_cmsc import (
            Wav2Vec2CMSCConfig,
            Wav2Vec2CMSCModel,
        )

        return Wav2Vec2CMSCConfig, Wav2Vec2CMSCModel
    except Exception:
        pass

    try:
        from fairseq_signals.models.wav2vec2.wav2vec2_cmsc import (
            Wav2Vec2CMSCConfig,
            Wav2Vec2CMSCModel,
        )

        return Wav2Vec2CMSCConfig, Wav2Vec2CMSCModel
    except Exception as exc:
        raise ImportError(
            "MELP_tuned no longer requires the official MELP package, but it "
            "does require a fairseq-signals Wav2Vec2CMSC implementation. Add "
            "`fairseq_signals_backbone` or `fairseq_signals` to PYTHONPATH."
        ) from exc


class AttentionalPooler(nn.Module):
    def __init__(self, d_model, context_dim, n_head=8, n_queries=13):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_queries, d_model))
        self.attn = nn.MultiheadAttention(
            d_model,
            n_head,
            kdim=context_dim,
            vdim=context_dim,
            batch_first=True,
        )
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_k = nn.LayerNorm(context_dim)

    def forward(self, x):
        batch_size = x.shape[0]
        x = self.ln_k(x)
        query = self.ln_q(self.query)
        query = query.unsqueeze(0).expand(batch_size, -1, -1)
        return self.attn(query, x, x, need_weights=False)[0]


class MELPECGEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        Wav2Vec2CMSCConfig, Wav2Vec2CMSCModel = _get_wav2vec2_cmsc_classes()

        cfg = Wav2Vec2CMSCConfig(
            apply_mask=True,
            mask_prob=0.65,
            quantize_targets=True,
            final_dim=256,
            dropout_input=0.1,
            dropout_features=0.1,
            feature_grad_mult=0.1,
            encoder_embed_dim=768,
            encoder_attention_heads=12,
            in_d=12,
            encoder_layers=8,
            encoder_ffn_embed_dim=3072,
        )
        self.ecg_encoder = Wav2Vec2CMSCModel(cfg)
        self.attn_pool_contrast = AttentionalPooler(
            d_model=256,
            context_dim=768,
            n_head=8,
            n_queries=13,
        )
        self.ln_contrast = nn.LayerNorm(256)

    def ext_ecg_emb(self, ecg, normalize=False):
        ecg_out = self.ecg_encoder(source=ecg.float(), mask=False, features_only=True)
        features = ecg_out["x"].float()
        pooled = self.attn_pool_contrast(features)
        pooled = self.ln_contrast(pooled)
        pooled = torch.mean(pooled, dim=1)
        if normalize:
            pooled = F.normalize(pooled, p=2, dim=-1)
        return pooled


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate
        self.num_class = configs.num_class
        self.target_rate = 500
        self.target_len = 5000
        self.embedding_dim = 256
        self.backbone = MELPECGEncoder()

        if configs.random_initialization:
            print("[MELP] random_initialization=True -> de novo full fine-tuning.")
        else:
            self._load_pretrained(configs.pretrained_model_path)
            print("[MELP] pretrained ECG encoder loaded -> full fine-tuning.")

        self.classifier = nn.Linear(self.embedding_dim, self.num_class)

    def _load_pretrained(self, ckpt_path):
        try:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(ckpt_path, map_location="cpu")

        state_dict = checkpoint.get("state_dict", checkpoint)
        remapped = OrderedDict()
        prefixes = (
            "model.ecg_encoder.",
            "module.ecg_encoder.",
            "ecg_encoder.",
            "model.",
            "module.",
        )
        for key, value in state_dict.items():
            new_key = key
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    break

            if new_key.startswith(("lm_model.", "text_decoder.", "sent_proj.", "proj_t.", "tokenizer.")):
                continue
            if new_key.startswith("proj_contrast"):
                continue
            if new_key.startswith(("ecg_encoder.", "attn_pool_contrast.", "ln_contrast.")):
                remapped[new_key] = value

        query = remapped.get("attn_pool_contrast.query", None)
        if query is not None and query.shape != self.backbone.attn_pool_contrast.query.shape:
            self.backbone.attn_pool_contrast = AttentionalPooler(
                d_model=query.shape[1],
                context_dim=768,
                n_head=8,
                n_queries=query.shape[0],
            )
            print(f"[MELP] adapted attentional pooling queries to {query.shape[0]}.")

        current_state = self.backbone.state_dict()
        compatible = OrderedDict()
        skipped = []
        for key, value in remapped.items():
            if key in current_state and current_state[key].shape == value.shape:
                compatible[key] = value
            else:
                expected = tuple(current_state[key].shape) if key in current_state else None
                skipped.append((key, tuple(value.shape), expected))

        if skipped:
            print(f"[MELP] skipped {len(skipped)} incompatible ECG checkpoint tensors.")
        missing, unexpected = self.backbone.load_state_dict(compatible, strict=False)
        print(
            "[MELP] ECG-only checkpoint load: "
            f"loaded={len(compatible)}, missing={len(missing)}, unexpected={len(unexpected)}"
        )

    def _normalize_ecg(self, x):
        # Official downstream code uses min-max normalization after resampling.
        x_min = x.amin(dim=(-2, -1), keepdim=True)
        x_max = x.amax(dim=(-2, -1), keepdim=True)
        return (x - x_min) / (x_max - x_min + 1e-8)

    def _align_input(self, x):
        # benchmark dataloader shape: (batch, seq_len, 12)
        x = x.transpose(1, 2)
        if self.ecg_sample_rate != self.target_rate:
            x = resampling(
                x,
                sample_rate=self.ecg_sample_rate,
                target_sample_rate=self.target_rate,
            )
        if x.shape[-1] != self.target_len:
            x = reshape_ecg(x.shape[-1], self.target_len, x)

        # Input data: DI,DII,DIII,AVR,AVL,AVF,V1,V2,V3,V4,V5,V6.
        # MELP follows MIMIC/ECG-FM order: I,II,III,aVR,aVF,aVL,V1-V6.
        x = x[:, [0, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11], :]
        return self._normalize_ecg(x.float())

    def _extract_embedding(self, ecg):
        emb = self.backbone.ext_ecg_emb(ecg)
        if isinstance(emb, (tuple, list)):
            emb = emb[0]
        if isinstance(emb, dict):
            for key in ("ecg_emb", "ecg_latent", "features", "x"):
                if key in emb:
                    emb = emb[key]
                    break
        if emb.dim() > 2:
            emb = emb.reshape(emb.size(0), -1)
        return emb

    def forward(self, x):
        ecg = self._align_input(x)
        emb = self._extract_embedding(ecg)
        return self.classifier(emb)
