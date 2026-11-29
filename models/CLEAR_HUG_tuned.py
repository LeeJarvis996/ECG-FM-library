"""
CLEAR-HUG fine-tuning wrapper.

Paper : "Tracing the Heart's Pathways: ECG Representation Learning from a
        Cardiac Conduction Perspective"
Code  : https://github.com/Ashespt/CLEAR-HUG

The official model does not consume raw ECG directly. It first converts each
record to 100 Hz QRS tokens and then applies a CLEAR encoder plus the HUG
hierarchical lead-group head. This wrapper performs that tokenization inside
the model so the benchmark dataloader can keep returning raw ECG tensors.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import pack, repeat
from wfdb import processing

from layers.Pretrained_Alignment import resampling


class TransformerLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        attn_output, _ = self.self_attn(
            x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask
        )
        x = x + self.dropout1(attn_output)
        x = self.norm1(x)
        ff_output = self.ff(x)
        x = x + self.dropout2(ff_output)
        return self.norm2(x)


class MaskedTransformerEncoder(nn.Module):
    def __init__(self, depth=6, embed_dim=256, heads=8, mlp_dim=512, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerLayer(embed_dim, heads, mlp_dim, dropout) for _ in range(depth)]
        )
        self.heads = heads

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        if attn_mask is not None:
            attn_mask = attn_mask[:, None, :, :]
            attn_mask = attn_mask.repeat(1, self.heads, 1, 1)
            attn_mask = attn_mask.flatten(0, 1)
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        return x


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= "1.5.0" else 2
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=padding,
            padding_mode="circular",
            bias=False,
        )
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_in", nonlinearity="leaky_relu"
                )

    def forward(self, x):
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class SpatialEmbedding(nn.Module):
    def __init__(self, num_embeddings, embed_dim):
        super().__init__()
        self.embed = nn.Embedding(num_embeddings, embed_dim)

    def forward(self, x, in_chan_matrix):
        return x + self.embed(in_chan_matrix)


class TemporalEmbedding(nn.Module):
    def __init__(self, num_embeddings, embed_dim):
        super().__init__()
        self.embed = nn.Embedding(num_embeddings, embed_dim)

    def forward(self, x, time_index_matrix):
        return x + self.embed(time_index_matrix)


class SimpleExpert(nn.Module):
    def __init__(self, dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, output_dim))

    def forward(self, x):
        return self.net(x)


class HierarchicalMoE(nn.Module):
    def __init__(self, input_dim=768, output_dim=512):
        super().__init__()
        output_dim = input_dim
        self.level1_experts = nn.ModuleList(
            [SimpleExpert(input_dim, output_dim) for _ in range(3)]
        )
        self.level2_experts = nn.ModuleList(
            [SimpleExpert(output_dim, output_dim) for _ in range(3)]
        )
        self.level3_expert = SimpleExpert(output_dim, output_dim)

    def forward(self, x):
        group1 = torch.tensor([0, 1, 2], device=x.device)
        group2 = torch.tensor([3, 4, 5], device=x.device)
        group3 = torch.tensor([6, 7, 8, 9, 10, 11], device=x.device)
        l1_groups = [x.index_select(1, group1), x.index_select(1, group2), x.index_select(1, group3)]
        l1_outputs = [
            self.level1_experts[i](group).mean(dim=1)
            for i, group in enumerate(l1_groups)
        ]
        l2_input_pairs = [
            torch.stack([l1_outputs[0], l1_outputs[1]], dim=1),
            torch.stack([l1_outputs[1], l1_outputs[2]], dim=1),
            torch.stack([l1_outputs[0], l1_outputs[2]], dim=1),
        ]
        l2_outputs = [
            self.level2_experts[i](pair).mean(dim=1)
            for i, pair in enumerate(l2_input_pairs)
        ]
        l3_input = torch.stack(l2_outputs, dim=1)
        l3_output = self.level3_expert(l3_input).mean(dim=1)
        return l1_outputs + l2_outputs + [l3_output]


class ECGFM(nn.Module):
    def __init__(
        self,
        seq_len,
        time_window,
        depth,
        embed_dim,
        heads,
        mlp_dim,
        decoder_depth=4,
        decoder_num_heads=16,
        decoder_embed_dim=512,
        cls_token_num=12,
        norm_pix_loss=True,
        padding_mask=False,
        attn_mask=False,
        stage=2,
        mask_ratio=0.0,
        downstream=False,
        dropout=0.1,
        emb_dropout=0.1,
    ):
        super().__init__()
        self.padding_mask = padding_mask
        self.attn_mask = attn_mask
        self.time_window = time_window
        self.mask_ratio = mask_ratio
        self.downstream = downstream
        self.stage = stage
        self.token_embed = TokenEmbedding(c_in=time_window, d_model=embed_dim)
        self.cls_token_num = cls_token_num
        self.cls_token = nn.Parameter(torch.randn(self.cls_token_num, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len + cls_token_num, embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.randn(1, seq_len + cls_token_num, decoder_embed_dim)
        )
        self.spa_embed = SpatialEmbedding(num_embeddings=16, embed_dim=embed_dim)
        self.tem_embed = TemporalEmbedding(num_embeddings=16, embed_dim=embed_dim)
        self.dropout = nn.Dropout(emb_dropout)
        self.encoder_transformer = MaskedTransformerEncoder(
            embed_dim=embed_dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )
        self.decoder_transformer = MaskedTransformerEncoder(
            embed_dim=decoder_embed_dim,
            depth=decoder_depth,
            heads=decoder_num_heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        if stage == 2:
            self.moe = HierarchicalMoE(input_dim=embed_dim)
        self.norm_layer = nn.LayerNorm(embed_dim)
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, time_window, bias=True)
        self.norm_pix_loss = norm_pix_loss

    def random_masking_atten(self, x, mask_ratio):
        n, length, dim = x.shape
        num_tokens_plead = length // self.cls_token_num
        len_keep = int(length * (1 - mask_ratio))
        ids_shuffle = torch.arange(length, device=x.device).unsqueeze(0)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep].repeat((n, 1))
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, dim))

        mask = torch.ones([1, length], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        total_len = length + self.cls_token_num
        attn_mask = torch.zeros([1, total_len, total_len], device=x.device)
        attn_mask[:, :self.cls_token_num, :self.cls_token_num] = torch.eye(
            self.cls_token_num, device=x.device
        )
        cls_mask = torch.zeros([1, self.cls_token_num, length], device=x.device)
        cls_mask_r = torch.zeros([1, length, self.cls_token_num], device=x.device)
        for i in range(self.cls_token_num):
            start = num_tokens_plead * i
            end = num_tokens_plead * (i + 1)
            cls_mask[:, i, start:end] = 1
            cls_mask_r[:, start:end, i] = 1
        attn_mask[:, :self.cls_token_num, self.cls_token_num:] = cls_mask
        attn_mask[:, self.cls_token_num:, :self.cls_token_num] = cls_mask_r

        mask_idx_copy = torch.where(mask[0] == 1)[0]
        for l_src in range(length):
            mask_line = torch.zeros(length, device=x.device)
            if l_src in mask_idx_copy:
                mask_line[l_src % num_tokens_plead::num_tokens_plead] = 1
            else:
                mask_line[:] = 1
                mask_line[mask_idx_copy] = 0
            attn_mask[0, l_src + self.cls_token_num, self.cls_token_num:] = mask_line

        kept_lead_ids = ids_keep // num_tokens_plead
        kept_column_ids = ids_keep % num_tokens_plead
        cls_lead_ids = torch.arange(self.cls_token_num, device=x.device)
        same_lead = cls_lead_ids[None, :, None] == kept_lead_ids[:, None, :]
        same_column = kept_column_ids[:, :, None] == kept_column_ids[:, None, :]
        attn_mask_encoder = torch.ones(
            n,
            len_keep + self.cls_token_num,
            len_keep + self.cls_token_num,
            dtype=torch.bool,
            device=x.device,
        )
        attn_mask_encoder[:, :self.cls_token_num, self.cls_token_num:] = ~same_lead
        attn_mask_encoder[:, self.cls_token_num:, :self.cls_token_num] = ~same_lead.transpose(1, 2)
        attn_mask_encoder[:, self.cls_token_num:, self.cls_token_num:] = ~same_column
        return x_masked, ~attn_mask.to(torch.bool).repeat(n, 1, 1), mask.repeat((n, 1)), ids_restore.repeat((n, 1)), attn_mask_encoder

    def forward_feature(self, x, key_padding_mask=None, in_chan_matrix=None, in_time_matrix=None):
        x = self.token_embed(x)
        b, _, _ = x.shape
        if in_chan_matrix is not None:
            x = self.spa_embed(x, in_chan_matrix)
        if in_time_matrix is not None:
            x = self.tem_embed(x, in_time_matrix)
        x += self.pos_embed[:, self.cls_token_num:, :]
        if self.stage == 1:
            x, _, _, _, attn_mask_encoder = self.random_masking_atten(x, self.mask_ratio)
        else:
            x, _, _, _, attn_mask_encoder = self.random_masking_atten(x, 0.0)
        cls_tokens = repeat(self.cls_token, "c d -> b c d", b=b)
        cls_tokens = cls_tokens + self.pos_embed[:, :self.cls_token_num, :]
        x, _ = pack([cls_tokens, x], "b * d")
        x = self.encoder_transformer(x, key_padding_mask=key_padding_mask, attn_mask=attn_mask_encoder)
        return self.norm_layer(x)

    def forward(self, signals, key_padding_mask=None, in_chan_matrix=None, in_time_matrix=None, return_all_tokens=False):
        if self.norm_pix_loss:
            mean = signals.mean(dim=-1, keepdim=True)
            var = signals.var(dim=-1, keepdim=True)
            signals = (signals - mean) / (var + 1.e-6) ** .5
        if not self.padding_mask:
            key_padding_mask = None
        x = self.forward_feature(signals, key_padding_mask, in_chan_matrix, in_time_matrix)
        if return_all_tokens:
            if self.stage == 2:
                return self.moe(x[:, :12, :]), None
            return x, None
        return x, None


class ECGFMClassifier(nn.Module):
    def __init__(self, num_classes, stage=2):
        super().__init__()
        self.backbone = ECGFM(
            seq_len=180,
            time_window=96,
            depth=12,
            embed_dim=768,
            heads=8,
            mlp_dim=1024,
            cls_token_num=12,
            padding_mask=False,
            attn_mask=True,
            mask_ratio=0.0,
            stage=stage,
        )
        self.stage = stage
        self.depth = 12
        self.mlp_head = nn.Linear(768, num_classes)

    def forward(self, x, in_chan_matrix=None, in_time_matrix=None):
        cls_token, _ = self.backbone(
            x,
            in_chan_matrix=in_chan_matrix,
            in_time_matrix=in_time_matrix,
            return_all_tokens=True,
        )
        if self.stage == 1:
            cls_token = cls_token[:, :12].mean(dim=1)
        else:
            cls_token = torch.stack(cls_token, dim=1).mean(dim=1)
        return self.mlp_head(cls_token)

    def get_num_layers(self):
        return self.depth

    @torch.jit.ignore
    def no_weight_decay(self):
        return {}


class QRSTokenizer(nn.Module):
    def __init__(self, fs=100, max_len=180, token_len=96, lead_len=15, used_chans=None):
        super().__init__()
        self.fs = fs
        self.max_len = max_len
        self.token_len = token_len
        self.lead_len = lead_len
        self.used_chans = used_chans or list(range(12))

    def qrs_detection(self, ecg_signal):
        lead_signal = ecg_signal[1, :]
        qrs_inds = processing.xqrs_detect(sig=lead_signal, fs=self.fs, verbose=False)
        if len(qrs_inds) == 0:
            for i in range(12):
                qrs_inds = processing.xqrs_detect(
                    sig=ecg_signal[i, :], fs=self.fs, verbose=False
                )
                if len(qrs_inds) > 0:
                    break
        if len(qrs_inds) == 0:
            qrs_inds = np.linspace(0, len(ecg_signal[0]) - 1, self.lead_len, dtype=int)
        return [qrs_inds] * 12

    def extract_qrs_segments(self, ecg_signal, qrs_inds):
        channel_qrs_segments = []
        channel_pad_masks = []
        for channel_index in range(ecg_signal.shape[0]):
            qrs_segments = []
            pad_masks = []
            len_segment = max(len(qrs_inds[channel_index]), self.lead_len)
            for i in range(len_segment):
                if i == 0:
                    center = qrs_inds[channel_index][i]
                    start = max(center - self.token_len // 2, 0)
                    if (i + 1) < len(qrs_inds[channel_index]):
                        end = (qrs_inds[channel_index][i] + qrs_inds[channel_index][i + 1]) // 2
                    else:
                        end = min(start + self.token_len, len(ecg_signal[channel_index]))
                    pad_masks.append(1)
                elif i == len(qrs_inds[channel_index]) - 1:
                    center = qrs_inds[channel_index][i]
                    end = min(center + self.token_len // 2, len(ecg_signal[channel_index]))
                    start = (qrs_inds[channel_index][i] + qrs_inds[channel_index][i - 1]) // 2
                    pad_masks.append(1)
                elif i > len(qrs_inds[channel_index]) - 1:
                    center = -1
                    start = 1
                    end = 1
                    pad_masks.append(0)
                else:
                    center = qrs_inds[channel_index][i]
                    start = (qrs_inds[channel_index][i] + qrs_inds[channel_index][i - 1]) // 2
                    end = (qrs_inds[channel_index][i] + qrs_inds[channel_index][i + 1]) // 2
                    pad_masks.append(1)

                if center < 0:
                    qrs_segments.append(np.zeros(self.token_len))
                    continue

                start = max(start, 0)
                end = min(end, len(ecg_signal[channel_index]))
                if end - start > self.token_len:
                    center = qrs_inds[channel_index][i]
                    start = max(center - self.token_len // 2, 0)
                    end = min(start + self.token_len, len(ecg_signal[channel_index]))

                segment = np.zeros(self.token_len)
                segment_start = max(self.token_len // 2 - (center - start), 0)
                segment_end = segment_start + (end - start)
                if segment_end > self.token_len:
                    end -= segment_end - self.token_len
                    segment_end = self.token_len
                segment[segment_start:segment_end] = ecg_signal[channel_index][start:end]
                qrs_segments.append(segment)
            channel_qrs_segments.append(qrs_segments)
            channel_pad_masks.append(pad_masks)
        return channel_qrs_segments, channel_pad_masks

    def assign_time_blocks(self, qrs_inds, interval_length=100):
        in_time = [(ind // interval_length) + 1 if ind != 0 else 0 for ind in qrs_inds]
        if len(in_time) < self.lead_len:
            in_time.extend([0] * (self.lead_len - len(in_time)))
        return np.clip(np.asarray(in_time), 0, 15).tolist()

    def qrs_to_sequence(self, channel_qrs_segments, qrs_inds, channel_pad_masks):
        qrs_sequence = []
        pad_mask = []
        in_chans = []
        in_times = []
        for channel_index, channel in enumerate(channel_qrs_segments):
            in_times.extend(self.assign_time_blocks(qrs_inds[channel_index][:self.lead_len]))
            pad_mask.extend(channel_pad_masks[channel_index][:self.lead_len])
            for i in range(self.lead_len):
                qrs_sequence.append(channel[i])
                in_chans.append(self.used_chans[channel_index] + 1)
        return (
            np.stack(qrs_sequence),
            np.asarray(in_chans),
            np.asarray(in_times),
            np.asarray(pad_mask),
        )

    def forward(self, x):
        x = x[:, self.used_chans, :]
        batch_qrs_seq = []
        batch_in_chans = []
        batch_in_times = []
        for batch in range(x.shape[0]):
            ecg_signal = x[batch]
            qrs_inds = self.qrs_detection(ecg_signal)
            channel_qrs_segments, channel_pad_masks = self.extract_qrs_segments(ecg_signal, qrs_inds)
            qrs_sequence, in_chans, in_times, _ = self.qrs_to_sequence(
                channel_qrs_segments, qrs_inds, channel_pad_masks
            )
            batch_qrs_seq.append(qrs_sequence)
            batch_in_chans.append(in_chans)
            batch_in_times.append(in_times)
        return (
            np.asarray(batch_qrs_seq).astype(np.float32),
            np.asarray(batch_in_chans).astype(np.int64),
            np.asarray(batch_in_times).astype(np.int64),
        )


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate
        self.target_rate = 100
        self.clear_hug = ECGFMClassifier(num_classes=configs.num_class, stage=2)
        self.tokenizer = QRSTokenizer(
            fs=100,
            max_len=180,
            token_len=96,
            lead_len=15,
            used_chans=list(range(12)),
        )
        if not configs.random_initialization:
            pretrained_path = configs.pretrained_model_path
            if not pretrained_path:
                pretrained_path = os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    "checkpoint-base.pth",
                )
            self._load_pretrained(pretrained_path)
        else:
            print("[CLEAR-HUG] random_initialization=True -> de novo full fine-tuning.")

    def _load_pretrained(self, pretrained_path):
        print(f"[CLEAR-HUG] Loading pretrained weights from {pretrained_path} ...")
        checkpoint = torch.load(pretrained_path, map_location="cpu")
        state_dict = checkpoint.get("model", checkpoint.get("module", checkpoint))
        filtered = {}
        for key, value in state_dict.items():
            key = key.replace("module.", "")
            if key.startswith("backbone.") and not key.startswith("backbone.moe."):
                filtered[key] = value
        missing, unexpected = self.clear_hug.load_state_dict(filtered, strict=False)
        missing = [k for k in missing if not k.startswith("mlp_head.") and not k.startswith("backbone.moe.")]
        print(
            f"[CLEAR-HUG] loaded checkpoint "
            f"(used={len(filtered)}, missing={len(missing)}, unexpected={len(unexpected)})."
        )
        if missing:
            print(f"[CLEAR-HUG] missing keys: {missing[:8]}{' ...' if len(missing) > 8 else ''}")
        if unexpected:
            print(f"[CLEAR-HUG] unexpected keys: {unexpected[:8]}{' ...' if len(unexpected) > 8 else ''}")

    def forward(self, x):
        device = x.device
        x = x.transpose(1, 2)
        if self.ecg_sample_rate != self.target_rate:
            x = resampling(
                x,
                sample_rate=self.ecg_sample_rate,
                target_sample_rate=self.target_rate,
            )
        qrs, in_chan_matrix, in_time_matrix = self.tokenizer(x.detach().cpu().numpy())
        qrs = torch.tensor(qrs, dtype=torch.float32, device=device)
        in_chan_matrix = torch.tensor(in_chan_matrix, dtype=torch.long, device=device)
        in_time_matrix = torch.tensor(in_time_matrix, dtype=torch.long, device=device)
        return self.clear_hug(
            qrs,
            in_chan_matrix=in_chan_matrix,
            in_time_matrix=in_time_matrix,
        )
