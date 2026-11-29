"""
HeartLang  (Reading Your Heart: Learning ECG Words and Sentences via Pre-training ECG Language Model)

Reference
- Paper : Jin et al. "Reading Your Heart: Learning ECG Words and Sentences via Pre-training ECG Language Model." ICLR (2025)
- Code  : https://github.com/PKUDigitalHealth/HeartLang
"""


from timm.models import create_model
from wfdb import processing
import numpy as np
from einops import rearrange, repeat, pack
import scipy.signal as sgn
from layers.Pretrained_Alignment import resampling
import torch
from timm.models import register_model
from torch import nn


def add_prefix_state_dict(state_dict, prefix="backbone."):
    """Add a prefix to the keys in state_dict if not already present."""
    new_state_dict = {}
    for key in state_dict:
        if not key.startswith(prefix):
            new_key = prefix + key
        else:
            new_key = key
        new_state_dict[new_key] = state_dict[key]
    return new_state_dict


def load_state_dict(
    model, state_dict, prefix="", ignore_missing="relative_position_index"
):
    missing_keys = []
    unexpected_keys = []
    error_msgs = []
    state_dict = add_prefix_state_dict(state_dict, prefix="backbone.")
    metadata = getattr(state_dict, "_metadata", None)
    state_dict = state_dict.copy()
    if metadata is not None:
        state_dict._metadata = metadata

    def load(module, prefix=""):
        local_metadata = {} if metadata is None else metadata.get(prefix[:-1], {})
        module._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            True,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        for name, child in module._modules.items():
            if child is not None:
                load(child, prefix + name + ".")

    load(model, prefix=prefix)

    warn_missing_keys = []
    ignore_missing_keys = []
    for key in missing_keys:
        keep_flag = True
        for ignore_key in ignore_missing.split("|"):
            if ignore_key in key:
                keep_flag = False
                break
        if keep_flag:
            warn_missing_keys.append(key)
        else:
            ignore_missing_keys.append(key)

    missing_keys = warn_missing_keys

    if len(missing_keys) > 0:
        print(
            "Weights of {} not initialized from pretrained model: {}".format(
                model.__class__.__name__, missing_keys
            )
        )
    if len(unexpected_keys) > 0:
        print(
            "Weights from pretrained model not used in {}: {}".format(
                model.__class__.__name__, unexpected_keys
            )
        )
    if len(ignore_missing_keys) > 0:
        print(
            "Ignored weights of {} not initialized from pretrained model: {}".format(
                model.__class__.__name__, ignore_missing_keys
            )
        )
    if len(error_msgs) > 0:
        print("\n".join(error_msgs))

    print(f"\n===== Load Statistics =====")
    all_keys_in_ckpt = set(state_dict.keys())
    unused_keys = set(unexpected_keys + missing_keys + ignore_missing_keys)
    used_keys = all_keys_in_ckpt - unused_keys
    print(f"Total keys in checkpoint: {len(all_keys_in_ckpt)}")
    print(f"Used keys: {len(used_keys)} ({len(used_keys) / len(all_keys_in_ckpt) * 100:.2f}%)")
    print(f"Missing keys: {len(missing_keys)}")
    print(f"Unexpected keys: {len(unexpected_keys)}")
    print(f"Ignored keys: {len(ignore_missing_keys)}")
    print("===========================")

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, embed_dim, heads=8, head_dim=64, dropout=0.0):
        super().__init__()
        inner_dim = head_dim * heads
        project_out = not (heads == 1 and head_dim == embed_dim)

        self.heads = heads
        self.scale = head_dim**-0.5

        self.norm = nn.LayerNorm(embed_dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(embed_dim, inner_dim * 3, bias=False)

        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, embed_dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, embed_dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Attention(
                            embed_dim=embed_dim,
                            heads=heads,
                            head_dim=dim_head,
                            dropout=dropout,
                        ),
                        FeedForward(embed_dim, mlp_dim, dropout=dropout),
                    ]
                )
            )

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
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
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_in", nonlinearity="leaky_relu"
                )

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class SpatialEmbedding(nn.Module):
    def __init__(self, num_embeddings, embed_dim):
        super(SpatialEmbedding, self).__init__()
        self.embed = nn.Embedding(num_embeddings, embed_dim)

    def forward(self, x, in_chan_matrix):
        spatial_embeddings = self.embed(
            in_chan_matrix
        )  # [batch_size, seq_len, embed_dim]
        return x + spatial_embeddings


class TemporalEmbedding(nn.Module):
    def __init__(self, num_embeddings, embed_dim):
        super(TemporalEmbedding, self).__init__()
        self.embed = nn.Embedding(num_embeddings, embed_dim)

    def forward(self, x, time_index_matrix):
        temporal_embeddings = self.embed(
            time_index_matrix
        )  # [batch_size, seq_len, embed_dim]
        return x + temporal_embeddings



class ST_ECGFormer(nn.Module):
    def __init__(
        self,
        seq_len,
        time_window,
        depth,
        embed_dim,
        heads,
        mlp_dim,
        dim_head=64,
        vocab_size=1024,
        dropout=0.1,
        emb_dropout=0.1,
    ):
        super().__init__()
        self.token_embed = TokenEmbedding(c_in=time_window, d_model=embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_token = nn.Parameter(torch.randn(embed_dim))

        # learnable position embedding
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len + 1, embed_dim))

        self.spa_embed = SpatialEmbedding(num_embeddings=16, embed_dim=embed_dim)
        self.tem_embed = TemporalEmbedding(num_embeddings=16, embed_dim=embed_dim)

        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            embed_dim=embed_dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
        )
        self.norm_layer = nn.LayerNorm(embed_dim)

        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward_feature(
        self, x, mask_bool_matrix=None, in_chan_matrix=None, in_time_matrix=None
    ):

        x = self.token_embed(x)
        b, seq_len, embed_dim = x.shape

        if mask_bool_matrix is None:
            mask_bool_matrix = torch.zeros((b, seq_len), dtype=torch.bool).to(x.device)
        mask_tokens = self.mask_token.expand(b, seq_len, -1)
        w = mask_bool_matrix.unsqueeze(-1).type_as(mask_tokens)
        x = x * (1 - w) + mask_tokens * w

        if in_chan_matrix is not None:
            x = self.spa_embed(x, in_chan_matrix)

        if in_time_matrix is not None:
            x = self.tem_embed(x, in_time_matrix)

        cls_tokens = repeat(self.cls_token, "d -> b d", b=b)
        x, ps = pack([cls_tokens, x], "b * d")
        x += self.pos_embed

        x = self.dropout(x)
        x = self.transformer(x)
        x = self.norm_layer(x)

        return x

    def forward(
        self,
        x,
        mask_bool_matrix=None,
        in_chan_matrix=None,
        in_time_matrix=None,
        return_all_tokens=False,
        return_qrs_tokens=False,
    ):
        in_chan_matrix = in_chan_matrix.to("cuda")
        in_time_matrix = in_time_matrix.to("cuda")

        x = self.forward_feature(x, mask_bool_matrix, in_chan_matrix, in_time_matrix)
        if return_all_tokens:
            return x
        x = x[:, 1:]
        if return_qrs_tokens:
            return x
        else:
            return self.lm_head(x[mask_bool_matrix])


class ST_ECGFormerClassifier(nn.Module):
    def __init__(
        self,
        seq_len,
        time_window,
        depth,
        embed_dim,
        heads,
        mlp_dim,
        dim_head=64,
        num_classes=None,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        self.backbone = ST_ECGFormer(
            seq_len=seq_len,
            time_window=time_window,
            depth=depth,
            embed_dim=embed_dim,
            heads=heads,
            mlp_dim=mlp_dim,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout,
        )

        self.depth = depth

    def forward(
        self, x, in_chan_matrix=None, in_time_matrix=None, return_all_tokens=True
    ):
        cls_token = self.backbone(
            x,
            in_chan_matrix=in_chan_matrix,
            in_time_matrix=in_time_matrix,
            return_all_tokens=return_all_tokens,
        )[:, 0]
        return cls_token

    def get_num_layers(self):
        return self.depth

    @torch.jit.ignore
    def no_weight_decay(self):
        return {}

    def randomly_initialize_weights(self):
        for param in self.parameters():
            nn.init.uniform_(param, a=-0.1, b=0.1)


def get_model_default_params():
    return dict(
        seq_len=256,
        time_window=96,
        num_classes=1000,
        embed_dim=768,
        depth=8,
        heads=4,
        dim_head=64,
        mlp_dim=2048,
        dropout=0.1,
        emb_dropout=0.1,
    )


@register_model
def HeartLang_finetune_base(pretrained=False, **kwargs):
    config = get_model_default_params()
    config["num_classes"] = kwargs["num_classes"]
    config["depth"] = 12
    config["heads"] = 8

    config["mlp_dim"] = 1024
    model = ST_ECGFormerClassifier(**config)

    return model



class QRSTokenizer(nn.Module):
    def __init__(self, fs, max_len, token_len, used_chans=None):
        super(QRSTokenizer, self).__init__()
        self.fs = fs
        self.max_len = max_len
        self.token_len = token_len
        self.used_chans = used_chans

    def qrs_detection(self, ecg_signal):
        channels, _ = ecg_signal.shape
        all_qrs_inds = []

        for channel_index in range(channels):
            lead_signal = ecg_signal[channel_index, :]
            qrs_inds = processing.xqrs_detect(
                sig=lead_signal, fs=self.fs, verbose=False
            )
            all_qrs_inds.append(qrs_inds)

        return all_qrs_inds

    def extract_qrs_segments(self, ecg_signal, qrs_inds):
        channels, _ = ecg_signal.shape
        channel_qrs_segments = []

        for channel_index in range(channels):
            qrs_segments = []
            for i in range(len(qrs_inds[channel_index])):
                if i == 0:
                    center = qrs_inds[channel_index][i]
                    start = max(center - self.token_len // 2, 0)
                    if (i + 1) < len(qrs_inds[channel_index]):
                        end = end = (
                            qrs_inds[channel_index][i] + qrs_inds[channel_index][i + 1]
                        ) // 2
                    else:
                        end = min(
                            start + self.token_len, len(ecg_signal[channel_index])
                        )
                elif i == len(qrs_inds[channel_index]) - 1:
                    center = qrs_inds[channel_index][i]
                    end = min(
                        center + self.token_len // 2, len(ecg_signal[channel_index])
                    )
                    start = (
                        qrs_inds[channel_index][i] + qrs_inds[channel_index][i - 1]
                    ) // 2
                else:
                    center = qrs_inds[channel_index][i]
                    start = (
                        qrs_inds[channel_index][i] + qrs_inds[channel_index][i - 1]
                    ) // 2
                    end = (
                        qrs_inds[channel_index][i] + qrs_inds[channel_index][i + 1]
                    ) // 2

                start = max(start, 0)
                end = min(end, len(ecg_signal[channel_index]))
                actual_len = end - start

                if actual_len > self.token_len:
                    center = qrs_inds[channel_index][i]
                    start = max(center - self.token_len // 2, 0)
                    end = min(start + self.token_len, len(ecg_signal[channel_index]))

                segment = np.zeros(self.token_len)
                segment_start = max(self.token_len // 2 - (center - start), 0)
                segment_end = segment_start + (end - start)

                if segment_end > self.token_len:
                    end -= segment_end - self.token_len
                    segment_end = self.token_len

                segment[segment_start:segment_end] = ecg_signal[channel_index][
                    start:end
                ]

                qrs_segments.append(segment)

            channel_qrs_segments.append(qrs_segments)
        return channel_qrs_segments

    def assign_time_blocks(self, qrs_inds, interval_length=100):
        in_time = [(ind // interval_length) + 1 for ind in qrs_inds]
        return in_time

    def qrs_to_sequence(self, channel_qrs_segments, qrs_inds):
        qrs_sequence = []
        in_chans = []
        in_times = []

        for channal_index, channel in enumerate(channel_qrs_segments):
            in_times.extend(self.assign_time_blocks(qrs_inds[channal_index]))
            for segments in channel:
                qrs_sequence.append(segments)
                in_chans.append(self.used_chans[channal_index] + 1)

        current_patch_size = len(qrs_sequence)
        if current_patch_size < self.max_len:
            padding_needed = self.max_len - current_patch_size
            for _ in range(padding_needed):
                qrs_sequence.append(np.zeros(self.token_len))
                in_chans.append(0)
                in_times.append(0)

        elif current_patch_size > self.max_len:
            qrs_sequence = qrs_sequence[: self.max_len]
            in_chans = in_chans[: self.max_len]
            in_times = in_times[: self.max_len]

        return np.stack(qrs_sequence), np.array(in_chans), np.array(in_times)


    def forward(self, x):
        x = x[:, self.used_chans, :]
        bs, c, l = x.shape
        batch_qrs_seq = []
        batch_in_chans = []
        batch_in_times = []

        for batch in range(bs):
            ecg_signal = x[batch]
            qrs_inds = self.qrs_detection(ecg_signal)
            channel_qrs_segments = self.extract_qrs_segments(ecg_signal, qrs_inds)

            qrs_sequence, in_chans, in_times = self.qrs_to_sequence(
                channel_qrs_segments, qrs_inds
            )

            batch_qrs_seq.append(qrs_sequence)
            batch_in_chans.append(in_chans)
            batch_in_times.append(in_times)

        batch_qrs_seq = np.array(batch_qrs_seq).astype(np.float32)
        batch_in_chans = np.array(batch_in_chans).astype(np.int64)
        batch_in_times = np.array(batch_in_times).astype(np.int64)

        return batch_qrs_seq, batch_in_chans, batch_in_times




class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate
        self.heartlang_base = create_model("HeartLang_finetune_base", pretrained=False, num_classes=configs.num_class)
        self.Tokenizer = QRSTokenizer(
            fs=100,
            max_len=256,
            token_len=96,
            used_chans=[0, 1, 6, 7, 8, 9, 10, 11],
        )
        self.lin = nn.Linear(768, configs.num_class)
        if not configs.random_initialization:
            self.__initialize_weights(configs.pretrained_model_path)


    def __initialize_weights(self, pretrained_path):
        print(f"Loading pretrained weights from {pretrained_path} ...")
        checkpoint = torch.load(
            pretrained_path,
            map_location="cpu",
            weights_only=False,
        )
        checkpoint_model = None
        for model_key in "model|module".split("|"):
            if model_key in checkpoint:
                checkpoint_model = checkpoint[model_key]
                print("Load state_dict by model_key = %s" % model_key)
                break
        if checkpoint_model is None:
            checkpoint_model = checkpoint
        load_state_dict(self.heartlang_base, checkpoint_model)


    def forward(self, x):
        x = x.transpose(1,2)
        if self.ecg_sample_rate != 100:
            x = resampling(x, sample_rate=self.ecg_sample_rate, target_sample_rate=100)
        x, in_chan_matrix, in_time_matrix = self.Tokenizer(x.cpu().numpy())
        x, in_chan_matrix, in_time_matrix = torch.tensor(x, device="cuda"), torch.tensor(in_chan_matrix, device="cuda"), torch.tensor(in_time_matrix, device="cuda")
        output = self.heartlang_base(x, in_chan_matrix=in_chan_matrix, in_time_matrix=in_time_matrix)
        output = self.lin(output)
        return output