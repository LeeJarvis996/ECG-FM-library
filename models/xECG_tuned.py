"""
xECG Model - xLSTM-based ECG foundation model pretrained with SimDINOv2.

Paper : Lunelli et al. (2026), BenchECG and xECG: a benchmark and baseline
        for ECG foundation models. npj Digital Medicine.
Code  : https://github.com/dlaskalab/bench-xecg

Architecture: https://huggingface.co/riccardolunelli/xECG_base_model_v1
The encoder definition follows the MIT-licensed xECG.py by Riccardo Lunelli.

Input is [B, T, 12] in I, II, III, aVR, aVL, aVF, V1-V6 order.
Resample to 100 Hz, discard the incomplete final 25-point patch, and average
pool the encoder features before a new logits head. No fixed-duration padding
or signal normalization is applied. The benchmark retains its own optimizer.

MIT License (upstream encoder)
Copyright (c) 2025 Dlaska Lab - Digital Cardiology

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from pathlib import Path

import torch
from torch import nn

from layers.Pretrained_Alignment import resampling


def _build_stack(batch_size, backend):
    # Import only when this model is selected; other models do not need xlstm.
    try:
        from xlstm import (
            FeedForwardConfig,
            mLSTMBlockConfig,
            mLSTMLayerConfig,
            sLSTMBlockConfig,
            sLSTMLayerConfig,
            xLSTMBlockStack,
            xLSTMBlockStackConfig,
        )
    except ImportError as exc:
        raise ImportError(
            "xECG_tuned requires xlstm==2.0.4 (the released checkpoint version). "
            "Install it in your training environment; the BenchECG package "
            "and fairseq_signals are not required."
        ) from exc

    config = xLSTMBlockStackConfig(
        mlstm_block=mLSTMBlockConfig(
            mlstm=mLSTMLayerConfig(
                conv1d_kernel_size=4,
                qkv_proj_blocksize=4,
                num_heads=4,
                proj_factor=2,
            ),
        ),
        slstm_block=sLSTMBlockConfig(
            slstm=sLSTMLayerConfig(
                num_heads=4,
                backend=backend,
                conv1d_kernel_size=4,
                bias_init="powerlaw_blockdependent",
                batch_size=batch_size,
            ),
            feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu"),
        ),
        context_length=8000,
        num_blocks=9,
        embedding_dim=1024,
        slstm_at=[0, 1, 4, 5, 8],
        dropout=0.0,
        add_post_blocks_norm=False,
    )
    return xLSTMBlockStack(config)


class LinearPatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(12, 1024, kernel_size=25, stride=25, bias=False)

    def forward(self, x):
        return self.conv(x.transpose(1, 2)).flatten(2).transpose(1, 2)


class BidirectionalStack(nn.Module):
    def __init__(self, model, drop_path=0.5):
        super().__init__()
        self.model = model
        self.dropout_rates = torch.linspace(0, drop_path, len(model.blocks)).tolist()

    def forward(self, x):
        for i, block in enumerate(self.model.blocks):
            if i > 0:
                x = x.flip(1)
            probability = self.dropout_rates[i]
            if not self.training or probability == 0:
                x = block(x)
            else:
                # Match the released Hugging Face stochastic-depth implementation.
                keep_probability = 1.0 - probability
                mask = torch.rand(x.shape[0], 1, 1, device=x.device) < keep_probability
                out = block(x) / keep_probability
                x = torch.where(mask, out, x)
        return self.model.post_blocks_norm(x)


class XECGEncoder(nn.Module):
    def __init__(self, batch_size, backend):
        super().__init__()
        self.patch_size = 25
        self.embedding_size = 1024
        self.patch_embedding = LinearPatchEmbedding()
        self.core = BidirectionalStack(_build_stack(batch_size, backend))
        # Retain the pretraining tensor so the released state dict matches exactly.
        self.mask_token = nn.Parameter(torch.zeros(self.embedding_size))

    def forward(self, x):
        batch_size, length, _ = x.shape
        # The official encoder marks a patch by its first all-zero time point.
        padding_mask = (x.abs().sum(dim=-1) == 0).reshape(
            batch_size, length // self.patch_size, self.patch_size
        )[:, :, 0].unsqueeze(-1)
        features = self.core(self.patch_embedding(x))
        valid_count = (~padding_mask).sum(dim=1).clamp(min=1)
        return features.masked_fill(padding_mask, 0).sum(dim=1) / valid_count


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        if getattr(configs, "enc_in", 12) != 12:
            raise ValueError("xECG requires 12 input channels; missing leads must stay in place as zeros.")
        self.ecg_sample_rate = configs.ecg_sample_rate
        if self.ecg_sample_rate <= 0:
            raise ValueError("ecg_sample_rate must be positive.")
        self.target_rate = 100
        use_cuda = (
            getattr(configs, "use_gpu", True)
            and getattr(configs, "gpu_type", "cuda") == "cuda"
            and torch.cuda.is_available()
        )
        backend = "cuda" if use_cuda else "vanilla"
        self.encoder = XECGEncoder(configs.batch_size, backend)
        self.classifier = nn.Linear(1024, configs.num_class)

        if getattr(configs, "random_initialization", False):
            print("[xECG] random_initialization=True -> de novo training.")
        else:
            pretrained_path = getattr(configs, "pretrained_model_path", "")
            if not pretrained_path:
                raise ValueError(
                    "Set pretrained_model_path to the xECG model.safetensors file "
                    "or the directory containing it."
                )
            self._load_pretrained(pretrained_path)
        print(f"[xECG] full fine-tuning; 100 Hz; patch size=25; average pooling; backend={backend}.")

    def _load_pretrained(self, pretrained_path):
        path = Path(pretrained_path).expanduser()
        if path.is_dir():
            path = path / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"xECG checkpoint not found: {path}")

        if path.suffix == ".safetensors":
            try:
                from safetensors.torch import load_file
            except ImportError as exc:
                raise ImportError("Loading xECG model.safetensors requires the safetensors package.") from exc
            state = load_file(str(path), device="cpu")
        else:
            checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
            if not isinstance(checkpoint, dict):
                raise ValueError("xECG checkpoint must contain a state dictionary.")
            state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
        if not isinstance(state, dict):
            raise ValueError("xECG checkpoint must contain a state dictionary.")

        expected = self.encoder.state_dict()
        matched = {}
        unexpected = []
        skipped = 0
        pretraining_only = (
            "head.", "classifier.", "fc.", "attn_pool.", "reconstruction.",
            "_teacher.", "teacher.", "normalization_layer.",
        )
        for key, value in state.items():
            clean_key = key
            prefixes = ("module.", "model.", "encoder.", "backbone.")
            while clean_key.startswith(prefixes):
                clean_key = clean_key.split(".", 1)[1]
            if clean_key.startswith("xlstm.model."):
                clean_key = "core.model." + clean_key[len("xlstm.model."):]
            if clean_key.startswith(pretraining_only):
                skipped += 1
                continue
            if clean_key not in expected:
                unexpected.append(key)
                continue
            if clean_key in matched:
                raise RuntimeError(f"Duplicate xECG checkpoint parameter: {clean_key}")
            matched[clean_key] = value

        missing = sorted(set(expected) - set(matched) - {"mask_token"})
        if missing or unexpected:
            raise RuntimeError(
                "xECG encoder checkpoint does not match the released base architecture. "
                f"Missing: {missing[:10]}; unexpected: {unexpected[:10]}. "
                "Use xECG_base_model_v1 and xlstm==2.0.4."
            )
        # xLSTM stores both the recurrent kernel and bias in backend-specific
        # layouts. Convert these together when loading CUDA weights on CPU.
        for name, cell in self.encoder.named_modules():
            if not name.endswith(".slstm_cell"):
                continue
            kernel_key = name + "._recurrent_kernel_"
            bias_key = name + "._bias_"
            kernel = matched[kernel_key]
            if kernel.shape != expected[kernel_key].shape:
                if kernel.ndim != 3 or kernel.transpose(1, 2).shape != expected[kernel_key].shape:
                    raise RuntimeError(f"Incompatible xECG recurrent kernel shape: {kernel_key} {tuple(kernel.shape)}")
                matched[kernel_key] = kernel.transpose(1, 2).contiguous()
                heads = cell.config.num_heads
                gates = cell.config.num_gates
                head_dim = cell.config.head_dim
                if cell.config.backend == "vanilla":
                    bias = matched[bias_key].reshape(heads, gates, head_dim)
                else:
                    bias = matched[bias_key].reshape(gates, heads, head_dim)
                matched[bias_key] = bias.transpose(0, 1).reshape(-1).contiguous()
        self.encoder.load_state_dict(matched, strict=False)
        print(f"[xECG] loaded {len(matched)} encoder tensors from {path}; skipped {skipped} head/pretraining tensors.")

    def _align_input(self, x):
        if x.ndim != 3 or x.shape[-1] != 12:
            raise ValueError(f"xECG expects [batch, time, 12]; got {tuple(x.shape)}.")
        x = x.float()
        if self.ecg_sample_rate != self.target_rate:
            x = resampling(
                x.transpose(1, 2),
                sample_rate=self.ecg_sample_rate,
                target_sample_rate=self.target_rate,
            ).transpose(1, 2)
        length = x.shape[1] // self.encoder.patch_size * self.encoder.patch_size
        if length == 0:
            raise ValueError("xECG requires at least 25 samples after resampling to 100 Hz (0.25 s).")
        return x[:, :length, :].contiguous()

    def forward(self, x):
        return self.classifier(self.encoder(self._align_input(x)))
