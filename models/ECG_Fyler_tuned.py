"""
ECG-Fyler fine-tuning wrapper.

Paper : "An ECG foundation model for generalizable cardiac function prediction
        across the lifespan"
Code  : https://github.com/cavalab/ecg-fyler

The released embedding code expects 12-lead ECG input with shape [B, 12, 2048].
Following the associated preprocessing description, this wrapper first aligns
raw benchmark ECGs to 250 Hz and then center-crops/pads to 2048 samples before
feeding the ResNet encoder.
"""

import os
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

from layers.Pretrained_Alignment import reshape_ecg, resampling


def _padding(downsample, kernel_size):
    return max(0, int(np.floor((kernel_size - downsample + 1) / 2)))


def _downsample(n_samples_in, n_samples_out):
    downsample = int(n_samples_in // n_samples_out)
    if downsample < 1:
        raise ValueError("Number of samples should always decrease")
    if n_samples_in % n_samples_out != 0:
        raise ValueError(
            "Number of samples for two consecutive blocks should always "
            "decrease by an integer factor."
        )
    return downsample


class ResBlock1d(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, downsample, kernel_size, dropout_rate):
        if kernel_size % 2 == 0:
            raise ValueError("Only odd kernel sizes are supported.")
        super().__init__()
        padding = _padding(1, kernel_size)
        self.conv1 = nn.Conv1d(
            n_filters_in, n_filters_out, kernel_size, padding=padding, bias=True
        )
        self.bn1 = nn.BatchNorm1d(n_filters_out)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_rate)

        padding = _padding(downsample, kernel_size)
        self.conv2 = nn.Conv1d(
            n_filters_out,
            n_filters_out,
            kernel_size,
            stride=downsample,
            padding=padding,
            bias=True,
        )
        self.bn2 = nn.BatchNorm1d(n_filters_out)
        self.dropout2 = nn.Dropout(dropout_rate)

        skip_connection_layers = []
        if downsample > 1:
            skip_connection_layers.append(nn.MaxPool1d(downsample, stride=downsample))
        if n_filters_in != n_filters_out:
            skip_connection_layers.append(nn.Conv1d(n_filters_in, n_filters_out, 1, bias=True))
        self.skip_connection = nn.Sequential(*skip_connection_layers) if skip_connection_layers else None

    def forward(self, x, y):
        if self.skip_connection is not None:
            y = self.skip_connection(y)
        x = self.dropout1(self.relu(self.bn1(self.conv1(x))))
        x = self.conv2(x)
        x += y
        y = x
        x = self.dropout2(self.relu(self.bn2(x)))
        return x, y


class FylerCodeEncoder(nn.Module):
    def __init__(self, input_dim=(12, 2048), kernel_size=17, dropout_rate=0.8):
        super().__init__()
        blocks_dim = list(zip([64, 128, 192, 320], [512, 128, 32, 8]))

        n_filters_in, n_filters_out = input_dim[0], blocks_dim[0][0]
        n_samples_in, n_samples_out = input_dim[1], blocks_dim[0][1]
        downsample = _downsample(n_samples_in, n_samples_out)
        padding = _padding(downsample, kernel_size)
        self.conv1 = nn.Conv1d(
            n_filters_in,
            n_filters_out,
            kernel_size,
            bias=True,
            stride=downsample,
            padding=padding,
        )
        self.bn1 = nn.BatchNorm1d(n_filters_out)
        self.relu = nn.ReLU()

        self.res_blocks = nn.ModuleList()
        prev_filters, prev_samples = n_filters_out, n_samples_out
        for i, (filters, samples) in enumerate(blocks_dim):
            if i == 0:
                downsample = _downsample(input_dim[1], samples)
            else:
                prev_samples = blocks_dim[i - 1][1]
                downsample = _downsample(prev_samples, samples)
            if i == len(blocks_dim) - 1:
                downsample = 1
            block = ResBlock1d(
                prev_filters,
                filters,
                downsample,
                kernel_size,
                dropout_rate,
            )
            self.res_blocks.append(block)
            prev_filters, prev_samples = filters, samples

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        y = x
        for block in self.res_blocks:
            x, y = block(x, y)
        return x.view(x.size(0), -1)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate
        self.target_rate = 250
        self.target_len = 2048
        self.encoder = FylerCodeEncoder(input_dim=(12, self.target_len))
        self.classifier = nn.Linear(320 * 8, configs.num_class)

        if getattr(configs, "random_initialization", False):
            print("[ECG-Fyler] random_initialization=True -> de novo full fine-tuning.")
        else:
            pretrained_path = getattr(configs, "pretrained_model_path", "")
            if not pretrained_path:
                pretrained_path = os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    "ECG_Fyler.ckpt",
                )
            self._load_pretrained(pretrained_path)

    def _load_pretrained(self, pretrained_path):
        print(f"[ECG-Fyler] Loading pretrained weights from {pretrained_path} ...")
        checkpoint = torch.load(pretrained_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
        else:
            state_dict = checkpoint

        known_prefixes = (
            "module.encoder.model.",
            "encoder.model.",
            "module.model.",
            "model.",
            "module.",
        )
        model_dict = self.state_dict()
        matched = OrderedDict()
        skipped = []
        for key, value in state_dict.items():
            clean_key = key
            for prefix in known_prefixes:
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix):]
                    break
            if clean_key.startswith(("fc.", "clf.")):
                skipped.append(key)
                continue
            candidates = [clean_key, f"encoder.{clean_key}"]
            if clean_key.startswith("encoder."):
                candidates.insert(0, clean_key)
            if clean_key.startswith("net."):
                candidates.append(f"encoder.{clean_key[len('net.'):]}")
            loaded = False
            for candidate in candidates:
                if (
                    candidate in model_dict
                    and model_dict[candidate].shape == value.shape
                    and not candidate.startswith("classifier.")
                ):
                    matched[candidate] = value
                    loaded = True
                    break
            if not loaded:
                skipped.append(key)

        model_dict.update(matched)
        self.load_state_dict(model_dict)
        print(
            f"[ECG-Fyler] loaded {len(matched)} tensors; "
            f"skipped {len(skipped)} tensors, including any original task head."
        )

    def _align_input(self, x):
        x = x.transpose(1, 2)
        if self.ecg_sample_rate != self.target_rate:
            x = resampling(
                x,
                sample_rate=self.ecg_sample_rate,
                target_sample_rate=self.target_rate,
            )
        if x.shape[-1] != self.target_len:
            x = reshape_ecg(x.shape[-1], self.target_len, x)
        return x.float()

    def forward(self, x):
        x = self._align_input(x)
        x = self.encoder(x)
        return self.classifier(x)
