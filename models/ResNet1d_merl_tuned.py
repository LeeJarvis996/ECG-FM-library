"""
MERL Model - Multimodal ECG Representation Learning.
Paper : Liu et al. (2024), Zero-Shot ECG Classification with Multimodal Learning
        and Test-time Clinical Knowledge Enhancement. ICML 2024.
Code  : https://github.com/cheliu-computation/MERL-ICML2024
"""

import torch
import torch.nn as nn
from layers.Pretrained_Alignment import resampling


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()

        # 1x1 Convolution
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)

        # 3x3 Convolution
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != self.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, self.expansion * out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(self.expansion * out_channels)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1):
        super(Bottleneck, self).__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.conv3 = nn.Conv1d(out_channels, self.expansion * out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(self.expansion * out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != self.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, self.expansion * out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(self.expansion * out_channels)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = torch.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out


class Model(nn.Module):
    def __init__(self, configs, block=BasicBlock, num_blocks=[2, 2, 2, 2]):
        super(Model, self).__init__()
        self.in_channels = 64
        self.ecg_sample_rate = configs.ecg_sample_rate

        self.conv1 = nn.Conv1d(12, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, configs.num_class)
        self.avgpool = nn.AdaptiveAvgPool1d((1))

        if not configs.random_initialization:
            self.__initialize_weights(configs.pretrained_model_path)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def __initialize_weights(self, pretrained_path):
        print(f"Loading pretrained weights from {pretrained_path} ...")
        pretrained_dict = torch.load(pretrained_path, map_location='cpu')

        if 'state_dict' in pretrained_dict:
            pretrained_dict = pretrained_dict['state_dict']
        elif 'model' in pretrained_dict:
            pretrained_dict = pretrained_dict['model']
        else:
            print("Warning: No 'state_dict' or 'model' key found. Using top-level dict.")

        model_dict = self.state_dict()
        matched_dict = {}
        skipped = []

        total_params = sum(p.numel() for p in model_dict.values())
        loaded_params = 0

        for k, v in pretrained_dict.items():
            if k in model_dict and model_dict[k].size() == v.size():
                matched_dict[k] = v
                loaded_params += v.numel()
                print(f"[LOADED] {k} — shape: {v.shape}")
            else:
                skipped.append((k, v.shape if hasattr(v, 'shape') else "N/A"))
                print(f"[SKIPPED] {k} — shape mismatch or not found in model.")

        model_dict.update(matched_dict)
        self.load_state_dict(model_dict)

        print(f"Loaded {len(matched_dict)} tensors with {loaded_params} parameters.")
        print(f"Skipped {len(skipped)} tensors.")
        print(f"Load ratio: {loaded_params / total_params:.2%} ({loaded_params}/{total_params} parameters)")


    def forward(self, x):
        x = x.transpose(1,2)
        if self.ecg_sample_rate != 500:
            x = resampling(x, sample_rate=self.ecg_sample_rate, target_sample_rate=500)

        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out



