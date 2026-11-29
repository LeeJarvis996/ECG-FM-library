"""
LGTemporalNet fine-tuning wrapper.

Paper : "Self-supervised contrastive learning enables robust
        electrocardiogram-based cardiac classification"
Code  : https://github.com/Deekshith-Dade/ecg-contrastive

The released model uses 8 independent ECG leads ordered as
I, II, V1, V2, V3, V4, V5, V6 and expects 5 seconds at 500 Hz
([B, 8, 2500]). This wrapper selects those leads from the benchmark 12-lead
input, resamples to 500 Hz, center-crops/pads to 2500 samples, loads the
grouped-lead checkpoint, and replaces the original binary sigmoid head with a
fresh multilabel logits head.
"""

import os

import torch
import torch.nn as nn

from layers.Pretrained_Alignment import reshape_ecg, resampling


TEMPORAL_PARAMS_1D = dict(
    integrationMethod="concat",
    firstLayerParams=dict(
        in_channels=1,
        out_channels=32,
        bias=True,
        kernel_size=7,
        maxPoolKernel=4,
    ),
    lastLayerParams=dict(maxPoolSize=1),
    temporalResidualBlockParams1=dict(
        in_channels=[(32, 32), (64, 64), (128, 128), (256, 256)],
        out_channels=[(32, 64), (64, 128), (128, 256), (256, 256)],
        kernel_size=[3] * 4,
        padding=[1] * 4,
        numLayers=4,
        bias=False,
        dropout=[True] * 4,
    ),
    temporalResidualBlockParams2=dict(
        in_channels=[(32, 32), (64, 64), (128, 128), (256, 256)],
        out_channels=[(32, 64), (64, 128), (128, 256), (256, 256)],
        kernel_size=[7] * 4,
        padding=[3] * 4,
        numLayers=4,
        bias=False,
        dropout=[True] * 4,
    ),
)


class TemporalResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels=(64, 64),
        out_channels=(64, 64),
        kernel_size=3,
        stride=1,
        groups=1,
        bias=True,
        padding=1,
        dropout=False,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels=in_channels[0],
            out_channels=out_channels[0],
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
            bias=bias,
            padding=padding,
        )
        self.conv2 = nn.Conv1d(
            in_channels=in_channels[1],
            out_channels=out_channels[1],
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
            bias=bias,
            padding=padding,
        )
        self.relu = nn.ReLU(inplace=True)
        self.dropout = dropout
        self.drop = nn.Dropout()
        self.batchNorm1 = nn.BatchNorm1d(out_channels[0])
        self.batchNorm2 = nn.BatchNorm1d(out_channels[1])

        if in_channels[0] != out_channels[-1]:
            self.resampleInput = nn.Sequential(
                nn.Conv1d(
                    in_channels=in_channels[0],
                    out_channels=out_channels[-1],
                    kernel_size=1,
                    bias=bias,
                    padding=0,
                ),
                nn.BatchNorm1d(out_channels[-1]),
            )
        else:
            self.resampleInput = None

    def forward(self, x):
        identity = self.resampleInput(x) if self.resampleInput is not None else x
        features = self.conv1(x)
        features = self.batchNorm1(features)
        features = self.relu(features)
        features = self.conv2(features)
        features = self.batchNorm2(features)
        if self.dropout:
            features = self.drop(features)
        features = features + identity
        return self.relu(features)


class ECG_TemporalNet1D(nn.Module):
    def __init__(
        self,
        temporalResidualBlockParams1,
        temporalResidualBlockParams2,
        firstLayerParams,
        lastLayerParams,
        integrationMethod="add",
        classification=False,
        avg_embeddings=False,
    ):
        super().__init__()
        self.integrationMethod = integrationMethod
        self.avg_embeddings = avg_embeddings
        self.classification = classification
        self.firstLayer = nn.Sequential(
            nn.Conv1d(
                in_channels=firstLayerParams["in_channels"],
                out_channels=firstLayerParams["out_channels"],
                kernel_size=firstLayerParams["kernel_size"],
                bias=firstLayerParams["bias"],
                padding=int(firstLayerParams["kernel_size"] / 2),
            ),
            nn.BatchNorm1d(firstLayerParams["out_channels"]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(firstLayerParams["maxPoolKernel"]),
        )

        self.residualBlocks_time1 = self._generate_residual_blocks(
            **temporalResidualBlockParams1
        )
        self.residualBlocks_time2 = self._generate_residual_blocks(
            **temporalResidualBlockParams2
        )

        if self.integrationMethod == "concat":
            self.integrationChannels = (
                temporalResidualBlockParams1["out_channels"][-1][-1]
                + temporalResidualBlockParams2["out_channels"][-1][-1]
            )
        else:
            self.integrationChannels = temporalResidualBlockParams1["out_channels"][-1][-1]

        self.integrationBlock = nn.Sequential(
            nn.Conv1d(
                in_channels=self.integrationChannels,
                out_channels=self.integrationChannels,
                kernel_size=3,
                padding=1,
                bias=firstLayerParams["bias"],
            ),
            nn.BatchNorm1d(self.integrationChannels),
            nn.Dropout(),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(lastLayerParams["maxPoolSize"]),
            nn.Flatten(),
        )
        self.finalLayer = nn.Sequential(
            nn.Linear(
                in_features=lastLayerParams["maxPoolSize"] * self.integrationChannels,
                out_features=256,
            ),
            nn.Linear(in_features=256, out_features=128),
        )

    def forward(self, x):
        batch_size, nviews, samples = x.shape
        h = x.view(-1, 1, samples)
        res_inputs = self.firstLayer(h)
        temporal_features1 = self.residualBlocks_time1(res_inputs)
        temporal_features2 = self.residualBlocks_time2(res_inputs)

        if self.integrationMethod == "concat":
            linear_inputs = torch.cat((temporal_features1, temporal_features2), dim=1)
        else:
            linear_inputs = temporal_features1 + temporal_features2

        linear_inputs = self.integrationBlock(linear_inputs)
        h = linear_inputs.view(batch_size, nviews, -1)
        if self.avg_embeddings:
            h = h.mean(dim=1, keepdim=True)
        return self.finalLayer(h)

    def _generate_residual_blocks(self, numLayers, in_channels, out_channels, kernel_size, dropout, bias, padding):
        layers = []
        for layer_idx in range(numLayers):
            layers.append(
                TemporalResidualBlock(
                    in_channels=in_channels[layer_idx],
                    out_channels=out_channels[layer_idx],
                    kernel_size=kernel_size[layer_idx],
                    bias=bias,
                    padding=padding[layer_idx],
                    dropout=dropout[layer_idx],
                )
            )
        return nn.Sequential(*layers)


class ModelGroup(nn.Module):
    def __init__(self, parameters, lead_groups, num_classes):
        super().__init__()
        self.lead_groups = lead_groups
        self.n_embeddings = 512
        self.model_g1 = ECG_TemporalNet1D(**parameters)
        self.model_g2 = ECG_TemporalNet1D(**parameters)
        self.model_g1.finalLayer = nn.Identity()
        self.model_g2.finalLayer = nn.Identity()
        self.finalLayer = nn.Linear(self.n_embeddings, num_classes)

    def forward(self, x):
        input1 = x[:, self.lead_groups[0], :]
        input2 = x[:, self.lead_groups[1], :]
        out1 = self.model_g1(input1).mean(dim=1, keepdim=True)
        out2 = self.model_g2(input2).mean(dim=1, keepdim=True)
        output = torch.cat((out1, out2), dim=1)
        output = output.mean(dim=1)
        return self.finalLayer(output)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate
        self.target_rate = 500
        self.target_len = 2500
        self.lead_indices = [0, 1, 6, 7, 8, 9, 10, 11]
        self.model = ModelGroup(
            parameters=TEMPORAL_PARAMS_1D,
            lead_groups=[[0, 1, 6, 7], [2, 3, 4, 5]],
            num_classes=configs.num_class,
        )

        if getattr(configs, "random_initialization", False):
            print("[LGTemporalNet] random_initialization=True -> de novo full fine-tuning.")
        else:
            pretrained_path = getattr(configs, "pretrained_model_path", "")
            if not pretrained_path:
                pretrained_path = os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    "lead_groupings_temporalnet.pth.tar",
                )
            self._load_pretrained(pretrained_path)

    def _load_pretrained(self, pretrained_path):
        print(f"[LGTemporalNet] Loading pretrained weights from {pretrained_path} ...")
        checkpoint = torch.load(pretrained_path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)

        if "model_g1" in state_dict and "model_g2" in state_dict:
            msg1 = self.model.model_g1.load_state_dict(state_dict["model_g1"], strict=False)
            msg2 = self.model.model_g2.load_state_dict(state_dict["model_g2"], strict=False)
            print(
                f"[LGTemporalNet] loaded grouped checkpoint "
                f"(g1 missing={len(msg1.missing_keys)}, unexpected={len(msg1.unexpected_keys)}; "
                f"g2 missing={len(msg2.missing_keys)}, unexpected={len(msg2.unexpected_keys)})."
            )
            return

        model_dict = self.model.state_dict()
        matched = {}
        skipped = []
        for key, value in state_dict.items():
            clean_key = key.replace("module.", "")
            if clean_key.startswith("finalLayer."):
                skipped.append(key)
                continue
            if clean_key in model_dict and model_dict[clean_key].shape == value.shape:
                matched[clean_key] = value
            else:
                skipped.append(key)
        model_dict.update(matched)
        self.model.load_state_dict(model_dict)
        print(f"[LGTemporalNet] loaded {len(matched)} tensors; skipped {len(skipped)}.")

    def _align_input(self, x):
        x = x.transpose(1, 2)
        x = x[:, self.lead_indices, :]
        if self.ecg_sample_rate != self.target_rate:
            x = resampling(
                x,
                sample_rate=self.ecg_sample_rate,
                target_sample_rate=self.target_rate,
            )
        return x.float()

    def forward(self, x):
        x = self._align_input(x)
        return self.model(x)
