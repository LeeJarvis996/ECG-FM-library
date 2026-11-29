"""
HuBERT  (HuBERT-ECG: a self-supervised foundation model for broad and scalable cardiac applications)

Reference
- Code  : https://github.com/Edoar-do/HuBERT-ECG
"""

import torch
import torch.nn as nn
from models.HuBERT import HuBERTECG, HuBERTECGConfig, HubertConfig, HuBERTClassification
import numpy as np
from layers.Pretrained_Alignment import resampling
from scipy import signal
from safetensors.torch import load_file
import json
import os

class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.model_dropout_mult = 2
        self.vocab_size = configs.num_class
        self.configs = configs
        self.finetuning_layerdrop = 0.1 if self.configs.model != 'HuBERT_small_tuned' else 0
        self.dropout_dynamic_reg_factor = 0.05
        self.ecg_sample_rate = configs.ecg_sample_rate

        if configs.random_initialization:
            self.random_initialization()
        else:
            self.pretrained_initialization(configs.pretrained_model_path)

    def random_initialization(self):
        ### size model hyperparams ###
        if self.configs.model == "HuBERT_base_tuned":
            hidden_size = 768
            num_hidden_layers = 12
            num_attention_heads = 12
            intermediate_size = 3072
            classifier_proj_size = 256
        elif self.configs.model == "HuBERT_large_tuned":
            hidden_size = 960
            num_hidden_layers = 16
            num_attention_heads = 12
            intermediate_size = 3840
            classifier_proj_size = 512
        elif self.configs.model == 'HuBERT_small_tuned':
            hidden_size = 512
            num_hidden_layers = 8
            num_attention_heads = 8
            intermediate_size = 2048
            classifier_proj_size = 256
        else:
            raise ValueError(f"Model not supported")

        conv_kernel = (10, 3, 3, 2, 2)
        conv_stride = (4, 2, 2, 2, 2)
        conv_dim = (512, 512, 512, 512, 512)

        config = HuBERTECGConfig(
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            mask_time_prob=0.0,
            classifier_proj_size=classifier_proj_size,
            layerdrop=self.finetuning_layerdrop,
            conv_kernel=conv_kernel,
            conv_stride=conv_stride,
            conv_dim=conv_dim,
            mask_time_length=1,
            hidden_dropout=0.1 + self.dropout_dynamic_reg_factor * self.model_dropout_mult,
            activation_dropout=0.1 + self.dropout_dynamic_reg_factor * self.model_dropout_mult,
            attention_dropout=0.1 + self.dropout_dynamic_reg_factor * self.model_dropout_mult,
            feat_proj_dropout=0 + self.dropout_dynamic_reg_factor * self.model_dropout_mult,
            final_dropout=0.1 + self.dropout_dynamic_reg_factor * self.model_dropout_mult,
        )  # + other default params

        self.hubert = HuBERTECG(config)

        self.hubert = HuBERTClassification(self.hubert,
                                      num_labels=self.vocab_size,
                                      classifier_hidden_size=None,
                                      use_label_embedding=False
                                      )


    def pretrained_initialization(self, pretrained_weight_path):
        if self.configs.model == 'HuBERT_small_tuned':
            transformer_blocks_to_unfreeze = 8
        elif self.configs.model == 'HuBERT_base_tuned':
            transformer_blocks_to_unfreeze = 12
        elif self.configs.model == 'HuBERT_large_tuned':
            transformer_blocks_to_unfreeze = 16

        state_dict = load_file(pretrained_weight_path)
        pretrained_dir = os.path.dirname(pretrained_weight_path)
        config_path = os.path.join(pretrained_dir, "config.json")
        with open(config_path, "r") as f:
            config = json.load(f)

        print(config)
        config = HuBERTECGConfig(**config)
        config.layerdrop = self.finetuning_layerdrop
        pretrained_hubert = HuBERTECG(config)

        # restore original p-dropout or set multipliers
        for name, module in pretrained_hubert.named_modules():
            if 'dropout' in name:
                module.p = 0.1 + self.dropout_dynamic_reg_factor * self.model_dropout_mult

        self.hubert = HuBERTClassification(pretrained_hubert, num_labels=self.vocab_size,
                                      classifier_hidden_size=None,
                                      use_label_embedding=False)

        self.hubert.hubert_ecg.load_state_dict(state_dict, strict=False)

        self.hubert.set_transformer_blocks_trainable(
            n_blocks=transformer_blocks_to_unfreeze)  # makes trainable only the last n_blocks of the transformer encoder
        self.hubert.set_feature_extractor_trainable(False)  # frozen by default

    def input_align(self, x):
        samples_in_5_seconds_at_500hz = 2500
        downsampling_factor = 5
        processed_input = []
        processed_mask = []
        for ecg in x.cpu().detach().numpy():
            start = np.random.randint(0, ecg.shape[1] - samples_in_5_seconds_at_500hz + 1)
            ecg = ecg[:, start:start+samples_in_5_seconds_at_500hz]
            mask = np.isnan(ecg)
            ecg = np.where(mask, ecg[~mask].mean(), ecg)
            # flatten the leads
            ecg = ecg.reshape(-1)  # (12*SAMPLES_IN_5_SECONDS_AT_500HZ,)
            ecg = signal.decimate(ecg, downsampling_factor)

            attention_mask = self.compute_attention_mask_for_padding(ecg)

            processed_input.append(ecg)
            processed_mask.append(attention_mask)

        processed_input = torch.from_numpy(np.stack(processed_input)).float()     # shape: (B, L)
        processed_mask = torch.from_numpy(np.stack(processed_mask)).float()       # shape: (B, L)
        return processed_input, processed_mask

    def compute_attention_mask_for_padding(self, array):
        array = array.reshape(12, -1)     # 12 x SAMPLES_IN_5_SECONDS_AT_500HZ
        for index in range(array.shape[1]):
            if np.any(array[:, index]):
                break
        start = index
        for index in range(array.shape[1]-1, -1, -1):
            if np.any(array[:, index]):
                break
        end = index
        attention_mask = np.zeros(array.shape[1])
        attention_mask[start:end+1] = 1
        attention_mask = np.repeat([attention_mask], 12, axis=0)
        attention_mask = np.concatenate(attention_mask, axis=0)
        return attention_mask

    def forward(self, x):
        device = x.device
        x = x.transpose(1,2)
        if self.ecg_sample_rate != 500:
            x = resampling(x, sample_rate=self.ecg_sample_rate, target_sample_rate=500)
        x, mask = self.input_align(x)
        x, mask = x.to(device), mask.to(device)
        logits, _ = self.hubert(x, attention_mask=mask, output_attentions=False, output_hidden_states=False,
                               return_dict=True)
        return logits


