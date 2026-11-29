'''
https://github.com/bowang-lab/ECG-FM/blob/main/notebooks/infer_quickstart.ipynb
'''
import torch
import torch.nn as nn
from fairseq_signals.models import build_model_from_checkpoint
from fairseq_signals.models.classification.ecg_transformer_classifier import ECGTransformerClassificationModel
from layers.Pretrained_Alignment import resampling


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.ecg_sample_rate = configs.ecg_sample_rate
        if configs.random_initialization:
            self.encoder: ECGTransformerClassificationModel = build_model_from_checkpoint(checkpoint_path=configs.pretrained_model_path,
                                                                                          from_checkpoint =False)
        else:
            self.encoder: ECGTransformerClassificationModel = build_model_from_checkpoint(checkpoint_path=configs.pretrained_model_path)

        self.lin = nn.Linear(768, configs.num_class)

    def encoder_out_to_emb(self, x):
        return torch.div(x.sum(dim=1), (x != 0).sum(dim=1))


    def forward(self, x):
        x = x.transpose(1,2)
        if self.ecg_sample_rate != 500:
            x = resampling(x, sample_rate=self.ecg_sample_rate, target_sample_rate=500)

        x = self.encoder(source=x, features_only=True)
        x = self.encoder_out_to_emb(x['x'])
        x = self.lin(x)
        return x
