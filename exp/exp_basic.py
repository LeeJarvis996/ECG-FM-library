import os
import torch

from models import  \
    Inception1d, LSTM_2020, XResNet1d101_2020, ResNet1d_merl_tuned, ResNet1d_wang_2020, \
    Heartlang_tuned, ResNet1d_ribeiro_diagnosis_tuned, HuBERT_tuned, \
    ECGFounder_tuned, PCLR, CPC, CSFM, ECG_FM_tuned, XResNet1d101_ked, ViT1d_ecgflow, CE_SSL, \
    DeepECG_SL_tuned, DeepECG_SSL_tuned, ST_mem, LFBT, FSL_ECGQA, ECG_JEPA, MELP_tuned, \
    SuPreME_tuned, CLEAR_HUG_tuned, ECG_Fyler_tuned, LGTemporalNet_tuned, xECG_tuned

class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            # DNNs trained from scratch
            "LSTM": LSTM_2020,
            "ResNet1d_wang": ResNet1d_wang_2020,
            "InceptionTime": Inception1d,
            "XResNet1d101": XResNet1d101_2020,
            "biLSTM": LSTM_2020,

            # ECG foundation models
            "ECG_FM_tuned": ECG_FM_tuned,
            "ResNet1d_ribeiro_diagnosis_tuned": ResNet1d_ribeiro_diagnosis_tuned,
            "ResNet1d_merl_tuned": ResNet1d_merl_tuned,
            "Heartlang_tuned": Heartlang_tuned,
            "HuBERT_small_tuned": HuBERT_tuned,
            "HuBERT_base_tuned": HuBERT_tuned,
            "ECGFounder": ECGFounder_tuned,
            "PCLR": PCLR,
            "CPC": CPC,
            "CSFM": CSFM,
            "XResNet1d101_ked": XResNet1d101_ked,
            "ViT1d_ecgflow": ViT1d_ecgflow,
            "CE_SSL": CE_SSL,
            "DeepECG_SL_tuned": DeepECG_SL_tuned,
            "DeepECG_SSL_tuned": DeepECG_SSL_tuned,
            "ST_mem": ST_mem,
            "LFBT": LFBT,
            "FSL_ECGQA": FSL_ECGQA,
            "ECG_JEPA_multiblock": ECG_JEPA,
            "MELP_tuned": MELP_tuned,
            "SuPreME_tuned": SuPreME_tuned,
            "CLEAR_HUG_tuned": CLEAR_HUG_tuned,
            "ECG_Fyler_tuned": ECG_Fyler_tuned,
            "LGTemporalNet_tuned": LGTemporalNet_tuned,
            "xECG_tuned": xECG_tuned
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)
        self.threshold = 0

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu and self.args.gpu_type == 'cuda':
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        elif self.args.use_gpu and self.args.gpu_type == 'mps':
            device = torch.device('mps')
            print('Use GPU: mps')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
