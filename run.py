import argparse
import os
import sys

import torch
import torch.backends
from exp.exp_classification import Exp_Classification
from utils.print_args import print_args
import random
import numpy as np
print(torch.__version__)
print(torch.cuda.is_available())

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='ECG classification benchmark',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    # basic config
    parser.add_argument('--task_name', type=str, default='classification',
                        help='task name, options:[classification, few_shot_classification]')
    parser.add_argument('--ecg_sample_rate', type=int, default=500,
                        help='sampling rate of the loaded ECG waveform in Hz, before model-specific resampling:\n'
                             '  CODE-2 (code2-66 / code2-sex): 400\n'
                             '  Echonext (EchoNext): 250\n'
                             '  PTB-XL: 100 (records100) or 500 (records500)\n'
                             '  CPSC2018: 500 for original signals, 100 for downsampled inputs\n'
                             '  CSN: 500\n'
                             'Must match the actual input files; this option does not resample every dataset loader.')
    parser.add_argument('--is_training', action='store_true', help='train before evaluating')
    parser.add_argument('--model', type=str, default= 'LSTM',
                        help='from scratch (non-pretrained baseline):\n'
                             '  LSTM\n'
                             '  ResNet1d_wang\n'
                             '  InceptionTime\n'
                             '  XResNet1d101\n'
                             '  biLSTM\n'
                             'ECG foundation model:\n'
                             '  ECG_FM_tuned\n'
                             '  ResNet1d_ribeiro_diagnosis_tuned\n'
                             '  ResNet1d_merl_tuned\n'
                             '  Heartlang_tuned\n'
                             '  HuBERT_small_tuned\n'
                             '  HuBERT_base_tuned\n'
                             '  ECGFounder\n'
                             '  PCLR\n'
                             '  CPC\n'
                             '  CSFM\n'
                             '  XResNet1d101_ked\n'
                             '  ViT1d_ecgflow\n'
                             '  CE_SSL\n'
                             '  DeepECG_SL_tuned\n'
                             '  DeepECG_SSL_tuned\n'
                             '  ST_mem\n'
                             '  LFBT\n'
                             '  FSL_ECGQA\n'
                             '  ECG_JEPA_multiblock\n'
                             '  MELP_tuned\n'
                             '  SuPreME_tuned\n'
                             '  CLEAR_HUG_tuned\n'
                             '  ECG_Fyler_tuned\n'
                             '  LGTemporalNet_tuned\n'
                             '  xECG_tuned')
    # data loader
    parser.add_argument('--data', type=str, required=True,
                        help='dataset type: [PTB-XL, CPSC2018, CSN, Echonext, CODE-2]; CODE-2 implementation pending public data release')
    parser.add_argument('--data_sub', type=str, default=None,
                        help='dataset task identifier; CODE-2: code2-66 (disease classification, default) or code2-sex (sex classification); PTB-XL inherits --model_id; other datasets default to CSN')
    parser.add_argument('--model_id', type=str, default=None,
                        help='dataset subset identifier used by applicable data loaders')
    parser.add_argument('--root_path', type=str, default='', help='path to the dataset root directory')
    parser.add_argument('--data_path', type=str, default='',
                        help='path to data or metadata; for CSN, the directory containing MERL chapman_train.csv, chapman_val.csv, and chapman_test.csv (default: <root_path>/merl_splits)')
    parser.add_argument('--output_path', type=str, default='', help='path to the output directory')

    # few-shot learning
    parser.add_argument('--train_ratio', type=float, default=1,
                        help='task name, options:[0.01, 0.1, 1.]')
    parser.add_argument('--pretrained_model_path', type=str, default='', help='path to the pretrained model checkpoint')
    parser.add_argument("--random_initialization", action='store_true')

    # model define
    parser.add_argument('--enc_in', type=int, default=12, help='encoder input size')

    # optimization
    parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
    parser.add_argument('--train_epochs', type=int, default=100, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='optimizer learning rate')
    parser.add_argument('--output_bias', action='store_true',
                        help='initialize classifier output biases from training-label prevalence to help stabilize early training (default: disabled)')
    parser.add_argument('--early_stop_metric', type=str, default='auroc', choices=['auroc', 'loss'],
                        help='metric used for early stopping: auroc maximizes validation macro AUROC, loss minimizes validation BCE')
    parser.add_argument('--threshold_selection', type=str, default='f1', choices=['youden', 'f1'],
                        help='class-specific threshold selection on validation: youden or f1')

    # GPU
    parser.add_argument('--use_gpu', action='store_true', help="use GPU if available")
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')  # cuda or mps
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # Random seed
    parser.add_argument('--seed', type=int, default=2025,
                        help='randomization seed; benchmark seeds: 703328 521173 862102 528089 594293')
    parser.add_argument('--fix_seed', action='store_true', help='fix random seeds')
    args = parser.parse_args()

    if args.data_sub is None:
        if args.data == 'PTB-XL' and args.model_id is not None:
            args.data_sub = args.model_id
        else:
            args.data_sub = 'code2-66' if args.data == 'CODE-2' else 'CSN'
    if args.data == 'CODE-2' and args.data_sub not in {'code2-66', 'code2-sex'}:
        parser.error('--data_sub for CODE-2 must be code2-66 or code2-sex')


    if args.fix_seed:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print('Using GPU')
    else:
        if hasattr(torch.backends, "mps"):
            args.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        else:
            args.device = torch.device("cpu")
        print('Using cpu or mps')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    if  args.task_name == 'classification' or args.task_name == 'few_shot_classification':
        Exp = Exp_Classification
    else:
        raise ValueError('task name not found.')

    setting = '{}_{}_{}_{}_{}_{}_{}'.format(
        args.data,
        args.data_sub,
        args.train_ratio,
        args.model,
        args.seed,
        args.random_initialization,
        args.learning_rate
    )
    if args.output_bias:
        setting += '_output_bias'
    result_path = os.path.join(args.output_path, args.task_name, setting)
    if os.path.exists(result_path):
        print(f'Result already exists, skip this run: {result_path}')
        sys.exit(0)

    if args.is_training:
        exp = Exp(args)  # set experiments

        print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
        exp.train(setting)

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting)
        if args.gpu_type == 'mps':
            torch.backends.mps.empty_cache()
        elif args.gpu_type == 'cuda':
            torch.cuda.empty_cache()
    else:
        exp = Exp(args)  # set experiments

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        if args.gpu_type == 'mps':
            torch.backends.mps.empty_cache()
        elif args.gpu_type == 'cuda':
            torch.cuda.empty_cache()
