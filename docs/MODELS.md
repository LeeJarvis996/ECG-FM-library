# Models, papers, and pretrained weights

[Home](../README.md) · [Data preparation](DATASETS.md) · [Running experiments](TRAINING.md)

Use the exact `--model` identifier below. Each model name links to its local adapter; the other columns link to the original publication, author code, and checkpoint source. This repository contains adapter code; obtain checkpoints from the authors' releases.

## Pretrained configurations evaluated in the study (24)

HuBERT small/base and DeepECG-SL/SSL are counted separately, matching the study's 24 pretrained model configurations from 22 studies.

| Model / local adapter | `--model` | Paper | Author code | Weights / access |
| --- | --- | --- | --- | --- |
| [ECG-FM](../models/ECG_FM_tuned.py) | `ECG_FM_tuned` | [Paper](https://doi.org/10.1093/jamiaopen/ooaf122) | [Code](https://github.com/bowang-lab/ECG-FM) | [Hugging Face](https://huggingface.co/wanglab/ecg-fm) |
| [ResNet (Ribeiro)](../models/ResNet1d_ribeiro_diagnosis_tuned.py) | `ResNet1d_ribeiro_diagnosis_tuned` | [Paper](https://doi.org/10.1038/s41467-020-15432-4) | [Code](https://github.com/antonior92/automatic-ecg-diagnosis) | [Zenodo](https://zenodo.org/records/3765717) — original `model.hdf5` |
| [ResNet (MERL)](../models/ResNet1d_merl_tuned.py) | `ResNet1d_merl_tuned` | [Paper](https://arxiv.org/abs/2403.06659) | [Code](https://github.com/cheliu-computation/MERL-ICML2024) | [Author release](https://drive.google.com/drive/folders/13wb4DppUciMn-Y_qC2JRWTbZdz3xX0w2?usp=drive_link) — ResNet ECG encoder |
| [HeartLang](../models/Heartlang_tuned.py) | `Heartlang_tuned` | [Paper](https://openreview.net/forum?id=6Hz1Ko087B) | [Code](https://github.com/PKUDigitalHealth/HeartLang) | [Hugging Face](https://huggingface.co/PKUDigitalHealth/HeartLang) |
| [HuBERT-ECG (small)](../models/HuBERT_tuned.py) | `HuBERT_small_tuned` | [Paper](https://doi.org/10.1101/2024.11.14.24317328) | [Code](https://github.com/Edoar-do/HuBERT-ECG) | [Hugging Face: small](https://huggingface.co/Edoardo-Coppola/hubert-ecg-small) |
| [HuBERT-ECG (base)](../models/HuBERT_tuned.py) | `HuBERT_base_tuned` | [Paper](https://doi.org/10.1101/2024.11.14.24317328) | [Code](https://github.com/Edoar-do/HuBERT-ECG) | [Hugging Face: base](https://huggingface.co/Edoardo-Coppola/hubert-ecg-base) |
| [ECGFounder](../models/ECGFounder_tuned.py) | `ECGFounder` | [Paper](https://arxiv.org/abs/2410.04133) | [Code](https://github.com/PKUDigitalHealth/ECGFounder) | [Hugging Face](https://huggingface.co/PKUDigitalHealth/ECGFounder) |
| [PCLR](../models/PCLR.py) | `PCLR` | [Paper](https://doi.org/10.1371/journal.pcbi.1009862) | [Code](https://github.com/broadinstitute/ml4h/tree/master/model_zoo/PCLR) | [Author weights](https://github.com/broadinstitute/ml4h/blob/master/model_zoo/PCLR/PCLR.h5) — Git LFS, Keras HDF5 |
| [CSFM (base in the study)](../models/CSFM.py) | `CSFM` | [Paper](https://doi.org/10.1038/s42256-026-01180-5) | [Code](https://github.com/guxiao0822/Cardiac-Sensing-FM) | [Request from authors](https://github.com/guxiao0822/Cardiac-Sensing-FM#-download-the-pretrained-model-weights); see below |
| [ECGFM-KED](../models/XResNet1d101_ked.py) | `XResNet1d101_ked` | [Paper](https://doi.org/10.1016/j.xcrm.2024.101875) | [Code](https://github.com/control-spiderman/ECGFM-KED) | [Zenodo](https://zenodo.org/records/14881564) |
| [ViT (ECGFlow)](../models/ViT1d_ecgflow.py) | `ViT1d_ecgflow` | [Paper](https://doi.org/10.1056/AIoa2500164) | [Code](https://github.com/4dm-labs/ecgflow) | [Hugging Face: SSL encoder](https://huggingface.co/4dm-labs/1dvit_base_patch50_5000.ssl_mimic) |
| [CE-SSL](../models/CE_SSL.py) | `CE_SSL` | [Paper](https://arxiv.org/abs/2406.14377) | [Code](https://github.com/KAZABANA/CE-SSL) | [Base](https://github.com/KAZABANA/CE-SSL/tree/main/pretrained_checkpoint) · [Medium/large](https://huggingface.co/KAZABANA/Foundation-Models-for-ECG-classification) |
| [DeepECG-SL](../models/DeepECG_SL_tuned.py) | `DeepECG_SL_tuned` | [Paper](https://doi.org/10.1093/eurheartj/ehaf1119) | [Code](https://github.com/HeartWise-AI/DeepECG_Docker) | [Hugging Face: SL tunable](https://huggingface.co/heartwise/EfficientNetV2_SL_Model_Tunable) — `sl_model.h5` |
| [DeepECG-SSL](../models/DeepECG_SSL_tuned.py) | `DeepECG_SSL_tuned` | [Paper](https://doi.org/10.1093/eurheartj/ehaf1119) | [Code](https://github.com/HeartWise-AI/DeepECG_Docker) | [Hugging Face: SSL pretrained](https://huggingface.co/heartwise/SSL_Pretrained_model) |
| [ST-MEM](../models/ST_mem.py) | `ST_mem` | [Paper](https://openreview.net/forum?id=WcOohbsF4H) | [Code](https://github.com/vuno/ST-MEM) | [Encoder checkpoint](https://drive.google.com/file/d/1E7J-A1HqWa2f08T6Sfk5uWk-_CFJhOYQ/view?usp=share_link) |
| [LFBT](../models/LFBT.py) | `LFBT` | [Paper](https://doi.org/10.1016/j.inffus.2024.102698) | [Code](https://github.com/Aiwiscal/ECG_SSL_LFBT) | [Author checkpoint directory](https://github.com/Aiwiscal/ECG_SSL_LFBT/tree/main/checkpoint) |
| [FSL-ECGQA](../models/FSL_ECGQA.py) | `FSL_ECGQA` | [Paper](https://proceedings.mlr.press/v287/tang25a.html) | [Code](https://github.com/Tang-Jia-Lu/FSL_ECG_QA) | [Hugging Face](https://huggingface.co/jialucode/FSL_ECG_QA_Model) — `checkpoint_ecg.pt`; access conditions apply |
| [ECG-JEPA (multi-block)](../models/ECG_JEPA.py) | `ECG_JEPA_multiblock` | [Paper](https://arxiv.org/abs/2410.08559) | [Code](https://github.com/sehunfromdaegu/ECG_JEPA) | [Multi-block checkpoint](https://drive.google.com/file/d/1gMOT4xjQQg0GZkY1iE6NuDzua4ALw00l/view?usp=drive_link) |
| [MELP](../models/MELP_tuned.py) | `MELP_tuned` | [Paper](https://arxiv.org/abs/2506.21803) | [Code](https://github.com/HKU-MedAI/MELP) | [Author ECG encoder](https://huggingface.co/fuyingw/MELP_Encoder) |
| [SuPreME](../models/SuPreME_tuned.py) | `SuPreME_tuned` | [Paper](https://arxiv.org/abs/2502.19668) | [Code](https://github.com/mingscai/SuPreME) | [Hugging Face](https://huggingface.co/mingscai/SuPreME) |
| [CLEAR-HUG](../models/CLEAR_HUG_tuned.py) | `CLEAR_HUG_tuned` | [Paper](https://arxiv.org/abs/2512.24002) | [Code](https://github.com/Ashespt/CLEAR-HUG) | [Author checkpoint](https://drive.google.com/file/d/1GtIOTkkPb8xSpj4NI_Db1-4BC9WaNRTO/view?usp=sharing) |
| [ECG-Fyler](../models/ECG_Fyler_tuned.py) | `ECG_Fyler_tuned` | [Paper](https://doi.org/10.64898/2026.05.26.26354128) | [Code](https://github.com/cavalab/ecg-fyler) | [Official v1.0 release](https://github.com/cavalab/ecg-fyler/releases/tag/v1.0) — `ECG_Fyler.ckpt` |
| [LGTemporalNet](../models/LGTemporalNet_tuned.py) | `LGTemporalNet_tuned` | [Paper](https://doi.org/10.1016/j.hroo.2026.01.016) | [Code](https://github.com/Deekshith-Dade/ecg-contrastive) | [Grouped-lead checkpoint](https://github.com/Deekshith-Dade/ecg-contrastive/tree/main/checkpoints) — `lead_groupings_temporalnet.pth.tar` |
| [xECG](../models/xECG_tuned.py) | `xECG_tuned` | [Paper](https://arxiv.org/abs/2509.10151) | [Code](https://github.com/dlaskalab/bench-xecg) | [Hugging Face](https://huggingface.co/riccardolunelli/xECG_base_model_v1) |

## Non-pretrained baselines (5)

These models use randomly initialized weights. Their ECG architectures follow [Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL](https://doi.org/10.1109/JBHI.2020.3022989), with additional architecture references linked below.

| Model / local adapter | `--model` | Paper | Author code | Weights / access |
| --- | --- | --- | --- | --- |
| [LSTM](../models/LSTM_2020.py) | `LSTM` | [Paper](https://doi.org/10.1109/JBHI.2020.3022989) | [Code](https://github.com/helme/ecg_ptbxl_benchmarking) | Not applicable; trained from scratch |
| [ResNet (Wang)](../models/ResNet1d_wang_2020.py) | `ResNet1d_wang` | [Paper](https://arxiv.org/abs/1611.06455) | [Code](https://github.com/helme/ecg_ptbxl_benchmarking) | Not applicable; trained from scratch |
| [InceptionTime](../models/Inception1d.py) | `InceptionTime` | [Paper](https://arxiv.org/abs/1909.04939) | [Code](https://github.com/hfawaz/InceptionTime) | Not applicable; trained from scratch |
| [XResNet1d101](../models/XResNet1d101_2020.py) | `XResNet1d101` | [Paper](https://doi.org/10.1109/JBHI.2020.3022989) | [Code](https://github.com/helme/ecg_ptbxl_benchmarking) | Not applicable; trained from scratch |
| [Bidirectional LSTM](../models/LSTM_2020.py) | `biLSTM` | [Paper](https://doi.org/10.1109/JBHI.2020.3022989) | [Code](https://github.com/helme/ecg_ptbxl_benchmarking) | Not applicable; trained from scratch |


## Checkpoint placement and formats

Keep checkpoints under the suggested `../pretrained/<model-name>/` directory, or choose another location with `--pretrained_model_path`. Keep each checkpoint's original accompanying files. For example:

```text
pretrained/
  ecg-fm/
    mimic_iv_ecg_physionet_pretrained.pt
  hubert-small/
    model.safetensors
    config.json
  ecg-fyler/
    ECG_Fyler.ckpt
```

- **ECG-FM:** select the SSL pretraining checkpoint `mimic_iv_ecg_physionet_pretrained.pt` for pretrained-encoder adaptation.
- **HuBERT-ECG:** the adapter reads `model.safetensors` and `config.json` from the same directory.
- **ResNet (Ribeiro):** the adapter loads the original Keras `model.hdf5` and transfers weights into its PyTorch architecture.
- **PCLR:** obtain the full Git LFS `PCLR.h5` file. Its adapter loads the Keras HDF5 weights directly using h5py.
- **DeepECG-SL:** despite the `.h5` filename, the tunable `sl_model.h5` release is a PyTorch checkpoint; use the linked SL tunable release.
- **FSL-ECGQA:** use the authors' `checkpoint_ecg.pt` ECG-encoder checkpoint. LLM and meta-mapper weights are not needed for this ECG-only benchmark.
- **ECG-JEPA:** use the **multi-block masking** checkpoint for `ECG_JEPA_multiblock`.
- **LGTemporalNet:** use `lead_groupings_temporalnet.pth.tar` for the grouped-lead adapter.
- **ECG-Fyler:** download `ECG_Fyler.ckpt` from the [official v1.0 release](https://github.com/cavalab/ecg-fyler/releases/tag/v1.0).
- **xECG:** its adapter requires `xlstm==2.0.4`; retain the files belonging to the released base-model checkpoint.

See [environment setup](TRAINING.md#environment) for dependencies. Input sampling rate, duration, lead selection, and model-specific transformations are handled by the corresponding adapter.

## Attribution

Please cite the relevant original publications when using these models and follow the terms attached to each author repository and checkpoint. For multimodal foundation models, this benchmark adapts the ECG encoder to the shared classification interface.
