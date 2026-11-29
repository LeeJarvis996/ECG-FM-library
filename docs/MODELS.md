# Models, papers, and pretrained weights

[Home](../README.md) · [Data preparation](DATASETS.md) · [Running experiments](TRAINING.md)

Use the exact `--model` identifier below. The code link beside each model name opens its local adapter; the other columns list the publication venue and year and link to the checkpoint source. Publication venues are abbreviated; preprints are marked explicitly. This repository contains adapter code; obtain checkpoints from the authors' releases.

## Pretrained configurations evaluated in the study (24)

HuBERT small/base and DeepECG-SL/SSL are counted separately, matching the study's 24 pretrained model configurations from 22 studies.

| Model / local adapter | `--model` | Paper / venue | Weights / access |
| --- | --- | --- | --- |
| ECG-FM ([code](../models/ECG_FM_tuned.py)) | `ECG_FM_tuned` | JAMIA Open, 2025 | Hugging Face ([link](https://huggingface.co/wanglab/ecg-fm)) |
| ResNet (Ribeiro) ([code](../models/ResNet1d_ribeiro_diagnosis_tuned.py)) | `ResNet1d_ribeiro_diagnosis_tuned` | Nat. Commun., 2020 | Zenodo ([link](https://zenodo.org/records/3765717)) — original `model.hdf5` |
| ResNet (MERL) ([code](../models/ResNet1d_merl_tuned.py)) | `ResNet1d_merl_tuned` | ICML, 2024 | Author release ([link](https://drive.google.com/drive/folders/13wb4DppUciMn-Y_qC2JRWTbZdz3xX0w2?usp=drive_link)) — ResNet ECG encoder |
| HeartLang ([code](../models/Heartlang_tuned.py)) | `Heartlang_tuned` | ICLR, 2025 | Hugging Face ([link](https://huggingface.co/PKUDigitalHealth/HeartLang)) |
| HuBERT-ECG (small) ([code](../models/HuBERT_tuned.py)) | `HuBERT_small_tuned` | medRxiv (preprint), 2024 | Hugging Face: small ([link](https://huggingface.co/Edoardo-Coppola/hubert-ecg-small)) |
| HuBERT-ECG (base) ([code](../models/HuBERT_tuned.py)) | `HuBERT_base_tuned` | medRxiv (preprint), 2024 | Hugging Face: base ([link](https://huggingface.co/Edoardo-Coppola/hubert-ecg-base)) |
| ECGFounder ([code](../models/ECGFounder_tuned.py)) | `ECGFounder` | NEJM AI, 2025 | Hugging Face ([link](https://huggingface.co/PKUDigitalHealth/ECGFounder)) |
| PCLR ([code](../models/PCLR.py)) | `PCLR` | PLOS Comput. Biol., 2022 | Author weights ([link](https://github.com/broadinstitute/ml4h/blob/master/model_zoo/PCLR/PCLR.h5)) — Git LFS, Keras HDF5 |
| CSFM (base in the study) ([code](../models/CSFM.py)) | `CSFM` | Nat. Mach. Intell., 2026 | Request from authors ([link](https://github.com/guxiao0822/Cardiac-Sensing-FM#-download-the-pretrained-model-weights)); see below |
| ECGFM-KED ([code](../models/XResNet1d101_ked.py)) | `XResNet1d101_ked` | Cell Rep. Med., 2024 | Zenodo ([link](https://zenodo.org/records/14881564)) |
| ViT (ECGFlow) ([code](../models/ViT1d_ecgflow.py)) | `ViT1d_ecgflow` | NEJM AI, 2025 | Hugging Face: SSL encoder ([link](https://huggingface.co/4dm-labs/1dvit_base_patch50_5000.ssl_mimic)) |
| CE-SSL ([code](../models/CE_SSL.py)) | `CE_SSL` | arXiv (preprint), 2024 | Base ([link](https://github.com/KAZABANA/CE-SSL/tree/main/pretrained_checkpoint)) · Medium/large ([link](https://huggingface.co/KAZABANA/Foundation-Models-for-ECG-classification)) |
| DeepECG-SL ([code](../models/DeepECG_SL_tuned.py)) | `DeepECG_SL_tuned` | Eur. Heart J., 2026 | Hugging Face: SL tunable ([link](https://huggingface.co/heartwise/EfficientNetV2_SL_Model_Tunable)) — `sl_model.h5` |
| DeepECG-SSL ([code](../models/DeepECG_SSL_tuned.py)) | `DeepECG_SSL_tuned` | Eur. Heart J., 2026 | Hugging Face: SSL pretrained ([link](https://huggingface.co/heartwise/SSL_Pretrained_model)) |
| ST-MEM ([code](../models/ST_mem.py)) | `ST_mem` | ICLR, 2024 | Encoder checkpoint ([link](https://drive.google.com/file/d/1E7J-A1HqWa2f08T6Sfk5uWk-_CFJhOYQ/view?usp=share_link)) |
| LFBT ([code](../models/LFBT.py)) | `LFBT` | Inf. Fusion, 2025 | Author checkpoint directory ([link](https://github.com/Aiwiscal/ECG_SSL_LFBT/tree/main/checkpoint)) |
| FSL-ECGQA ([code](../models/FSL_ECGQA.py)) | `FSL_ECGQA` | CHIL, 2025 | Hugging Face ([link](https://huggingface.co/jialucode/FSL_ECG_QA_Model)) — `checkpoint_ecg.pt`; access conditions apply |
| ECG-JEPA (multi-block) ([code](../models/ECG_JEPA.py)) | `ECG_JEPA_multiblock` | Neural Netw., 2027 | Multi-block checkpoint ([link](https://drive.google.com/file/d/1gMOT4xjQQg0GZkY1iE6NuDzua4ALw00l/view?usp=drive_link)) |
| MELP ([code](../models/MELP_tuned.py)) | `MELP_tuned` | ICML, 2025 | Author ECG encoder ([link](https://huggingface.co/fuyingw/MELP_Encoder)) |
| SuPreME ([code](../models/SuPreME_tuned.py)) | `SuPreME_tuned` | EMNLP Findings, 2025 | Hugging Face ([link](https://huggingface.co/mingscai/SuPreME)) |
| CLEAR-HUG ([code](../models/CLEAR_HUG_tuned.py)) | `CLEAR_HUG_tuned` | AAAI, 2026 | Author checkpoint ([link](https://drive.google.com/file/d/1GtIOTkkPb8xSpj4NI_Db1-4BC9WaNRTO/view?usp=sharing)) |
| ECG-Fyler ([code](../models/ECG_Fyler_tuned.py)) | `ECG_Fyler_tuned` | medRxiv (preprint), 2026 | Official v1.0 release ([link](https://github.com/cavalab/ecg-fyler/releases/tag/v1.0)) — `ECG_Fyler.ckpt` |
| LGTemporalNet ([code](../models/LGTemporalNet_tuned.py)) | `LGTemporalNet_tuned` | Heart Rhythm O2, 2026 | Grouped-lead checkpoint ([link](https://github.com/Deekshith-Dade/ecg-contrastive/tree/main/checkpoints)) — `lead_groupings_temporalnet.pth.tar` |
| xECG ([code](../models/xECG_tuned.py)) | `xECG_tuned` | npj Digit. Med., 2026 | Hugging Face ([link](https://huggingface.co/riccardolunelli/xECG_base_model_v1)) |

## Non-pretrained baselines (5)

These models use randomly initialized weights. Their ECG architectures follow [Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL](https://doi.org/10.1109/JBHI.2020.3022989), with additional architecture references linked below.

| Model / local adapter | `--model` | Paper / venue | Weights / access |
| --- | --- | --- | --- |
| LSTM ([code](../models/LSTM_2020.py)) | `LSTM` | IEEE JBHI, 2021 | Not applicable; trained from scratch |
| ResNet (Wang) ([code](../models/ResNet1d_wang_2020.py)) | `ResNet1d_wang` | IJCNN, 2017 | Not applicable; trained from scratch |
| InceptionTime ([code](../models/Inception1d.py)) | `InceptionTime` | Data Min. Knowl. Discov., 2020 | Not applicable; trained from scratch |
| XResNet1d101 ([code](../models/XResNet1d101_2020.py)) | `XResNet1d101` | IEEE JBHI, 2021 | Not applicable; trained from scratch |
| Bidirectional LSTM ([code](../models/LSTM_2020.py)) | `biLSTM` | IEEE JBHI, 2021 | Not applicable; trained from scratch |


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
