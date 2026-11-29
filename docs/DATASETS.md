# Data preparation

[Home](../README.md) · [Models and checkpoints](MODELS.md) · [Running experiments](TRAINING.md)

Download and extract the original data, then pass its extracted directory to `--root_path`. For CSN, also download MERL's three published split CSVs as described below. Loading, label construction, splitting, length alignment, and the stated preprocessing are handled in `data_provider/data_loader.py`; no notebook, waveform-conversion command, prepared NPY array, or manual cache directory is required. The data directories are read only. The loaders keep metadata and training-standardization statistics in memory within the running process. Dataset records, annotations, and third-party split CSVs are downloaded separately and are not included in this repository.

## EchoNext-Mini

Obtain access to [EchoNext v1.1.1 on PhysioNet](https://physionet.org/content/echonext/1.1.1/), then download and extract the official metadata and split waveform files:

```text
echonext/
  EchoNext_metadata_100k.csv
  EchoNext_train_waveforms.npy
  EchoNext_val_waveforms.npy
  EchoNext_test_waveforms.npy
```

Use `--data Echonext --ecg_sample_rate 250` and point `--root_path` to this directory. The loader also accepts the lowercase metadata filename `echonext_metadata_100k.csv`; `--data_path` may point directly to the metadata CSV when stored separately.

The official arrays contain 10-second, 12-lead signals at 250 Hz, with shape `[N, 1, 2500, 12]`. CSV rows within each split must retain their original order to align with the arrays. The loader uses the 11 component screening labels, keeps the official patient-disjoint train/validation/test split, and excludes `no_split` records. It uses a read-only memory map and applies no additional filtering, normalization, resampling, or cropping. The released waveforms already incorporate the dataset providers' preprocessing; see the [dataset description](https://physionet.org/content/echonext/1.1.1/) and [EchoNext-Mini paper](https://doi.org/10.1056/AIdbp2500516).

Few-shot runs sample training patients using `--seed`, retaining every training ECG belonging to the selected patients. Validation and test stay fixed.

```bash
python run.py --data Echonext --root_path ../datasets/echonext \
  --output_path ../results --ecg_sample_rate 250 \
  --model LSTM --is_training --fix_seed --seed 703328
```

## PTB-XL

Download [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), including `ptbxl_database.csv`, `scp_statements.csv`, and the `.hea`/`.dat` pairs in `records100/` or `records500/`. Use `--ecg_sample_rate 100` or `500` to match that official waveform directory. The loader does not resample one PTB-XL release into the other.

```text
ptb-xl/
  ptbxl_database.csv
  scp_statements.csv
  records100/     # needed for --ecg_sample_rate 100
  records500/     # needed for --ecg_sample_rate 500
```

Label aggregation, official folds, and training standardization follow [helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking), particularly [code/utils/utils.py](https://github.com/helme/ecg_ptbxl_benchmarking/blob/master/code/utils/utils.py). Cite [Wagner et al., Scientific Data (2020)](https://doi.org/10.1038/s41597-020-0495-6) for the dataset and [Strodthoff et al.](https://doi.org/10.1109/JBHI.2020.3022989) for the reference benchmark.

Five tasks are evaluated independently:

| `--model_id` | Label task |
| --- | --- |
| `ptbxl_diag_sup` | Diagnostic superclasses |
| `ptbxl_diag_sub` | Diagnostic subclasses |
| `ptbxl_diag` | Diagnostic statements |
| `ptbxl_form` | Form statements |
| `ptbxl_rhythm` | Rhythm statements |

The selected task has a consistent label-column order across train, validation, and test. Official folds 1-8/9/10 define these partitions and keep each patient's ECGs together. The loader fits a scalar mean and standard deviation on the complete task-eligible official training partition and reuses them for every partition. No per-record min-max scaling is applied. For few-shot runs, sample patients using `--seed` and retain all selected patients' task-eligible training ECGs; the validation and test partitions stay fixed. The patient count is `max(1, ceil(train_ratio * training_patients))`.

```bash
python run.py --data PTB-XL --model_id ptbxl_diag_sup \
  --root_path /path/to/ptb-xl --output_path /path/to/results \
  --ecg_sample_rate 100 --model LSTM --is_training \
  --fix_seed --seed 703328
```

When omitted, `--data_sub` takes the PTB-XL `--model_id`, keeping separate tasks in separate output directories.

## CPSC2018

Obtain the original public training files from the [CPSC2018 challenge website](http://2018.icbeb.org/Challenge.html): `TrainingSet1.zip`, `TrainingSet2.zip`, `TrainingSet3.zip`, and `REFERENCE.csv`. The reference benchmark's [get_datasets.sh](https://github.com/helme/ecg_ptbxl_benchmarking/blob/master/get_datasets.sh) records those original download URLs. If that host is unavailable, the [HeartLang authors](https://github.com/PKUDigitalHealth/HeartLang#fine-tune-on-downstream-tasks) identify an [OpenDataLab mirror](https://opendatalab.com/OpenDataLab/The_China_Physiological_Signal_etc). Extract the original training sets as follows; a renamed PhysioNet Challenge WFDB copy is a different input format.

```text
cpsc2018/
  REFERENCE.csv
  TrainingSet1/*.mat
  TrainingSet2/*.mat
  TrainingSet3/*.mat
```

The loader reads the original `ECG` MAT structure directly with SciPy and derives labels from `REFERENCE.csv`. It does not create or depend on converted WFDB files or old `preprocess/` caches. MAT interpretation follows [convert_ICBEB.py](https://github.com/helme/ecg_ptbxl_benchmarking/blob/master/code/utils/convert_ICBEB.py); the ten-fold stratification is adapted from [stratisfy.py](https://github.com/helme/ecg_ptbxl_benchmarking/blob/master/code/utils/stratisfy.py), retaining its Sechidis et al. attribution. Record order follows `REFERENCE.csv`, and the reference fold construction has its own fixed seed. Folds 1-8/9/10 define train/validation/test. Label columns follow official reference codes 1-9: NORM, AFIB, 1AVB, CLBBB, CRBBB, PAC, VPC, STD, STE.

Native signals remain at 500 Hz with `--ecg_sample_rate 500`. Selecting `100` applies polyphase resampling from the original 500-Hz trace inside the loader. The first 10 seconds are retained and shorter recordings are zero-padded to 10 seconds without stretching their time axis. A scalar standardizer is fitted on the full training partition and reused for validation/test. The CPSC2018 benchmark cohort contains one ECG per patient, so few-shot sampling uses recordings as the patient unit, with `--seed` and the same ceiling rule as PTB-XL.

```bash
python run.py --data CPSC2018 --root_path /path/to/cpsc2018 \
  --output_path /path/to/results --ecg_sample_rate 500 \
  --model LSTM --is_training --fix_seed --seed 703328
```

## CSN (Chapman-Shaoxing-Ningbo)

Download the original [PhysioNet ecg-arrhythmia v1.0.0 release](https://physionet.org/content/ecg-arrhythmia/1.0.0/). Keep each `.hea`/`.mat` pair under `WFDBRecords/`. The published signals are 10 seconds at **500 Hz**. The earlier figshare release has a different layout and is not the input expected by this adapter.

```text
ecg-arrhythmia/
  WFDBRecords/
    01/010/*.hea
    01/010/*.mat
    ...
  ConditionNames_SNOMED-CT.csv
```

The dataset release does not prescribe the benchmark's train/validation/test split. This code follows the published [MERL CSN split CSVs](https://github.com/cheliu-computation/MERL-ICML2024/tree/main/finetune/data_split/chapman), accompanying [Liu et al., ICML 2024](https://arxiv.org/abs/2403.06659). Download these three files directly from MERL and keep their original filenames and contents:

- [chapman_train.csv](https://raw.githubusercontent.com/cheliu-computation/MERL-ICML2024/main/finetune/data_split/chapman/chapman_train.csv)
- [chapman_val.csv](https://raw.githubusercontent.com/cheliu-computation/MERL-ICML2024/main/finetune/data_split/chapman/chapman_val.csv)
- [chapman_test.csv](https://raw.githubusercontent.com/cheliu-computation/MERL-ICML2024/main/finetune/data_split/chapman/chapman_test.csv)

Place them together in any directory and pass that directory to `--data_path`. If `--data_path` is omitted, the loader looks in `<root_path>/merl_splits/`. The CSVs define 16,546 train, 1,860 validation, and 4,620 test records with 38 label columns. The loader preserves their record membership, row order, label names, and values, and resolves the `WFDBRecords/...` portion of each upstream path against `--root_path`. Do not edit the CSV paths or run a separate preprocessing script.

```text
merl_splits/
  chapman_train.csv
  chapman_val.csv
  chapman_test.csv
```

The loader reads calibrated physical signals from the official WFDB files in standard 12-lead order and returns float32 tensors `[5000, 12]` with values in mV. It performs **no min-max normalization, filtering, or resampling**. In particular, `--ecg_sample_rate` must be `500`; 100-Hz preprocessed NPY arrays are not accepted. Each model wrapper may perform its own required adaptation. The original data paper describes one recording per patient, so few-shot sampling uses a record as its patient unit, retaining the published train/validation/test partition.

This benchmark follows MERL's labels and splits, rather than every signal transformation in its [finetuning loader](https://github.com/cheliu-computation/MERL-ICML2024/blob/main/finetune/finetune_dataset.py): MERL's per-record 0-1 scaling and its global aVL/aVF permutation are not applied in the dataset adapter. This adapter provides the standard lead order used by the common benchmark interface. It also does not use HeartLang's separate 100-Hz, amplitude-scaled, band-pass-filtered waveform preparation or heartbeat-token representation.

```bash
python run.py --data CSN --root_path /path/to/ecg-arrhythmia \
  --data_path /path/to/merl_splits \
  --output_path /path/to/results --ecg_sample_rate 500 \
  --model LSTM --is_training --fix_seed --seed 703328
```

## CODE-II-open and CODE-II-test

These datasets have not yet been publicly released. The loader and dataset-specific evaluation functions retain their interfaces and raise `NotImplementedError`; their implementations and preparation instructions will be provided after the public data release.

The reserved task names are `--data CODE-2 --data_sub code2-66` for 66-label disease classification and `--data CODE-2 --data_sub code2-sex` for sex prediction. The default CODE-2 task is `code2-66`.
