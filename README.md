# ECG-FM Library

Code accompanying **Systematic Review of Foundation Models for the Electrocardiogram: Performance, Benchmarking, Reproducibility, and Technical Design**.

We examine when ECG foundation models improve on conventional deep neural networks trained from scratch, with a shared benchmark across tasks and training-data regimes. The study evaluates **24 pretrained models and 5 non-pretrained baselines** on 66-label ECG classification, structural heart disease screening, and sex prediction.

[Data preparation](docs/DATASETS.md) · [Models, papers, and weights](docs/MODELS.md) · [Running experiments](docs/TRAINING.md)

## Systematic review overview

The review characterizes 70 studies, covering publication venues, pretraining and evaluation datasets, clinical targets, learning objectives, and encoder architectures.

[![Overview of the 70 studies included in the systematic review](docs/figures/Fig_overview.png)](docs/figures/Fig_overview.pdf)



## Benchmark design

1. **Full-data and few-shot evaluation:** use 100%, 10%, or 1% of training patients. Sample patients without replacement, retain their ECGs, and keep validation/test splits fixed.
2. **Training:** at most **100 epochs**, with early stopping on validation macro-AUROC and **patience 5**. Use RAdam and binary cross-entropy with logits; no learning rate scheduler.
3. **Validation-based selection:** select learning rates on validation data. For each label, choose the threshold that maximizes **validation F1** at the selected checkpoint, then keep it fixed for testing.
4. **Foundation-model input matching:** model wrappers adapt sampling rate, input duration, and lead configuration to the corresponding pretraining setting. Multimodal models contribute their ECG encoder to this benchmark.
5. **Repeated runs:** use five seeds: `703328`, `521173`, `862102`, `528089`, and `594293`. Evaluate models through the same training and metric pipeline.

The [model catalog](docs/MODELS.md) lists the study's 24 pretrained configurations, five scratch baselines, and the additional CPC adapter.


## Quick start

After [installing dependencies](docs/TRAINING.md#environment) and [preparing EchoNext-Mini](docs/DATASETS.md#echonext-mini), run from the repository root:

```bash
python run.py --data Echonext \
  --root_path ../datasets/echonext --output_path ../results \
  --ecg_sample_rate 250 --model LSTM --is_training \
  --fix_seed --seed 703328
```

### Example

The following shows a full-data CODE-II disease-classification configuration. It requires the CODE-II data and implementations, which will be available after the public data release. Replace the paths with your dataset and downloaded checkpoint locations.

```bash
seed=703328

python run.py \
  --task_name classification \
  --is_training \
  --root_path ../datasets/code-ii \
  --output_path ../results \
  --model ECGFounder \
  --ecg_sample_rate 400 \
  --pretrained_model_path ../pretrained/ecgfounder/12_lead_ECGFounder.pth \
  --data CODE-2 \
  --data_sub code2-66 \
  --batch_size 64 \
  --learning_rate 0.0001 \
  --train_epochs 100 \
  --patience 5 \
  --use_gpu \
  --early_stop_metric auroc \
  --threshold_selection f1 \
  --fix_seed \
  --seed "$seed"
```

For 10% few-shot training on EchoNext-Mini with ECGFounder:

```bash
seed=703328

python run.py \
  --task_name few_shot_classification \
  --train_ratio 0.1 \
  --is_training \
  --root_path ../datasets/echonext \
  --output_path ../results \
  --model ECGFounder \
  --ecg_sample_rate 250 \
  --pretrained_model_path ../pretrained/ecgfounder/12_lead_ECGFounder.pth \
  --data Echonext \
  --batch_size 64 \
  --learning_rate 0.0001 \
  --train_epochs 100 \
  --patience 5 \
  --use_gpu \
  --early_stop_metric auroc \
  --threshold_selection f1 \
  --fix_seed \
  --seed "$seed"
```

See [running experiments](docs/TRAINING.md) for pretrained models, few-shot runs, options, and saved outputs.


## Data sources

| Dataset | Source |
| --- | --- |
| PTB-XL | [PhysioNet v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) |
| CPSC2018 | [Official challenge](http://2018.icbeb.org/Challenge.html) |
| CSN | [PhysioNet v1.0.0](https://physionet.org/content/ecg-arrhythmia/1.0.0/) · [MERL split CSVs](https://github.com/cheliu-computation/MERL-ICML2024/tree/main/finetune/data_split/chapman) |
| EchoNext-Mini | [PhysioNet v1.1.1](https://physionet.org/content/echonext/1.1.1/) |
| CODE-II-open / CODE-II-test | Pending public release; loader/evaluation interfaces are placeholders. |

See [data preparation](docs/DATASETS.md) for required files, placement, splits, and preprocessing. Data and pretrained weights are downloaded separately.

## Suggested directory layout

```text
workspace/
├── ECG-FM-library/             # this repository
│   ├── run.py
│   ├── data_provider/
│   ├── exp/
│   ├── models/
│   ├── layers/
│   ├── utils/
│   └── docs/
├── datasets/
│   ├── ptb-xl/
│   ├── cpsc2018/
│   ├── csn/
│   │   ├── WFDBRecords/
│   │   └── merl_splits/
│   ├── echonext/
│   └── code-ii/                # after public data release
├── pretrained/
│   └── <model-name>/<checkpoint-and-config-files>
└── results/
```

Choose other locations through `--root_path`, `--data_path`, `--pretrained_model_path`, and `--output_path`. Checkpoint formats and accompanying configuration files are described in the [model catalog](docs/MODELS.md).


### Benchmark results

[![Macro-AUROC across three benchmark tasks and macro-ECE on CODE-II-test for full-data and few-shot training](docs/figures/fig_auroc_calibration_4x1_median_iqr.png)](docs/figures/fig_auroc_calibration_4x1_median_iqr.pdf)

Discrimination across the three tasks (a-c) and calibration on CODE-II-test (d), comparing 100%, 10%, and 1% training-data regimes.



## Acknowledgements

We thank the authors and maintainers of these projects for their code, models, and benchmark resources:

- [ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking): baseline architectures, PTB-XL task conventions, and CPSC2018 preparation/folds.
- [Time-Series-Library](https://github.com/thuml/Time-Series-Library): experiment and data-provider structure.
- [MERL](https://github.com/cheliu-computation/MERL-ICML2024): ECG representation learning and the published CSN labels/splits.
- [fairseq-signals](https://github.com/Jwoo5/fairseq-signals) and [ECG-FM](https://github.com/bowang-lab/ECG-FM): ECG backbone implementations and checkpoint-loading infrastructure.
- [HeartLang](https://github.com/PKUDigitalHealth/HeartLang) and [automatic-ecg-diagnosis](https://github.com/antonior92/automatic-ecg-diagnosis): model implementations and reference workflows.

Further model-specific references and author repositories are linked in the [model catalog](docs/MODELS.md). Please cite the original papers and follow their code, checkpoint, and dataset terms.

## Contact

For questions or issues, contact jiawei.li@it.uu.se.
