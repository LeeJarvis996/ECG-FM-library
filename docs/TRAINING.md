# Running experiments

[Home](../README.md) · [Data preparation](DATASETS.md) · [Models and checkpoints](MODELS.md)

## Environment

Install PyTorch using its [official installation guide](https://pytorch.org/get-started/locally/). Core loading and evaluation dependencies include NumPy, pandas, SciPy, scikit-learn, WFDB, tqdm, Matplotlib, and seaborn.

Model wrappers also use packages such as einops, timm, transformers, safetensors, h5py, and Keras/TensorFlow. ECG-FM and related backbones require [fairseq-signals](https://github.com/Jwoo5/fairseq-signals#requirements-and-installation); xECG requires `xlstm==2.0.4`. Follow the linked author repositories and the imports in the corresponding `models/` file for model-specific dependencies.

The current experiment imports model wrappers at startup, so some dependencies are needed even when selecting another model. Download pretrained weights separately using the [model catalog](MODELS.md); CSFM weights require an application to the authors.

## Training protocol

The study compares full-data training with 10% and 1% few-shot training. The runner executes one model, dataset/task, seed, and learning-rate setting at a time.

- Maximum training duration: `--train_epochs 100`.
- Early stopping: `--early_stop_metric auroc --patience 5`, monitoring validation macro-AUROC.
- Optimizer/loss: RAdam and `BCEWithLogitsLoss`; no scheduler.
- Learning-rate search in the study: `1e-3`, `1e-4`, `1e-5`, and `1e-6`, selected on validation data. Set `--learning_rate` separately for each run; the CLI fallback is `0.001`.
- Batch size depends on available memory and model size; set `--batch_size` explicitly when reproducing a particular configuration. The CLI fallback is `128`.
- Five seeds: `703328`, `521173`, `862102`, `528089`, and `594293`. Use `--fix_seed` with each seed; the fallback `--seed` is `2025`.

Select dataset paths and sampling rates using [data preparation](DATASETS.md). `--ecg_sample_rate` describes the waveform entering the model wrapper, before its adaptation to the pretrained setting.

## Full-data training

After [preparing EchoNext-Mini](DATASETS.md#echonext-mini), run from the repository root:

```bash
python run.py --data Echonext \
  --root_path ../datasets/echonext --output_path ../results \
  --ecg_sample_rate 250 --model LSTM \
  --task_name classification --train_ratio 1 --is_training \
  --train_epochs 100 --patience 5 --learning_rate 1e-3 \
  --early_stop_metric auroc --threshold_selection f1 \
  --fix_seed --seed 703328
```

## Few-shot training

Use `--task_name few_shot_classification` with `--train_ratio 0.1` or `0.01`:

```bash
python run.py --data Echonext \
  --root_path ../datasets/echonext --output_path ../results \
  --ecg_sample_rate 250 --model LSTM \
  --task_name few_shot_classification --train_ratio 0.01 --is_training \
  --train_epochs 100 --patience 5 --learning_rate 1e-3 \
  --early_stop_metric auroc --threshold_selection f1 \
  --fix_seed --seed 703328
```

Few-shot loaders sample patients without replacement and retain all selected patients' eligible training ECGs. Validation/test partitions stay fixed. For datasets with one ECG per patient, a recording is the sampling unit.

## Pretrained models

Replace `--model` with an exact name from the [catalog](MODELS.md) and add `--pretrained_model_path`. For example, for ECG-FM:

```bash
python run.py --data Echonext \
  --root_path ../datasets/echonext --output_path ../results \
  --ecg_sample_rate 250 --model ECG_FM_tuned \
  --pretrained_model_path ../pretrained/ecg-fm/mimic_iv_ecg_physionet_pretrained.pt \
  --is_training --learning_rate 1e-4 \
  --fix_seed --seed 703328
```

Select the learning rate using validation data. Add `--use_gpu --gpu_type cuda --gpu 0` to use a CUDA device. `--random_initialization` constructs a randomly initialized foundation-model architecture where supported by its wrapper.

## CODE-II examples: pending PhysioNet review

CODE-II-open and CODE-II-test are currently under review at PhysioNet. After approval, this page will be updated with the dataset links, preparation instructions, and released loader/evaluation implementations. The current implementations are placeholders, so the following configurations will become runnable after that update.

### 66-label ECG classification

```bash
python run.py --data CODE-2 --data_sub code2-66 \
  --root_path ../datasets/code-ii --output_path ../results \
  --ecg_sample_rate 400 --model ECGFounder \
  --pretrained_model_path ../pretrained/ecgfounder/12_lead_ECGFounder.pth \
  --task_name classification --train_ratio 1 --is_training \
  --batch_size 64 --learning_rate 1e-4 \
  --train_epochs 100 --patience 5 --use_gpu \
  --early_stop_metric auroc --threshold_selection f1 \
  --fix_seed --seed 703328
```

### Sex prediction

```bash
python run.py --data CODE-2 --data_sub code2-sex \
  --root_path ../datasets/code-ii --output_path ../results \
  --ecg_sample_rate 400 --model ECGFounder \
  --pretrained_model_path ../pretrained/ecgfounder/12_lead_ECGFounder.pth \
  --task_name classification --train_ratio 1 --is_training \
  --batch_size 64 --learning_rate 1e-4 \
  --train_epochs 100 --patience 5 --use_gpu \
  --early_stop_metric auroc --threshold_selection f1 \
  --fix_seed --seed 703328
```

For either CODE-II task, use `--task_name few_shot_classification` with `--train_ratio 0.1` or `0.01` for few-shot training after the data and implementations are released.

## Validation thresholds and optional initialization

With `--threshold_selection f1` (the default), each label's decision threshold maximizes validation F1. Save the thresholds alongside the best validation-macro-AUROC checkpoint and reuse them unchanged for test evaluation. `--threshold_selection youden` is also supported. `--early_stop_metric loss` selects checkpoints using validation BCE instead of macro-AUROC.

Optionally pass `--output_bias` to initialize classifier output biases from training-label prevalence, which can help stabilize early training. It is disabled by default and supports both full-data and few-shot training at any ratio. Enabled runs append `_output_bias` to the output setting name.

## Saved outputs

Runs are saved under:

```text
<output_path>/<task_name>/
  <data>_<data_sub>_<train_ratio>_<model>_<seed>_<random_initialization>_<learning_rate>[_output_bias]/
```

An existing setting directory causes the runner to skip that run; use a separate output directory for another configuration.

Saved files include `checkpoint.pth`, `training_history.csv`, `training_curves.png`, `threshold.npy`, `thresholds.csv`, `test_metrics.json`, `test_class_metrics.csv`, and `test_predictions.pkl`. Overall and per-class metrics include AUROC, AUPRC, accuracy, balanced accuracy, precision, recall, specificity, F1, and NPV as applicable.

