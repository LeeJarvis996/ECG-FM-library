"""ECG dataset adapters.

PTB-XL conventions and CPSC2018 conversion/folds:
https://github.com/helme/ecg_ptbxl_benchmarking
CSN labels/splits: https://github.com/cheliu-computation/MERL-ICML2024
"""

import ast
import hashlib
import math
import warnings
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.io import loadmat
from scipy.signal import resample_poly
from torch.utils.data import Dataset
from tqdm import tqdm

from data_provider.cpsc import stratisfy_df

warnings.filterwarnings('ignore')


LEADS = ('I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')
_STANDARDIZERS = {}


def _wfdb_waveform(prefix):
    signal, header = wfdb.rdsamp(str(prefix))
    names = [name.upper() for name in header['sig_name']]
    if len(names) != 12 or set(names) != set(LEADS):
        raise ValueError(f'{prefix}: expected the standard 12 ECG leads.')
    order = [names.index(lead) for lead in LEADS]
    signal = signal[:, order]
    units = [header['units'][i] for i in order]
    factors = {'mv': 1.0, 'uv': 0.001, 'v': 1000.0}
    for channel, unit in enumerate(units):
        unit = unit.replace('µ', 'u').replace('μ', 'u').lower()
        if unit not in factors:
            raise ValueError(f'{prefix}: unsupported physical unit {unit!r}.')
        signal[:, channel] *= factors[unit]
    return signal, float(header['fs'])


def _cpsc_mat(path):
    ecg = loadmat(str(path), variable_names=['ECG'], simplify_cells=True).get('ECG')
    if not isinstance(ecg, dict) or not {'data', 'age', 'sex'} <= set(ecg):
        raise ValueError(f'{path}: expected the original CPSC2018 ECG MAT structure.')
    signal = np.asarray(ecg['data'])
    if signal.ndim != 2 or signal.shape[0] != 12:
        raise ValueError(f'{path}: expected a [12, time] ECG array.')
    return signal.T, ecg['age'], ecg['sex']


class _PublicWaveforms(Dataset):
    def _initialize(self, args, root_path, flag, records, class_names, standardize):
        self.root = Path(root_path).expanduser().resolve()
        self.flag = str(flag).upper()
        if self.flag not in {'TRAIN', 'TRAIN_FEW_SHOT', 'VAL', 'TEST'}:
            raise ValueError(f'Unsupported dataset split: {flag}')
        self.sampling_frequency = int(args.ecg_sample_rate)
        self.max_seq_len = 10 * self.sampling_frequency
        self.class_names = list(class_names)
        self._records = records.reset_index(drop=True)
        labels = self._records[self.class_names].to_numpy(dtype=np.float32)
        if not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
            raise ValueError('Dataset labels must be finite binary values.')
        if self._records['patient_id'].isna().any():
            raise ValueError('Missing patient/record identifier.')
        if self._records['record'].duplicated().any():
            raise ValueError('Duplicate ECG record in the split metadata.')
        if (self._records.groupby('patient_id')['split'].nunique() > 1).any():
            raise ValueError('The same patient occurs in multiple dataset splits.')

        self._standardizer = None
        training = self._records[self._records['split'] == 'train']
        if standardize:
            fingerprint = hashlib.sha256('\n'.join(training['record']).encode()).hexdigest()
            key = (type(self).__name__, str(self.root), self.sampling_frequency, fingerprint)
            if key not in _STANDARDIZERS:
                count, mean, m2 = 0, 0.0, 0.0
                for record in tqdm(training['record'], desc='Fitting training standardizer'):
                    x = self._waveform(record).astype(np.float64)
                    n = x.size
                    batch_mean = float(x.mean())
                    batch_m2 = float(np.square(x - batch_mean).sum())
                    delta = batch_mean - mean
                    total = count + n
                    m2 += batch_m2 + delta * delta * count * n / total
                    mean += delta * n / total
                    count = total
                if count == 0:
                    raise ValueError('Empty training split for standardization.')
                std = float(np.sqrt(m2 / count))
                _STANDARDIZERS[key] = (mean, std if std > 0 else 1.0)
            self._standardizer = _STANDARDIZERS[key]

        split = 'train' if self.flag in {'TRAIN', 'TRAIN_FEW_SHOT'} else self.flag.lower()
        selected = self._records[self._records['split'] == split]
        if self.flag == 'TRAIN_FEW_SHOT':
            ratio = float(args.train_ratio)
            if not np.isfinite(ratio) or not 0 < ratio <= 1:
                raise ValueError('train_ratio must be in (0, 1].')
            patients = np.sort(selected['patient_id'].astype(str).unique())
            if len(patients):
                rng = np.random.default_rng(args.seed)
                keep = rng.choice(patients, max(1, int(np.ceil(len(patients) * ratio))), replace=False)
                selected = selected[selected['patient_id'].astype(str).isin(keep)]
        self.record_df = selected.reset_index(drop=True)
        if self.record_df.empty:
            raise ValueError(f'Empty {split} dataset split.')
        self.labels = self.record_df[self.class_names].to_numpy(dtype=np.float32)
        self.patient_ids = self.record_df['patient_id'].astype(str).to_numpy()
        self.feature_df = self[0][0]
        print(f'{type(self).__name__} {self.flag}: ECGs={len(self)}, '
              f'patients={len(np.unique(self.patient_ids))}, '
              f'sample={tuple(self.feature_df.shape)}, classes={len(self.class_names)}')

    def _waveform(self, record):
        signal, rate = self._read_record(record)
        signal = np.asarray(signal, dtype=np.float32)
        if signal.ndim != 2 or signal.shape[1] != 12 or len(signal) == 0:
            raise ValueError(f'{record}: invalid ECG shape {signal.shape}.')
        if not np.isfinite(signal).all():
            raise ValueError(f'{record}: ECG contains non-finite values.')
        if rate != self.sampling_frequency:
            if isinstance(self, CSN):
                raise ValueError('CSN must be read at its original 500 Hz sampling rate.')
            signal = resample_poly(signal, self.sampling_frequency, int(rate), axis=0)
        if isinstance(self, CPSC2018loader):
            signal = signal[:self.max_seq_len]
            if len(signal) < self.max_seq_len:
                signal = np.pad(signal, ((0, self.max_seq_len - len(signal)), (0, 0)))
        elif len(signal) != self.max_seq_len:
            raise ValueError(f'{record}: expected {self.max_seq_len} samples, got {len(signal)}.')
        return np.asarray(signal, dtype=np.float32)

    def __len__(self):
        return len(self.record_df)

    def __getitem__(self, idx):
        x = self._waveform(self.record_df.iloc[idx]['record'])
        if self._standardizer is not None:
            mean, std = self._standardizer
            x = (x - mean) / std
        return (torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                torch.from_numpy(self.labels[idx].copy()))


class CSN(_PublicWaveforms):
    """Original 500-Hz CSN WFDB signals with the published MERL labels/splits.

    Data: https://physionet.org/content/ecg-arrhythmia/1.0.0/
    Splits: MERL-ICML2024/finetune/data_split/chapman.
    No amplitude normalization, filtering, or dataset-level resampling is applied.
    """
    def __init__(self, args, root_path, flag='TRAIN'):
        if int(args.ecg_sample_rate) != 500:
            raise ValueError('CSN original waveforms are 500 Hz; set --ecg_sample_rate 500.')
        root = Path(root_path).expanduser()
        if not (root / 'WFDBRecords').is_dir() and root.name != 'WFDBRecords':
            raise FileNotFoundError('CSN requires the original WFDBRecords directory from '
                                    'https://physionet.org/content/ecg-arrhythmia/1.0.0/; '
                                    'preprocessed NPY files are not supported.')
        folder = Path(getattr(args, 'data_path', '') or root / 'merl_splits').expanduser()
        frames, columns = [], None
        for split in ('train', 'val', 'test'):
            csv_path = folder / f'chapman_{split}.csv'
            if not csv_path.is_file():
                raise FileNotFoundError(
                    f'Missing MERL CSN split: {csv_path}. Download chapman_train.csv, '
                    'chapman_val.csv, and chapman_test.csv from '
                    'https://github.com/cheliu-computation/MERL-ICML2024/tree/main/'
                    'finetune/data_split/chapman and set --data_path to their directory.'
                )
            frame = pd.read_csv(csv_path)
            if list(frame.columns[:3]) != ['ecg_path', 'age', 'diagnose']:
                raise ValueError(f'{csv_path}: expected the original MERL CSN CSV schema.')
            names = list(frame.columns[3:])
            frame = frame[['ecg_path'] + names].copy()
            frame['record'] = frame.pop('ecg_path').map(self._record_path)
            if columns is not None and names != columns:
                raise ValueError('CSN label columns differ between the published split manifests.')
            columns = names
            frame['split'] = split
            frame['patient_id'] = frame['record'].map(lambda p: Path(p).stem)
            frames.append(frame)
        self._initialize(args, root, flag, pd.concat(frames, ignore_index=True), columns, False)

    @staticmethod
    def _record_path(value):
        parts = PurePosixPath(str(value).replace('\\', '/')).parts
        if 'WFDBRecords' not in parts:
            raise ValueError(f'CSN CSV path must contain WFDBRecords: {value!r}.')
        relative = PurePosixPath(*parts[parts.index('WFDBRecords'):])
        if '..' in relative.parts or len(relative.parts) < 2:
            raise ValueError(f'Invalid CSN record path: {value!r}.')
        return str(relative.with_suffix(''))

    def _read_record(self, record):
        relative = Path(record)
        if self.root.name == 'WFDBRecords':
            relative = Path(*relative.parts[1:])
        return _wfdb_waveform((self.root / relative).with_suffix(''))


class PTBXLloader(_PublicWaveforms):
    """Official PTB-XL tasks/folds, following helme/ecg_ptbxl_benchmarking.

    https://physionet.org/content/ptb-xl/1.0.3/
    https://github.com/helme/ecg_ptbxl_benchmarking/blob/master/code/utils/utils.py
    """
    def __init__(self, args, root_path, flag='TRAIN'):
        tasks = {'ptbxl_diag_sup', 'ptbxl_diag_sub', 'ptbxl_diag', 'ptbxl_form', 'ptbxl_rhythm'}
        task = args.model_id or args.data_sub
        if task not in tasks:
            raise ValueError('Select a PTB-XL task with --model_id, e.g. ptbxl_diag_sup.')
        if args.ecg_sample_rate not in (100, 500):
            raise ValueError('PTB-XL provides 100-Hz and 500-Hz waveform releases.')
        root = Path(root_path).expanduser()
        records = pd.read_csv(root / 'ptbxl_database.csv')
        statements = pd.read_csv(root / 'scp_statements.csv', index_col=0)
        column = 'form' if task.endswith('form') else 'rhythm' if task.endswith('rhythm') else 'diagnostic'
        allowed = statements[pd.to_numeric(statements[column], errors='coerce') == 1]

        def labels(value):
            codes = ast.literal_eval(value)
            result = set()
            for code in codes:
                if code not in allowed.index:
                    continue
                if task == 'ptbxl_diag_sup':
                    name = allowed.loc[code, 'diagnostic_class']
                elif task == 'ptbxl_diag_sub':
                    name = allowed.loc[code, 'diagnostic_subclass']
                else:
                    name = code
                if pd.notna(name):
                    result.add(str(name))
            return sorted(result)

        targets = records['scp_codes'].map(labels)
        eligible = targets.map(bool)
        records, targets = records[eligible].copy(), targets[eligible]
        names = sorted({name for row in targets for name in row})
        for name in names:
            records[name] = targets.map(lambda row: int(name in row))
        records['record'] = records['filename_lr' if args.ecg_sample_rate == 100 else 'filename_hr']
        records['split'] = np.where(records['strat_fold'] == 10, 'test',
                                    np.where(records['strat_fold'] == 9, 'val', 'train'))
        self._initialize(args, root, flag, records, names, True)

    def _read_record(self, record):
        signal, rate = _wfdb_waveform(self.root / record)
        if rate != self.sampling_frequency:
            raise ValueError(f'{record}: waveform header rate does not match the selected PTB-XL release.')
        return signal, rate


@lru_cache(maxsize=4)
def _cpsc_metadata(root_path, reference_mtime):
    root = Path(root_path)
    reference = pd.read_csv(root / 'REFERENCE.csv')
    files = {}
    for folder in ('TrainingSet1', 'TrainingSet2', 'TrainingSet3'):
        for path in sorted((root / folder).glob('*.mat')):
            if path.stem in files:
                raise ValueError(f'Duplicate CPSC record {path.stem}.')
            files[path.stem] = path
    if not files:
        raise FileNotFoundError('CPSC2018 requires the original TrainingSet1/2/3 MAT files and REFERENCE.csv.')
    names = ['NORM', 'AFIB', '1AVB', 'CLBBB', 'CRBBB', 'PAC', 'VPC', 'STD', 'STE']
    rows = []
    for row in tqdm(reference.itertuples(index=False), total=len(reference), desc='Reading CPSC metadata'):
        identifier = str(row.Recording)
        if identifier not in files:
            raise FileNotFoundError(f'Missing original CPSC2018 record: {identifier}.mat')
        _, age, sex = _cpsc_mat(files[identifier])
        values = (row.First_label, row.Second_label, row.Third_label)
        codes = {int(v) for v in values if pd.notna(v)}
        if not codes or not codes <= set(range(1, 10)):
            raise ValueError(f'{identifier}: invalid CPSC2018 reference labels.')
        item = {'record': str(files[identifier].relative_to(root)), 'patient_id': identifier,
                'age': float(age), 'sex': int(str(sex).lower().startswith('m')),
                'scp_codes': {names[i - 1]: 100 for i in codes}}
        item.update({name: int(i + 1 in codes) for i, name in enumerate(names)})
        rows.append(item)
    records = pd.DataFrame(rows)
    state = np.random.get_state()
    try:
        records = stratisfy_df(records, 'strat_fold')
    finally:
        np.random.set_state(state)
    records['split'] = np.where(records['strat_fold'] == 10, 'test',
                                np.where(records['strat_fold'] == 9, 'val', 'train'))
    return records, names


class CPSC2018loader(_PublicWaveforms):
    """Original CPSC2018 MAT files; helme-style folds and training standardization.

    http://2018.icbeb.org/Challenge.html
    https://github.com/helme/ecg_ptbxl_benchmarking
    Each record is one patient in the benchmark cohort.
    """
    def __init__(self, args, root_path, flag='TRAIN'):
        if args.ecg_sample_rate not in (100, 500):
            raise ValueError('CPSC2018 supports the native 500 Hz or a 100-Hz preparation.')
        root = Path(root_path).expanduser().resolve()
        records, names = _cpsc_metadata(str(root), (root / 'REFERENCE.csv').stat().st_mtime_ns)
        self._initialize(args, root, flag, records, names, True)

    def _read_record(self, record):
        signal, _, _ = _cpsc_mat(self.root / record)
        return signal, 500


class Echonext(Dataset):
    LABEL_COLUMNS = (
        "lvef_lte_45_flag",
        "lvwt_gte_13_flag",
        "aortic_stenosis_moderate_or_greater_flag",
        "aortic_regurgitation_moderate_or_greater_flag",
        "mitral_regurgitation_moderate_or_greater_flag",
        "tricuspid_regurgitation_moderate_or_greater_flag",
        "pulmonary_regurgitation_moderate_or_greater_flag",
        "rv_systolic_dysfunction_moderate_or_greater_flag",
        "pericardial_effusion_moderate_large_flag",
        "pasp_gte_45_flag",
        "tr_max_gte_32_flag",
    )

    def __init__(self, args, root_path, flag="TRAIN"):
        self.flag = str(flag).upper()
        if self.flag not in {"TRAIN", "TRAIN_FEW_SHOT", "VAL", "TEST"}:
            raise ValueError(f"Unsupported flag: {flag}")

        if float(getattr(args, "ecg_sample_rate", 250)) != 250:
            raise ValueError(
                "Official EchoNext inputs are 250 Hz: "
                "set ecg_sample_rate=250."
            )

        is_train = self.flag in {"TRAIN", "TRAIN_FEW_SHOT"}
        self.split = "train" if is_train else self.flag.lower()
        self.class_names = list(self.LABEL_COLUMNS)
        root = Path(root_path).expanduser()

        # data_path: metadata CSV or its directory.
        data_path = Path(
            getattr(args, "data_path", None) or root
        ).expanduser()

        if data_path.suffix.lower() == ".csv":
            candidates = [data_path]
        else:
            candidates = [
                folder / name
                for folder in (data_path, root)
                for name in (
                    "echonext_metadata_100k.csv",
                    "EchoNext_metadata_100k.csv",
                )
            ]

        metadata_path = next(
            (p for p in candidates if p.is_file()), None
        )
        if metadata_path is None:
            raise FileNotFoundError(
                f"Metadata not found; checked: {candidates}"
            )

        self.waveform_path = (
            root / f"EchoNext_{self.split}_waveforms.npy"
        )
        if not self.waveform_path.is_file():
            raise FileNotFoundError(
                f"{self.waveform_path}: "
                "extract the official ZIP before loading."
            )

        metadata = pd.read_csv(
            metadata_path,
            dtype={"patient_key": str, "ecg_key": str},
            keep_default_na=False,
            low_memory=False,
        )

        required = [
            "split", "patient_key", "ecg_key"
        ] + self.class_names

        missing = sorted(set(required) - set(metadata.columns))
        if missing:
            raise ValueError(f"Missing metadata columns: {missing}")

        if (metadata[["patient_key", "ecg_key"]] == "").any().any():
            raise ValueError("Empty patient_key or ecg_key.")

        if metadata["ecg_key"].duplicated().any():
            raise ValueError("Duplicate ecg_key.")

        # no_split is deliberately excluded from this overlap check.
        active = metadata[
            metadata["split"].isin(["train", "val", "test"])
        ]
        if (
            active.groupby("patient_key")["split"].nunique() > 1
        ).any():
            raise ValueError(
                "Patient overlap across train/val/test."
            )

        # Preserve CSV row order: it matches this split's NumPy array.
        split_df = metadata.loc[
            metadata["split"] == self.split
        ].reset_index(drop=True)

        if split_df.empty:
            raise ValueError(f"Empty split: {self.split}")

        waveforms = np.load(
            self.waveform_path,
            mmap_mode="r",
            allow_pickle=False,
        )
        expected = (len(split_df), 1, 2500, 12)
        if waveforms.shape != expected:
            raise ValueError(
                f"Expected {expected}, got {waveforms.shape}"
            )

        labels = split_df[self.class_names].to_numpy(
            dtype=np.float32
        )
        if (
            not np.isfinite(labels).all()
            or not np.isin(labels, [0, 1]).all()
        ):
            raise ValueError(
                "Classification labels must be finite 0/1 values."
            )

        self.total_ecgs = len(split_df)
        self.total_patients = split_df["patient_key"].nunique()
        self.indices = np.arange(
            self.total_ecgs, dtype=np.int64
        )

        # Both training flags honor train_ratio.
        if is_train:
            ratio = float(getattr(args, "train_ratio", 1.0))
            if not math.isfinite(ratio) or not 0 < ratio <= 1:
                raise ValueError(
                    "train_ratio must be in (0, 1]."
                )

            if ratio < 1:
                seed = int(getattr(args, "seed", 2025))

                # Stable ordering makes selection reproducible.
                patients = np.sort(
                    split_df["patient_key"].unique()
                )
                n_keep = max(
                    1, math.ceil(len(patients) * ratio)
                )

                # Local RNG: does not change global random state.
                rng = np.random.default_rng(seed)
                selected = rng.permutation(patients)[:n_keep]

                # Keep ALL training ECGs of selected patients.
                # Retain original row order for waveform alignment.
                self.indices = np.flatnonzero(
                    split_df["patient_key"]
                    .isin(selected)
                    .to_numpy()
                )

        self.record_df = split_df.iloc[
            self.indices
        ].reset_index(drop=True)

        self.labels = torch.from_numpy(
            labels[self.indices].copy()
        )
        self.patient_ids = (
            self.record_df["patient_key"].tolist()
        )
        self.ecg_ids = self.record_df["ecg_key"].tolist()
        self.selected_patient_ids = sorted(
            set(self.patient_ids)
        )
        self.num_patients = len(self.selected_patient_ids)

        self.patient_to_indices = {}
        for i, patient in enumerate(self.patient_ids):
            self.patient_to_indices.setdefault(
                patient, []
            ).append(i)

        self._waveforms = waveforms
        self.max_seq_len = 2500
        self.feature_df = self[0][0]  # [2500, 12]

        print(
            f"{self.flag}: "
            f"ECGs={len(self)}/{self.total_ecgs}, "
            f"patients={self.num_patients}/{self.total_patients}, "
            f"sample={tuple(self.feature_df.shape)}, "
            f"labels={tuple(self.labels.shape)}"
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        if self._waveforms is None:
            self._waveforms = np.load(
                self.waveform_path,
                mmap_mode="r",
                allow_pickle=False,
            )

        # Copy one sample into writable float32 memory.
        # No filtering, normalization, resampling or cropping here.
        x = np.array(
            self._waveforms[int(self.indices[idx]), 0],
            dtype=np.float32,
            copy=True,
        )
        return torch.from_numpy(x), self.labels[idx]

    def __getstate__(self):
        # Spawned workers reopen the read-only memmap independently.
        state = self.__dict__.copy()
        state["_waveforms"] = None
        return state



class CODE2loader(Dataset):
    def __init__(self, args, root_path, flag="TRAIN"):
        """Implementation will be provided after the public release of CODE-II-open and CODE-II-test."""
        self.is_sex_task = str(getattr(args, "data_sub", "code2-66")).lower() == "code2-sex"
        raise NotImplementedError(
            "CODE-II-open and CODE-II-test are not yet publicly available. "
            "The data-loading implementation will be provided after their public release."
        )

    def __len__(self):
        """Implementation will be provided after the public release of CODE-II-open and CODE-II-test."""
        raise NotImplementedError(
            "CODE-II-open and CODE-II-test are not yet publicly available. "
            "The data-loading implementation will be provided after their public release."
        )

    def __getitem__(self, idx):
        """Implementation will be provided after the public release of CODE-II-open and CODE-II-test."""
        raise NotImplementedError(
            "CODE-II-open and CODE-II-test are not yet publicly available. "
            "The data-loading implementation will be provided after their public release."
        )

    @staticmethod
    def _read_records(records_path):
        """Implementation will be provided after the public release of CODE-II-open and CODE-II-test."""
        raise NotImplementedError(
            "CODE-II-open and CODE-II-test are not yet publicly available. "
            "The data-loading implementation will be provided after their public release."
        )

    @staticmethod
    def _load_sex_annotations(exam_info_path, split_df=None):
        """Implementation will be provided after the public release of CODE-II-open and CODE-II-test."""
        raise NotImplementedError(
            "CODE-II-open and CODE-II-test are not yet publicly available. "
            "The data-loading implementation will be provided after their public release."
        )

    @staticmethod
    def _records_to_df(records):
        """Implementation will be provided after the public release of CODE-II-open and CODE-II-test."""
        raise NotImplementedError(
            "CODE-II-open and CODE-II-test are not yet publicly available. "
            "The data-loading implementation will be provided after their public release."
        )

    @staticmethod
    def _build_group_to_local_indices(group_ids):
        """Implementation will be provided after the public release of CODE-II-open and CODE-II-test."""
        raise NotImplementedError(
            "CODE-II-open and CODE-II-test are not yet publicly available. "
            "The data-loading implementation will be provided after their public release."
        )

    @staticmethod
    def _subsample_train_exams(record_df, train_ratio, seed=2026):
        """Implementation will be provided after the public release of CODE-II-open and CODE-II-test."""
        raise NotImplementedError(
            "CODE-II-open and CODE-II-test are not yet publicly available. "
            "The data-loading implementation will be provided after their public release."
        )

    @staticmethod
    def _first_existing(candidates):
        """Implementation will be provided after the public release of CODE-II-open and CODE-II-test."""
        raise NotImplementedError(
            "CODE-II-open and CODE-II-test are not yet publicly available. "
            "The data-loading implementation will be provided after their public release."
        )

    def _resolve_paths(self, root_path):
        """Implementation will be provided after the public release of CODE-II-open and CODE-II-test."""
        raise NotImplementedError(
            "CODE-II-open and CODE-II-test are not yet publicly available. "
            "The data-loading implementation will be provided after their public release."
        )
