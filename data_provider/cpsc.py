"""CPSC2018 conversion adapted from helme/ecg_ptbxl_benchmarking:
https://github.com/helme/ecg_ptbxl_benchmarking/blob/master/code/utils/convert_ICBEB.py
https://github.com/helme/ecg_ptbxl_benchmarking/blob/master/code/utils/stratisfy.py
Official data: http://2018.icbeb.org/Challenge.html
"""

import os
import wfdb
from scipy.ndimage import zoom
from tqdm import tqdm
from scipy.io import loadmat
import scipy.signal as sgn
import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from scipy.signal import resample
def Convert_CPSC(root_path, output_folder):
    if all(os.path.exists(os.path.join(output_folder, p)) for p in ['records100', 'records500', 'cpsc_database.csv', 'scalar']):
        return

    output_datafolder_100 = output_folder + '/records100/'
    output_datafolder_500 = output_folder + '/records500/'
    scalar_fold = output_folder + '/scalar/'
    if not os.path.exists(output_folder):
        os.mkdir(output_folder)
    if not os.path.exists(output_datafolder_100):
        os.makedirs(output_datafolder_100)
    if not os.path.exists(output_datafolder_500):
        os.makedirs(output_datafolder_500)
    if not os.path.exists(scalar_fold):
        os.makedirs(scalar_fold)

    def store_as_wfdb(signame, data, sigfolder, fs):
        channel_itos = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        wfdb.wrsamp(signame,
                    fs=fs,
                    sig_name=channel_itos,
                    p_signal=data,
                    units=['mV'] * len(channel_itos),
                    fmt=['16'] * len(channel_itos),
                    write_dir=sigfolder)

    df_reference = pd.read_csv(os.path.join(root_path, './REFERENCE.csv'))

    label_dict = {1: 'NORM', 2: 'AFIB', 3: '1AVB', 4: 'CLBBB', 5: 'CRBBB', 6: 'PAC', 7: 'VPC', 8: 'STD_', 9: 'STE_'}

    data = {'ecg_id': [], 'filename': [], 'validation': [], 'age': [], 'sex': [], 'scp_codes': []}

    ecg_counter = 0
    for folder in ['TrainingSet1', 'TrainingSet2', 'TrainingSet3']:
        filenames = os.listdir(root_path + folder)
        for filename in tqdm(filenames):
            if filename.split('.')[1] == 'mat':
                ecg_counter += 1
                name = filename.split('.')[0]
                sex, age, sig = loadmat(root_path + folder + '/' + filename)['ECG'][0][0]
                data['ecg_id'].append(ecg_counter)
                data['filename'].append(name)
                data['validation'].append(False)
                data['age'].append(age[0][0])
                data['sex'].append(1 if sex[0] == 'Male' else 0)
                labels = df_reference[df_reference.Recording == name][
                    ['First_label', 'Second_label', 'Third_label']].values.flatten()
                labels = labels[~np.isnan(labels)].astype(int)
                data['scp_codes'].append({label_dict[key]: 100 for key in labels})
                store_as_wfdb(str(ecg_counter), sig.T, output_datafolder_500, 500)
                down_sig = np.array([zoom(channel, .2) for channel in sig])
                store_as_wfdb(str(ecg_counter), down_sig.T, output_datafolder_100, 100)

    df = pd.DataFrame(data)
    df['patient_id'] = df.ecg_id  # One ECG per patient in the CPSC2018 benchmark cohort.
    df = stratisfy_df(df, 'strat_fold')
    df.to_csv(os.path.join(output_folder, 'cpsc_database.csv'))


def stratisfy_df(df, new_col_name, n_folds=10, nr_clean_folds=0):
    # compute qualities as described in PTB-XL report
    quals = []
    for i, row in df.iterrows():
        q = 0
        if 'validated_by_human' in df.columns:
            if row.validated_by_human == True:
                q = 1
        quals.append(q)
    df['quality'] = quals

    # create stratisfied folds according to patients
    pat_ids = np.array(sorted(list(set(df.patient_id.values))))
    plabels = []
    pquals = []
    ecgs_per_patient = []

    for pid in tqdm(pat_ids):
        sel = df[df.patient_id == pid]
        l = np.concatenate([list(d.keys())for d in sel.scp_codes.values])
        if sel.sex.values[0] == 0:
            gender='male'
        else:
            gender='female'
        l = np.concatenate((l, [gender]*len(sel)))
        for age in sel.age.values:
            if age < 20:
                l = np.concatenate((l,['<20']))
            elif age >= 20 and age < 40:
                l = np.concatenate((l,['20-40']))
            elif age >= 40 and age < 60:
                l = np.concatenate((l,['40-60']))
            elif age >= 60 and age < 80:
                l = np.concatenate((l,['60-80']))
            elif age >= 80:
                l = np.concatenate((l,['>=80']))
        plabels.append(l)
        ecgs_per_patient.append(len(sel))
        pquals.append(sel.quality.min())
    classes = sorted(list(set([item for sublist in plabels for item in sublist])))

    stratified_data_ids, stratified_data = stratify(plabels, classes, [1/n_folds]*n_folds, pquals, ecgs_per_patient, nr_clean_folds)

    df[new_col_name] = np.zeros(len(df)).astype(int)
    for fold_i, fold_ids in tqdm(enumerate(stratified_data_ids)):
        ipat_ids = [pat_ids[pid] for pid in fold_ids]
        df.loc[df.patient_id.isin(ipat_ids), new_col_name] = fold_i + 1

    return df


def stratify(data, classes, ratios, qualities, ecgs_per_patient, nr_clean_folds=1):
    """Stratifying procedure. Modified from https://vict0rs.ch/2018/05/24/sample-multilabel-dataset/ (based on Sechidis 2011)

    data is a list of lists: a list of labels, for each sample.
        Each sample's labels should be ints, if they are one-hot encoded, use one_hot=True

    classes is the list of classes each label can take

    ratios is a list, summing to 1, of how the dataset should be split

    qualities: quality per entry (only >0 can be assigned to clean folds; 4 will always be assigned to final fold)

    ecgs_per_patient: list with number of ecgs per sample

    nr_clean_folds: the last nr_clean_folds can only take clean entries

    """
    np.random.seed(0)  # fix the random seed

    # data is now always a list of lists; len(data) is the number of patients; data[i] is the list of all labels for patient i (possibly multiple identical entries)

    # size is the number of ecgs
    size = np.sum(ecgs_per_patient)

    # Organize data per label: for each label l, per_label_data[l] contains the list of patients
    # in data which have this label (potentially multiple identical entries)
    per_label_data = {c: [] for c in classes}
    for i, d in enumerate(data):
        for l in d:
            per_label_data[l].append(i)

    # In order not to compute lengths each time, they are tracked here.
    subset_sizes = [r * size for r in ratios]  # list of subset_sizes in terms of ecgs
    per_label_subset_sizes = {c: [r * len(per_label_data[c]) for r in ratios] for c in
                              classes}  # dictionary with label: list of subset sizes in terms of patients

    # For each subset we want, the set of sample-ids which should end up in it
    stratified_data_ids = [set() for _ in range(len(ratios))]  # initialize empty

    # For each sample in the data set
    print("Assigning patients to folds...")
    size_prev = size + 1  # just for output
    while size > 0:
        if (int(size_prev / 1000) > int(size / 1000)):
            print("Remaining patients/ecgs to distribute:", size, "non-empty labels:",
                  np.sum([1 for l, label_data in per_label_data.items() if len(label_data) > 0]))
        size_prev = size
        # Compute |Di|
        lengths = {
            l: len(label_data)
            for l, label_data in per_label_data.items()
        }  # dictionary label: number of ecgs with this label that have not been assigned to a fold yet
        try:
            # Find label of smallest |Di|
            label = min({k: v for k, v in lengths.items() if v > 0}, key=lengths.get)
        except ValueError:
            # If the dictionary in `min` is empty we get a Value Error.
            # This can happen if there are unlabeled samples.
            # In this case, `size` would be > 0 but only samples without label would remain.
            # "No label" could be a class in itself: it's up to you to format your data accordingly.
            break
        # For each patient with label `label` get patient and corresponding counts
        unique_samples, unique_counts = np.unique(per_label_data[label], return_counts=True)
        idxs_sorted = np.argsort(unique_counts, kind='stable')[::-1]
        unique_samples = unique_samples[
            idxs_sorted]  # this is a list of all patient ids with this label sort by size descending
        unique_counts = unique_counts[idxs_sorted]  # these are the corresponding counts

        # loop through all patient ids with this label
        for current_id, current_count in zip(unique_samples, unique_counts):

            subset_sizes_for_label = per_label_subset_sizes[label]  # current subset sizes for the chosen label

            # if quality is bad remove clean folds (i.e. sample cannot be assigned to clean folds)
            if (qualities[current_id] < 1):
                subset_sizes_for_label = subset_sizes_for_label[:len(ratios) - nr_clean_folds]

            # Find argmax clj i.e. subset in greatest need of the current label
            largest_subsets = np.argwhere(subset_sizes_for_label == np.amax(subset_sizes_for_label)).flatten()

            # if there is a single best choice: assign it
            if len(largest_subsets) == 1:
                subset = largest_subsets[0]
            # If there is more than one such subset, find the one in greatest need of any label
            else:
                largest_subsets2 = np.argwhere(np.array(subset_sizes)[largest_subsets] == np.amax(
                    np.array(subset_sizes)[largest_subsets])).flatten()
                subset = largest_subsets[np.random.choice(largest_subsets2)]

            # Store the sample's id in the selected subset
            stratified_data_ids[subset].add(current_id)

            # There is current_count fewer samples to distribute
            size -= ecgs_per_patient[current_id]
            # The selected subset needs current_count fewer samples
            subset_sizes[subset] -= ecgs_per_patient[current_id]

            # In the selected subset, there is one more example for each label
            # the current sample has
            for l in data[current_id]:
                per_label_subset_sizes[l][subset] -= 1

            # Remove the sample from the dataset, meaning from all per_label dataset created
            for x in per_label_data.keys():
                per_label_data[x] = [y for y in per_label_data[x] if y != current_id]

    # Create the stratified dataset as a list of subsets, each containing the orginal labels
    stratified_data_ids = [sorted(strat) for strat in stratified_data_ids]
    stratified_data = [
        [data[i] for i in strat] for strat in stratified_data_ids
    ]

    # Return both the stratified indexes, to be used to sample the `features` associated with your labels
    # And the stratified labels dataset

    return stratified_data_ids, stratified_data


def select_data(data, labels):
    mlb = MultiLabelBinarizer()
    counts = pd.Series(np.concatenate(labels.all_scp.values)).value_counts()
    counts = counts[counts > 0]
    labels.all_scp = labels.all_scp.apply(lambda x: list(set(x).intersection(set(counts.index.values))))
    labels['all_scp_len'] = labels.all_scp.apply(lambda x: len(x))
    # select
    data = data[labels.all_scp_len > 0]
    annotation = labels[labels.all_scp_len > 0]
    mlb.fit(annotation.all_scp.values)
    labels = mlb.transform(annotation.all_scp.values)
    return data, annotation, labels


def data_slice(data):
    data_process = []
    for dat in data:
        if dat.shape[0] < 1000:
            dat = resample(dat, 1000, axis=0)
        elif dat.shape[0] > 1000:
            dat = dat[:1000, :]
        if dat.shape[1] != 12:
            dat = dat[:, 0:12]
        data_process.append(dat)
    return np.array(data_process)
