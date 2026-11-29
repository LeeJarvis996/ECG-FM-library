import scipy.signal as sgn
import numpy as np

def remove_baseline_filter(sample_rate):
    fc = 0.8  # [Hz], cutoff frequency
    fst = 0.2  # [Hz], rejection band
    rp = 0.5  # [dB], ripple in passband
    rs = 40  # [dB], attenuation in rejection band
    wn = fc / (sample_rate / 2)
    wst = fst / (sample_rate / 2)

    filterorder, aux = sgn.ellipord(wn, wst, rp, rs)
    sos = sgn.iirfilter(filterorder, wn, rp, rs, btype='high', ftype='ellip', output='sos')
    return sos

def normalize_data(data, new_min=0, new_max=1):
    '''https://github.com/PKUDigitalHealth/HeartLang/blob/main/datasets/dataset_preprocess/CPSC2018/make_cpsc_dataset.py'''
    min_val = np.min(data)
    max_val = np.max(data)
    normalized_data = (new_max - new_min) * (data - min_val) / (
        max_val - min_val
    ) + new_min
    return normalized_data