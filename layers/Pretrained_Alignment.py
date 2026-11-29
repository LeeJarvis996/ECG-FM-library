import scipy.signal as sgn
import torch

def resampling(input, sample_rate, target_sample_rate):
    device = input.device
    data = []
    for sample in input:
        data.append(torch.from_numpy(sgn.resample_poly(sample.cpu().numpy(), up=target_sample_rate, down=sample_rate, axis=-1)))
    data = torch.stack(data).to(device)
    return data


def reshape_ecg(length, new_len, input):
    device = input.device
    if new_len == length:
        return input
    elif new_len > length:  # Zero pad
        ecg_reshaped = torch.zeros([input.shape[0], input.shape[1], new_len])
        pad = (new_len - length) // 2
        ecg_reshaped[..., pad:length + pad] = input
        return ecg_reshaped.to(device)
    else:  # cut
        extra = (length - new_len) // 2
        input = input[:, :, extra:new_len + extra]
        return input