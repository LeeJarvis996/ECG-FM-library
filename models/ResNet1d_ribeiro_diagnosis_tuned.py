"""
ResNet (Ribeiro) Model - 1D residual network for 12-lead ECG classification.

Reference
Paper : Ribeiro et al. (2020), Automatic diagnosis of the 12-lead ECG
        using a deep neural network. Nature Communications.
Code  : https://github.com/antonior92/automatic-ecg-diagnosis
"""


import torch.nn as nn
import numpy as np
from layers.Pretrained_Alignment import resampling, reshape_ecg
import torch
from keras.models import load_model
def _padding(downsample, kernel_size):
    """Compute required padding"""
    padding = max(0, int(np.floor((kernel_size - downsample + 1) / 2)))
    return padding


def _downsample(n_samples_in, n_samples_out):
    """Compute downsample rate"""
    downsample = int(n_samples_in // n_samples_out)
    if downsample < 1:
        raise ValueError("Number of samples should always decrease")
    if n_samples_in % n_samples_out != 0:
        raise ValueError("Number of samples for two consecutive blocks "
                         "should always decrease by an integer factor.")
    return downsample


class ResBlock1d(nn.Module):
    """Residual network unit for unidimensional signals."""

    def __init__(self, n_filters_in, n_filters_out, downsample, kernel_size, dropout_rate):
        super(ResBlock1d, self).__init__()
        # Forward path
        padding = _padding(1, kernel_size)
        self.conv1 = nn.Conv1d(n_filters_in, n_filters_out, kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(n_filters_out)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_rate)
        padding = _padding(downsample, kernel_size)
        self.conv2 = nn.Conv1d(n_filters_out, n_filters_out, kernel_size,
                               stride=downsample, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(n_filters_out)
        self.dropout2 = nn.Dropout(dropout_rate)

        # Skip connection
        skip_connection_layers = []
        # Deal with downsampling
        if downsample > 1:
            maxpool = nn.MaxPool1d(downsample, stride=downsample)
            skip_connection_layers += [maxpool]
        # Deal with n_filters dimension increase
        if n_filters_in != n_filters_out:
            conv1x1 = nn.Conv1d(n_filters_in, n_filters_out, 1, bias=False)
            skip_connection_layers += [conv1x1]
        # Build skip conection layer
        if skip_connection_layers:
            self.skip_connection = nn.Sequential(*skip_connection_layers)
        else:
            self.skip_connection = None

    def forward(self, x, y):
        """Residual unit."""
        if self.skip_connection is not None:
            y = self.skip_connection(y)
        else:
            y = y
        # 1st layer
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)

        # 2nd layer
        x = self.conv2(x)
        x += y  # Sum skip connection and main connection
        y = x
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        return x, y



class Model(nn.Module):
    """Residual network for unidimensional signals.
    Parameters
    ----------
    input_dim : tuple
        Input dimensions. Tuple containing dimensions for the neural network
        input tensor. Should be like: ``(n_filters, n_samples)``.
    blocks_dim : list of tuples
        Dimensions of residual blocks.  The i-th tuple should contain the dimensions
        of the output (i-1)-th residual block and the input to the i-th residual
        block. Each tuple shoud be like: ``(n_filters, n_samples)``. `n_samples`
        for two consecutive samples should always decrease by an integer factor.
    dropout_rate: float [0, 1), optional
        Dropout rate used in all Dropout layers. Default is 0.8
    kernel_size: int, optional
        Kernel size for convolutional layers. The current implementation
        only supports odd kernel sizes. Default is 17.
    References
    ----------
    .. [1] K. He, X. Zhang, S. Ren, and J. Sun, "Identity Mappings in Deep Residual Networks,"
           arXiv:1603.05027, Mar. 2016. https://arxiv.org/pdf/1603.05027.pdf.
    .. [2] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in 2016 IEEE Conference
           on Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770-778. https://arxiv.org/pdf/1512.03385.pdf
    """

    def __init__(self, configs, kernel_size=16, dropout_rate=0.8):
        super(Model, self).__init__()
        # First layers
        self.ecg_sample_rate = configs.ecg_sample_rate
        input_dim = (12, 4096)
        blocks_dim = list(zip([64, 128, 196, 256, 320], [4096, 1024, 256, 64, 16]))
        n_filters_in, n_filters_out = input_dim[0], blocks_dim[0][0]
        n_samples_in, n_samples_out = input_dim[1], blocks_dim[0][1]
        downsample = _downsample(n_samples_in, n_samples_out)
        padding = _padding(downsample, kernel_size)
        self.conv1 = nn.Conv1d(n_filters_in, n_filters_out, kernel_size, bias=False,
                               stride=downsample, padding=padding)
        self.bn1 = nn.BatchNorm1d(n_filters_out)
        self.activation = nn.ReLU()
        # Residual block layers
        self.res_blocks = []
        for i, (n_filters, n_samples) in enumerate(blocks_dim[1:]):
            n_filters_in, n_filters_out = n_filters_out, n_filters
            n_samples_in, n_samples_out = n_samples_out, n_samples
            downsample = _downsample(n_samples_in, n_samples_out)
            resblk1d = ResBlock1d(n_filters_in, n_filters_out, downsample, kernel_size, dropout_rate)
            self.add_module('resblock1d_{0}'.format(i), resblk1d)
            self.res_blocks += [resblk1d]

        # Linear layer
        n_filters_last, n_samples_last = blocks_dim[-1]
        last_layer_dim = n_filters_last * n_samples_last
        self.lin = nn.Linear(last_layer_dim, configs.num_class)
        self.n_blk = len(blocks_dim)

        if not configs.random_initialization:
            self.load_weights_to_torch(configs.pretrained_model_path)

    def load_weights_to_torch(self, model_path):
        def keras_to_torch_conv1d(w_keras):
            return torch.tensor(w_keras).permute(2, 1, 0)

        keras_model = load_model(model_path, compile=False)
        keras_layers = {layer.name: layer for layer in keras_model.layers}
        print("Keras layers loaded:", keras_layers.keys())

        for name, layer in keras_layers.items():
            weights = layer.get_weights()
            print(f"\nLayer: {name} ({layer.__class__.__name__})")
            if weights:
                for i, w in enumerate(weights):
                    print(f"  Param {i}: shape = {w.shape}")
            else:
                print("  No weights")

        # First Conv1D (conv1d_1)
        conv1_weights = keras_layers['conv1d_1'].get_weights()
        self.conv1.weight.data.copy_(keras_to_torch_conv1d(conv1_weights[0]))
        print("Loaded conv1")

        # First BN (batch_normalization_1)
        gamma, beta, mean, var = keras_layers['batch_normalization_1'].get_weights()
        self.bn1.weight.data.copy_(torch.tensor(gamma))
        self.bn1.bias.data.copy_(torch.tensor(beta))
        self.bn1.running_mean.copy_(torch.tensor(mean))
        self.bn1.running_var.copy_(torch.tensor(var))
        print("Loaded bn1")

        # ===== Load ResBlocks manually based on known keras layer names ===== #
        resblock_layers = [
            # (conv1_name, bn1_name, conv2_name, bn2_name)
            ('conv1d_3', 'batch_normalization_2', 'conv1d_4', 'batch_normalization_3'),
            ('conv1d_6', 'batch_normalization_4', 'conv1d_7', 'batch_normalization_5'),
            ('conv1d_9', 'batch_normalization_6', 'conv1d_10', 'batch_normalization_7'),
            ('conv1d_12', 'batch_normalization_8', 'conv1d_13', 'batch_normalization_9'),
        ]

        for i, (conv1_name, bn1_name, conv2_name, bn2_name) in enumerate(resblock_layers):
            resblock = getattr(self, f'resblock1d_{i}')

            # conv1
            conv1_weights = keras_layers[conv1_name].get_weights()
            resblock.conv1.weight.data.copy_(keras_to_torch_conv1d(conv1_weights[0]))

            # bn1
            gamma, beta, mean, var = keras_layers[bn1_name].get_weights()
            resblock.bn1.weight.data.copy_(torch.tensor(gamma))
            resblock.bn1.bias.data.copy_(torch.tensor(beta))
            resblock.bn1.running_mean.copy_(torch.tensor(mean))
            resblock.bn1.running_var.copy_(torch.tensor(var))

            # conv2
            conv2_weights = keras_layers[conv2_name].get_weights()
            resblock.conv2.weight.data.copy_(keras_to_torch_conv1d(conv2_weights[0]))

            # bn2
            gamma, beta, mean, var = keras_layers[bn2_name].get_weights()
            resblock.bn2.weight.data.copy_(torch.tensor(gamma))
            resblock.bn2.bias.data.copy_(torch.tensor(beta))
            resblock.bn2.running_mean.copy_(torch.tensor(mean))
            resblock.bn2.running_var.copy_(torch.tensor(var))
            print(f"Loaded resblock{i}")


    def forward(self, x):
        """Implement ResNet1d forward propagation"""
        x = x.transpose(1, 2)
        if self.ecg_sample_rate != 400:
            x = resampling(x, sample_rate=self.ecg_sample_rate, target_sample_rate=400)
        x = reshape_ecg(length=x.shape[2], new_len=4096, input=x)

        # First layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.activation(x)

        # Residual blocks
        y = x
        for blk in self.res_blocks:
            x, y = blk(x, y)

        # Flatten array
        x = x.view(x.size(0), -1)

        # Fully conected layer
        x = self.lin(x)
        return x