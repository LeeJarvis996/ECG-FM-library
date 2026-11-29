"""
A non-pretrained DNN baseline.

Reference
- Code  : https://github.com/helme/ecg_ptbxl_benchmarking/blob/master/code/models/rnn1d.py
"""


import torch
import torch.nn as nn


def listify(p):
    if p is None: return []
    if isinstance(p, list): return p
    if isinstance(p, (tuple, set)): return list(p)
    return [p]

def bn_drop_lin(n_in, n_out, bn=True, p=0.0, actn=None):
    layers = []
    if bn: layers.append(nn.BatchNorm1d(n_in))
    if p != 0: layers.append(nn.Dropout(p))
    layers.append(nn.Linear(n_in, n_out))
    if actn is not None: layers.append(actn)
    return layers

class Transpose(nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        return x.transpose(self.dim1, self.dim2)

class Lambda(nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)

class AdaptiveConcatPoolRNN(nn.Module):
    def __init__(self, bidirectional):
        super().__init__()
        self.bidirectional = bidirectional

    def forward(self, x):
        # input shape bs, ch, ts
        t1 = nn.AdaptiveAvgPool1d(1)(x)
        t2 = nn.AdaptiveMaxPool1d(1)(x)

        if (self.bidirectional is False):
            t3 = x[:, :, -1]
        else:
            channels = x.size()[1]
            t3 = torch.cat([x[:, :channels, -1], x[:, channels:, 0]], 1)
        out = torch.cat([t1.squeeze(-1), t2.squeeze(-1), t3], 1)  # output shape bs, 3*ch
        return out


class Model(nn.Sequential):
    def __init__(self, configs, lstm=True, hidden_dim=256, num_layers=2,
                 ps_head=0.5, act_head="relu", lin_ftrs_head=[128], bn=True):
        '''
        Configs: {'enc_in': 12 (num_leads), 'model': 'bilstm' or 'lstm', 'num_class': # classes for downstream classification}
        '''
        layers_tmp = []
        layers_tmp.append(Transpose(1,2))
        if configs.model[:2] == 'bi':
            self.bidirectional = True
        else:
            self.bidirectional = False
        layers_tmp.append(Lambda(lambda x: x.transpose(1, 2)))
        layers_tmp.append(Lambda(lambda x: x.transpose(0, 1)))
        if (lstm):
            layers_tmp.append(nn.LSTM(input_size=configs.enc_in, hidden_size=hidden_dim, num_layers=num_layers,
                                      bidirectional=self.bidirectional))
        else:
            layers_tmp.append(nn.GRU(input_size=configs.enc_in, hidden_size=hidden_dim, num_layers=num_layers,
                                     bidirectional=self.bidirectional))
        # pooling
        layers_tmp.append(Lambda(lambda x: x[0].transpose(0, 1)))
        layers_tmp.append(Lambda(lambda x: x.transpose(1, 2)))

        layers_head = []
        layers_head.append(AdaptiveConcatPoolRNN(self.bidirectional))

        # classifier
        nf = 3 * hidden_dim if self.bidirectional is False else 6 * hidden_dim
        lin_ftrs_head = [nf, configs.num_class] if lin_ftrs_head is None else [nf] + lin_ftrs_head + [configs.num_class]
        ps_head = listify(ps_head)
        if len(ps_head) == 1:
            ps_head = [ps_head[0] / 2] * (len(lin_ftrs_head) - 2) + ps_head
        actns = [nn.ReLU(inplace=True) if act_head == "relu" else nn.ELU(inplace=True)] * (len(lin_ftrs_head) - 2) + [
            None]

        for ni, no, p, actn in zip(lin_ftrs_head[:-1], lin_ftrs_head[1:], ps_head, actns):
            layers_head += bn_drop_lin(ni, no, bn, p, actn)
        layers_head = nn.Sequential(*layers_head)
        layers_tmp.append(layers_head)

        super().__init__(*layers_tmp)

    def get_layer_groups(self):
        return (self[-1],)

    def get_output_layer(self):
        return self[-1][-1]

    def set_output_layer(self, x):
        self[-1][-1] = x
