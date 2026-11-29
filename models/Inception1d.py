"""
A non-pretrained DNN baseline.

Reference
- Code  : https://github.com/helme/ecg_ptbxl_benchmarking/tree/master/code/models,
    https://github.com/hfawaz/InceptionTime/blob/master/classifiers/inception.py,
     and https://github.com/tcapelle/TimeSeries_fastai/blob/master/inception.py
"""

import torch
import torch.nn as nn


def cd_adaptiveconcatpool(relevant, irrelevant, module):
    mpr, mpi = module.mp.attrib(relevant,irrelevant)
    apr, api = module.ap.attrib(relevant,irrelevant)
    return torch.cat([mpr, apr], 1), torch.cat([mpi, api], 1)
def attrib_adaptiveconcatpool(self,relevant,irrelevant):
    return cd_adaptiveconcatpool(relevant,irrelevant,self)
class AdaptiveConcatPool1d(nn.Module):
    "Layer that concats `AdaptiveAvgPool1d` and `AdaptiveMaxPool1d`."
    def __init__(self, sz =None):
        "Output will be 2*sz or 2 if sz is None"
        super().__init__()
        sz = sz or 1
        self.ap,self.mp = nn.AdaptiveAvgPool1d(sz), nn.AdaptiveMaxPool1d(sz)
    def forward(self, x): return torch.cat([self.mp(x), self.ap(x)], 1)
    def attrib(self,relevant,irrelevant):
        return attrib_adaptiveconcatpool(self,relevant,irrelevant)

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

class Transpose(nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        return x.transpose(self.dim1, self.dim2)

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

def create_head1d(nf, nc, lin_ftrs =None, ps =0.5, bn_final=False, bn=True, act="relu", concat_pooling=True):
    "Model head that takes `nf` features, runs through `lin_ftrs`, and about `nc` classes; added bn and act here"
    lin_ftrs = [2*nf if concat_pooling else nf, nc] if lin_ftrs is None else [2*nf if concat_pooling else nf] + lin_ftrs + [nc]
    ps = listify(ps)
    if len(ps)==1: ps = [ps[0]/2] * (len(lin_ftrs)-2) + ps
    actns = [nn.ReLU(inplace=True) if act=="relu" else nn.ELU(inplace=True)] * (len(lin_ftrs)-2) + [None]
    layers = [AdaptiveConcatPool1d() if concat_pooling else nn.MaxPool1d(2), Flatten()]
    for ni,no,p,actn in zip(lin_ftrs[:-1],lin_ftrs[1:],ps,actns):
        layers += bn_drop_lin(ni,no,bn,p,actn)
    if bn_final: layers.append(nn.BatchNorm1d(lin_ftrs[-1], momentum=0.01))
    return nn.Sequential(*layers)




def conv(in_planes, out_planes, kernel_size=3, stride=1):
    "convolution with padding"
    return nn.Conv1d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                     padding=(kernel_size - 1) // 2, bias=False)


def noop(x): return x


class InceptionBlock1d(nn.Module):
    def __init__(self, ni, nb_filters, kss, stride=1, act='linear', bottleneck_size=32):
        super().__init__()
        self.bottleneck = conv(ni, bottleneck_size, 1, stride) if (bottleneck_size > 0) else noop

        self.convs = nn.ModuleList(
            [conv(bottleneck_size if (bottleneck_size > 0) else ni, nb_filters, ks) for ks in kss])
        self.conv_bottle = nn.Sequential(nn.MaxPool1d(3, stride, padding=1), conv(ni, nb_filters, 1))
        self.bn_relu = nn.Sequential(nn.BatchNorm1d((len(kss) + 1) * nb_filters), nn.ReLU())

    def forward(self, x):
        bottled = self.bottleneck(x)
        out = self.bn_relu(torch.cat([c(bottled) for c in self.convs] + [self.conv_bottle(x)], dim=1))
        return out


class Shortcut1d(nn.Module):
    def __init__(self, ni, nf):
        super().__init__()
        self.act_fn = nn.ReLU(True)
        self.conv = conv(ni, nf, 1)
        self.bn = nn.BatchNorm1d(nf)

    def forward(self, inp, out):
        return self.act_fn(out + self.bn(self.conv(inp)))


class InceptionBackbone(nn.Module):
    def __init__(self, input_channels, kss, depth, bottleneck_size, nb_filters, use_residual):
        super().__init__()

        self.depth = depth
        assert ((depth % 3) == 0)
        self.use_residual = use_residual

        n_ks = len(kss) + 1
        self.im = nn.ModuleList([InceptionBlock1d(input_channels if d == 0 else n_ks * nb_filters,
                                                  nb_filters=nb_filters, kss=kss, bottleneck_size=bottleneck_size) for d
                                 in range(depth)])
        self.sk = nn.ModuleList(
            [Shortcut1d(input_channels if d == 0 else n_ks * nb_filters, n_ks * nb_filters) for d in range(depth // 3)])

    def forward(self, x):

        input_res = x
        for d in range(self.depth):
            x = self.im[d](x)
            if self.use_residual and d % 3 == 2:
                x = (self.sk[d // 3])(input_res, x)
                input_res = x.clone()
        return x


class Model(nn.Module):
    '''inception time architecture'''

    def __init__(self, configs, kernel_size=40, depth=6, bottleneck_size=32, nb_filters=32,
                 use_residual=True, lin_ftrs_head=[128], ps_head=0.5, bn_final_head=False, bn_head=True, act_head="relu",
                 concat_pooling=True):
        super().__init__()
        assert (kernel_size >= 40)
        kernel_size = [k - 1 if k % 2 == 0 else k for k in
                       [kernel_size, kernel_size // 2, kernel_size // 4]]

        layers = [InceptionBackbone(input_channels=configs.enc_in, kss=kernel_size, depth=depth,
                                    bottleneck_size=bottleneck_size, nb_filters=nb_filters, use_residual=use_residual)]

        n_ks = len(kernel_size) + 1
        # head
        head = create_head1d(n_ks * nb_filters, nc=configs.num_class, lin_ftrs=lin_ftrs_head, ps=ps_head,
                             bn_final=bn_final_head, bn=bn_head, act=act_head, concat_pooling=concat_pooling)
        layers.append(head)
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        x = x.transpose(1,2)
        return self.layers(x)

    def get_layer_groups(self):
        depth = self.layers[0].depth
        if (depth > 3):
            return ((self.layers[0].im[3:], self.layers[0].sk[1:]), self.layers[-1])
        else:
            return (self.layers[-1])

    def get_output_layer(self):
        return self.layers[-1][-1]

    def set_output_layer(self, x):
        self.layers[-1][-1] = x


