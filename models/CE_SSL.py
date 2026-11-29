"""
CE-SSL backbone + RD-LoRA adaptation — SINGLE-FILE downstream wrapper.

Paper : "CE-SSL: Computation-Efficient Semi-Supervised Learning for ECG-based
         Cardiovascular Diseases Detection" (arXiv 2406.14377)
Code   : https://github.com/KAZABANA/CE-SSL
Weights: base -> base_checkpoint.pkl (CODE-15%);
         medium/large -> https://huggingface.co/KAZABANA/Foundation-Models-for-ECG-classification

Input: 12-lead; CODE resampled to 400 Hz; zero-pad to 6144; band-pass 1-47 Hz; z-score.
Backbone input is (B, 12, 1, T).
"""


import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from typing import List
import random
def get_drop_state(dropout_value=0.2):
    r = random.random()
    if r < dropout_value:
        return 0
    else:
        return 1
def mean_squared_norm(matrix):
    mean_squared_sum = torch.mean(matrix**2)
    return mean_squared_sum

class LoRALayer():
    def __init__(
        self,
        r: int,
        lora_alpha: int,
        lora_dropout: float,
        merge_weights: bool,
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        if lora_dropout > 0.:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        self.merged = False
        self.merge_weights = merge_weights

class Linear(nn.Linear, LoRALayer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.,
        fan_in_fan_out: bool = False, # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        merge_weights: bool = True,
        information: str = 'fisher',
        dropout_coef: float = 0.2,
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                           merge_weights=merge_weights)
        self.dropout_coef = dropout_coef
        self.fan_in_fan_out = fan_in_fan_out
        self.in_features = in_features
        self.out_features = out_features
        self.para_nums = in_features * out_features
        self.information = information
        self.lora_alpha = self.lora_alpha * r
        if r > 0:
            self.lora_A = nn.Parameter(self.weight.new_zeros((r,in_features)))
            self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
            self.scaling = self.lora_alpha / self.r
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False
            self.enable_deactivation = False
        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'lora_A'):
            nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
            nn.init.zeros_(self.lora_B)

    def merge(self):
        if self.enable_deactivation:
            self.weight.data = self.weight.data +  (1- self.dropout_coef) * self.lora_B @ self.lora_A * self.scaling
        else:
            self.weight.data = self.weight.data + self.lora_B @ self.lora_A * self.scaling
        self.merged = True

    def forward(self, x: torch.Tensor):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        if self.r == 0 or self.merged:
            return F.linear(x, T(self.weight), bias=self.bias)
        elif self.enable_deactivation and get_drop_state(self.dropout_coef) == 0:
            result = F.linear(x, T(self.weight), bias=self.bias)
            return result
        else:
            result = F.linear(x, T(self.weight) + self.lora_B @ self.lora_A * self.scaling, bias=self.bias)
            return result
    def estimate_grad(self):
        if self.r == 0:
            if self.information == 'fisher':
                estimated_w_grad = mean_squared_norm(self.weight.grad)
            else:
                estimated_w_grad = mean_squared_norm(torch.mul(self.weight,self.weight.grad))
        else:
            with torch.no_grad():
                if self.information == 'fisher':
                    estimated_w_grad = mean_squared_norm(self.lora_B.grad @ self.lora_A)
                else:
                    estimated_w_grad = mean_squared_norm(torch.mul(self.weight,self.lora_B.grad @ self.lora_A))
        return estimated_w_grad.detach().cpu().numpy().item()
class ConvLoRA_split(nn.Module, LoRALayer):
    def __init__(self, conv_module, in_channels, out_channels, kernel_size, r=0, lora_alpha=1, lora_dropout=0., merge_weights=True, information='fisher',dropout_coef=0.2,**kwargs):
        super(ConvLoRA_split, self).__init__()
        self.conv = conv_module(in_channels, out_channels, kernel_size, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, merge_weights=merge_weights)
        self.dropout_coef = dropout_coef
        self.lora_alpha = self.lora_alpha * r
        # Actual trainable parameters
        if r > 0:
            if isinstance(kernel_size, int):
                self.in_features = in_channels * kernel_size
                self.out_features= out_channels//self.conv.groups*kernel_size
                self.lora_A = nn.Parameter(self.conv.weight.new_zeros((r, self.in_features)))
                self.lora_B = nn.Parameter(self.conv.weight.new_zeros((self.out_features, r)))
            else:
                self.in_features = in_channels * kernel_size[1]
                self.out_features= out_channels//self.conv.groups*kernel_size[0]
                self.lora_A = nn.Parameter(self.conv.weight.new_zeros((r, self.in_features)))
                self.lora_B = nn.Parameter(self.conv.weight.new_zeros((self.out_features, r)))
            self.scaling = self.lora_alpha / self.r
            self.conv.weight.requires_grad = False
            self.enable_deactivation = False
        self.reset_parameters()
        self.merged = False
        self.information = information

    def reset_parameters(self):
        self.conv.reset_parameters()
        if hasattr(self, 'lora_A'):
            nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
            nn.init.zeros_(self.lora_B)

    def merge(self):
        if self.enable_deactivation:
            self.conv.weight.data = self.conv.weight.data + (1-self.dropout_coef) * (self.lora_B @ self.lora_A).view(self.conv.weight.shape) * self.scaling
        else:
            self.conv.weight.data = self.conv.weight.data + (self.lora_B @ self.lora_A).view(self.conv.weight.shape) * self.scaling
        self.merged = True

    def forward(self, x):
        if self.r == 0 or self.merged:
            return self.conv(x)
        elif self.enable_deactivation and get_drop_state(self.dropout_coef) == 0:
            return self.conv(x)
        else:
            return self.conv._conv_forward(x,
                    self.conv.weight + (self.lora_B @ self.lora_A).view(self.conv.weight.shape) * self.scaling,
                    self.conv.bias)

    def estimate_grad(self):
        if self.r == 0:
            if self.information == 'fisher':
                estimated_w_grad = mean_squared_norm(self.conv.weight.grad)
            else:
                estimated_w_grad =  mean_squared_norm(torch.mul(self.conv.weight,self.conv.weight.grad))
        else:
            with torch.no_grad():
                if self.information == 'fisher':
                    estimated_w_grad = mean_squared_norm(self.lora_B.grad @ self.lora_A)
                else:
                    estimated_w_grad =  mean_squared_norm(torch.mul(self.conv.weight,(self.lora_B.grad @ self.lora_A).view(self.conv.weight.shape)))
        return estimated_w_grad.detach().cpu().numpy().item()

class MergedLinear(nn.Linear, LoRALayer):
    # LoRA implemented in a dense layer
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.,
        enable_lora: List[bool] = [False],
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        information : str = 'fisher',
        dropout_coef: float = 0.2,
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                           merge_weights=merge_weights)
        assert out_features % len(enable_lora) == 0, \
            'The length of enable_lora must divide out_features'
        self.enable_lora = enable_lora
        self.fan_in_fan_out = fan_in_fan_out
        self.r = r
        self.out_features = out_features
        self.information = information
        self.dropout_coef = dropout_coef
        self.lora_alpha = self.lora_alpha * r
        if r > 0 and any(enable_lora):
            self.lora_A = nn.Parameter(
                self.weight.new_zeros((r * sum(enable_lora), in_features)))
            self.lora_B = nn.Parameter(
                self.weight.new_zeros((out_features // len(enable_lora) * sum(enable_lora), r))
            ) # weights for Conv1D with groups=sum(enable_lora)
            self.scaling = self.lora_alpha / self.r
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False
            # Compute the indices
            self.lora_ind = self.weight.new_zeros(
                (out_features, ), dtype=torch.bool
            ).view(len(enable_lora), -1)
            self.lora_ind[enable_lora, :] = True
            self.lora_ind = self.lora_ind.view(-1)
            self.enable_deactivation = False
        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)
    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'lora_A'):
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
    def zero_pad(self, x):
        result = x.new_zeros((len(self.lora_ind), *x.shape[1:]))
        result[self.lora_ind] = x
        return result
    def merge_AB(self):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        delta_w = F.conv1d(
            self.lora_A.unsqueeze(0),
            self.lora_B.unsqueeze(-1),
            groups=sum(self.enable_lora)
        ).squeeze(0)
        return T(self.zero_pad(delta_w))
    def estimate_grad(self):
        if self.r == 0:
            if self.information == 'fisher':
                estimated_w_grad = mean_squared_norm(self.weight.grad)
            else:
                estimated_w_grad = mean_squared_norm(torch.mul(self.weight,self.weight.grad))
        else:
            with torch.no_grad():
                if self.information == 'fisher':
                    estimated_w_grad = 0
                    hidden_dim = self.out_features // 3
                    for i in range(3):
                        if self.enable_lora[i]:
                            estimated_w_grad += mean_squared_norm(self.lora_B.grad[i*hidden_dim:(i+1) * hidden_dim,:]
                                                                  @ self.lora_A[i*self.r: (i+1) * self.r,:])
                    estimated_w_grad = estimated_w_grad/sum(self.enable_lora)
                else:
                    estimated_w_grad = 0
                    hidden_dim = self.out_features//3
                    flag = 0
                    for i in range(3):
                        if self.enable_lora[i]:
                            estimated_w_grad += mean_squared_norm(torch.mul(self.weight[:,i*hidden_dim:(i+1) * hidden_dim].T,
                                                    self.lora_B.grad[flag*hidden_dim:(flag+1) * hidden_dim,:]
                                                    @ self.lora_A[flag*self.r: (flag+1) * self.r,:]))
                            flag += 1
                    estimated_w_grad = estimated_w_grad/sum(self.enable_lora)
        return estimated_w_grad.detach().cpu().numpy().item()

    def merge(self):
        if self.enable_deactivation:
            self.weight.data = self.weight.data + (1-self.dropout_coef) * self.merge_AB() * self.scaling
        else:
            self.weight.data = self.weight.data + self.merge_AB() * self.scaling
        self.merged = True

    def forward(self, x: torch.Tensor):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        if self.r == 0 or self.merged:
            return F.linear(x, T(self.weight), bias=self.bias)
        else:
            result = F.linear(x, T(self.weight), bias=self.bias)
            if not self.enable_deactivation or get_drop_state(self.dropout_coef) == 1:
                result += self.lora_dropout(x) @ T(self.merge_AB().T) * self.scaling
            return result

class Attention(nn.Module): # copy from https://github.com/microsoft/LoRA/blob/main/examples/NLG/src/model.py
    def __init__(self, nx, n_ctx, config, dropout_coef, scale=False,information='fisher'):
        super(Attention, self).__init__()
        n_state = nx  # in Attention: n_state=768 (nx=n_embd)
        assert n_state % config['n_head'] == 0
        self.register_buffer("bias", torch.tril(torch.ones(n_ctx, n_ctx)).view(1, 1, n_ctx, n_ctx))
        self.n_head = config['n_head']
        self.split_size = n_state
        self.scale = scale
        self.c_attn = MergedLinear(
            nx, n_state * 3,
            r=config['r'],
            lora_alpha=config['lora_attn_alpha'],
            lora_dropout=config['lora_dropout'],
            enable_lora=[True, True, True],
            fan_in_fan_out=True,
            merge_weights=False,
            information=information,
            dropout_coef=dropout_coef
        )
        self.c_proj = Conv1D(n_state, nx)

        self.config = config

    def _attn(self, q, k, v, len_kv=None):
        w = torch.matmul(q, k)
        if self.scale:
            w = w / math.sqrt(v.size(-1))
        nd, ns = w.size(-2), w.size(-1)
        b = self.bias[:, :, ns-nd:ns, :ns]
        w = w * b - 1e10 * (1 - b)

        if len_kv is not None:
            _len = torch.arange(k.size(-1), device=k.device)
            _input_msk =  _len[None, :] >= (len_kv)[:, None]
            w = w.masked_fill(_input_msk.unsqueeze(1).unsqueeze(2), -1.0e10)

        w = nn.Softmax(dim=-1)(w)
        return torch.matmul(w, v)

    def merge_heads(self, x):
        x = x.permute(0, 2, 1, 3).contiguous()
        new_x_shape = x.size()[:-2] + (x.size(-2) * x.size(-1),)
        return x.view(*new_x_shape)  # in Tensorflow implem: fct merge_states

    def split_heads(self, x, k=False):
        new_x_shape = x.size()[:-1] + (self.n_head, x.size(-1) // self.n_head)
        x = x.view(*new_x_shape)  # in Tensorflow implem: fct split_states
        if k:
            return x.permute(0, 2, 3, 1).contiguous()  # (batch, head, head_features, seq_length)
        else:
            return x.permute(0, 2, 1, 3).contiguous()  # (batch, head, seq_length, head_features)

    def forward(self, x, history=None, layer_past=None, len_past=None):
        x = self.c_attn(x)
        query, key, value = x.split(self.split_size, dim=2)
        query = self.split_heads(query)
        key = self.split_heads(key, k=True)
        value = self.split_heads(value)


        len_kv = None

        if layer_past is not None:
            # key : (batch, head, head_features, seq_length)
            # value : (batch, head, seq_length, head_features)
            # layer_past, key : (batch, head, seq_length, head_features)
            if len_past is None:
                past_key, past_value = layer_past[0].transpose(-2, -1), layer_past[1]  # transpose back cf below
                key = torch.cat((past_key, key), dim=-1)
                value = torch.cat((past_value, value), dim=-2)
            else:
                key_seq = key.shape[-1]
                assert key_seq == 1

                _batch = torch.arange(0, key.shape[0], dtype=torch.long, device=key.device)

                past_key, past_value = layer_past[0], layer_past[1]

                past_key[_batch,:,len_past,:] = key.squeeze(-1)
                past_value[_batch,:,len_past,:] = value.squeeze(-2)

                key = past_key.transpose(-2, -1)
                value = past_value

                len_kv = len_past + 1

        present = torch.stack((key.transpose(-2, -1), value))  # transpose to have same shapes for stacking
        a = self._attn(query, key, value, len_kv = len_kv)
        a = self.merge_heads(a)
        a = self.c_proj(a)
        return a, present

class Conv1D(nn.Module):
    def __init__(self, nf, nx):
        super(Conv1D, self).__init__()
        self.nf = nf
        w = torch.empty(nx, nf)
        nn.init.normal_(w, std=0.02)
        self.weight = Parameter(w)
        self.bias = Parameter(torch.zeros(nf))

    def forward(self, x):
        size_out = x.size()[:-1] + (self.nf,)
        x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        x = x.view(*size_out)
        return x

class Conv2d(ConvLoRA_split):
    def __init__(self, *args, **kwargs):
        super(Conv2d, self).__init__(nn.Conv2d, *args, **kwargs)




import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict
from copy import deepcopy
import numpy as np
from typing import Optional
from torch.optim.optimizer import Optimizer
import math
from torch.nn.functional import binary_cross_entropy_with_logits
def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2
def Cutmix(x, y, device, alpha=0.75):
    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(x.size()[0]).to(device)
    x = x.permute(0,2,1,3)
    y_a = y
    y_b = y[rand_index]
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[rand_index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    y_mix = lam * y_a + (1 - lam) * y_b
    return  x.permute(0,2,1,3), y_mix

class PositionalEncoding(nn.Module):
    def __init__(self, hidden_dim, max_len=200):
        super(PositionalEncoding, self).__init__()

        positional_encoding = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim))
        positional_encoding[:, 0::2] = torch.sin(position * div_term)
        positional_encoding[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('positional_encoding', positional_encoding)

    def forward(self, x):
        x = x + self.positional_encoding[:x.size(1), :]
        return x

class TransformerLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads,rank_list, dropout_coef, seq_length=96,information='fisher'):
        super(TransformerLayer, self).__init__()
        config = {'n_head':num_heads, 'r':rank_list[0], 'lora_attn_alpha':1,'lora_dropout':0.0}
        self.self_attention = Attention(hidden_dim, seq_length, config, scale=True,information=information, dropout_coef = dropout_coef)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc1 = Linear(hidden_dim, 4 * hidden_dim,r=rank_list[1],information=information, dropout_coef = dropout_coef)
        self.fc2 = Linear(4 * hidden_dim, hidden_dim,r=rank_list[2],information=information, dropout_coef = dropout_coef)

    def feed_forward(self,x):
        x = F.leaky_relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def compute_grad_layer(self):
        grad_list=[self.self_attention.c_attn.estimate_grad(),self.fc1.estimate_grad(),self.fc2.estimate_grad()]
        return grad_list

    def freeze_A_grad_layer(self):
        self.self_attention.c_attn.lora_A.requires_grad = False
        self.fc1.lora_A.requires_grad = False
        self.fc2.lora_A.requires_grad = False
        return

    def forward(self, x):
        x = x + self.self_attention(self.norm1(x))[0]
        x = x + self.feed_forward(self.norm2(x))
        return x

    def reset_rank_state(self):
        self.self_attention.c_attn.enable_deactivation = not self.self_attention.c_attn.enable_deactivation
        self.fc1.enable_deactivation = not self.fc1.enable_deactivation
        self.fc2.enable_deactivation = not self.fc2.enable_deactivation
        return

    def merge_layer(self):
        self.self_attention.c_attn.merge()
        self.fc1.merge()
        self.fc2.merge()
        return

class MyResidualBlock(nn.Module):
    def __init__(self,input_complexity,output_complexity,stride,downsample,rank_list,dropout_coef,information='fisher'):
        super(MyResidualBlock,self).__init__()
        self.downsample = downsample
        self.stride = stride if self.downsample else 1
        K = 9
        P = (K-1)//2
        self.conv1 = Conv2d(in_channels=input_complexity,
                               out_channels=output_complexity,
                               kernel_size=(1,K),
                               stride=(1,self.stride),
                               padding=(0,P),
                               bias=True,r=rank_list[0],information=information,dropout_coef=dropout_coef)
        self.bn1 = nn.BatchNorm2d(output_complexity)

        self.conv2 = Conv2d(in_channels=output_complexity,
                               out_channels=output_complexity,
                               kernel_size=(1,K),
                               padding=(0,P),
                               bias=True,r=rank_list[1],information=information,dropout_coef=dropout_coef)
        self.bn2 = nn.BatchNorm2d(output_complexity)

        if self.downsample:
            self.idfunc_0 = nn.AvgPool2d(kernel_size=(1,self.stride),stride=(1,self.stride))
            self.conv3 = Conv2d(in_channels=input_complexity,
                                      out_channels=output_complexity,
                                      kernel_size=(1,1),
                                      bias=True,r=rank_list[2],information=information,dropout_coef=dropout_coef)

    def forward(self, x):
        identity = x
        x = F.leaky_relu(self.bn1(self.conv1(x)))
        x = F.leaky_relu(self.bn2(self.conv2(x)))
        if self.downsample:
            identity = self.idfunc_0(identity)
            identity = self.conv3(identity)
        x = x+identity
        return x

    def compute_grad_layer(self):
        grad_list=[self.conv1.estimate_grad(),self.conv2.estimate_grad(),self.conv3.estimate_grad()]
        return grad_list

    def freeze_A_grad_layer(self):
        self.conv1.lora_A.requires_grad = False
        self.conv2.lora_A.requires_grad = False
        self.conv3.lora_A.requires_grad = False
        return

    def reset_rank_state(self):
        self.conv1.enable_deactivation = not self.conv1.enable_deactivation
        self.conv2.enable_deactivation = not self.conv2.enable_deactivation
        self.conv3.enable_deactivation = not self.conv3.enable_deactivation
        return

    def merge_layer(self):
        self.conv1.merge()
        self.conv2.merge()
        self.conv3.merge()
        return
class NN_default(nn.Module):
    def __init__(self,nOUT,complexity,inputchannel,num_layers=35,rank_list=32,information='fisher',num_encoder_layers=3,dropout_coef=0.2):
        super(NN_default,self).__init__()

        stride = 4
        self.num_layers = num_layers
        self.num_encoder_layers=num_encoder_layers
        self.num_classifier_layers=2
        assert (num_layers-3*self.num_encoder_layers-self.num_classifier_layers) % 3 == 0
        if isinstance(rank_list, int):
            self.rank_list = (np.zeros(num_layers)+rank_list).astype(int)
        else:
            self.rank_list = rank_list

        self.encoder_layers = nn.ModuleList(
                [MyResidualBlock(inputchannel, complexity, stride, downsample=True, rank_list=self.rank_list[0:3],information=information,dropout_coef=dropout_coef)])
        self.encoder_layers += nn.ModuleList(
                [MyResidualBlock(complexity, complexity, stride, downsample=True, rank_list=self.rank_list[3*(i+1):3*(i+2)],information=information,dropout_coef=dropout_coef) for i in range(self.num_encoder_layers-1)])

        self.classifier = nn.ModuleList(
            [Linear(complexity,complexity, r=self.rank_list[num_layers-2-i],merge_weights=False,information=information,dropout_coef=dropout_coef) for i in range(self.num_classifier_layers-1)]
        )
        self.classifier += nn.ModuleList([Linear(complexity,nOUT, r=0,merge_weights=False,information=information,dropout_coef=dropout_coef)])

        self.num_transformer_layers=self.num_layers-(3*self.num_encoder_layers+self.num_classifier_layers)
        complexity=complexity
        self.transformer_layers = nn.ModuleList(
            [TransformerLayer(complexity, num_heads=16,seq_length=96,rank_list=self.rank_list[3*(i+self.num_encoder_layers):3*(i+1+self.num_encoder_layers)],information=information,dropout_coef=dropout_coef) for i in range(self.num_transformer_layers // 3)]
        )

        self.position_encoding = PositionalEncoding(complexity)
        self.pool = nn.AdaptiveMaxPool1d(output_size=1)
        self.Pretrained = False

    def compute_grad(self):
        grad_list=[]
        for layer in self.encoder_layers:
            grad_list.extend(layer.compute_grad_layer())

        for layer in self.transformer_layers:
            grad_list.extend(layer.compute_grad_layer())

        for layer in self.classifier:
            if layer.r > 0:
                grad_list.extend([layer.estimate_grad()])

        return grad_list

    def network_rank_state_reset(self):
        for layer in self.encoder_layers:
            layer.reset_rank_state()

        for layer in self.transformer_layers:
            layer.reset_rank_state()

    def merge_net(self):
        for layer in self.encoder_layers:
            layer.merge_layer()

        for layer in self.transformer_layers:
            layer.merge_layer()

        for layer in self.classifier:
            if layer.r > 0:
                layer.merge()
        return

    def freeze_A_grad(self):
        for layer in self.encoder_layers:
            layer.freeze_A_grad_layer()

        for layer in self.transformer_layers:
            layer.freeze_A_grad_layer()

        for layer in self.classifier:
            layer.lora_A.requires_grad = False
        return

    def feature_extraction(self, x, semi_flag = False):
        for layer in self.encoder_layers:
            x = layer(x)
        if semi_flag:
            x = x[0:len(x)//2,:,:,:]
        x = x.squeeze(2).permute(0, 2, 1)
        x = self.position_encoding(x)
        for layer in self.transformer_layers:
            x = layer(x)
        x = x.permute(0, 2, 1)
        x = self.pool(x).squeeze(2)
        return x

    def forward(self, x, semi_flag = False):
        x = self.feature_extraction(x, semi_flag)

        for layer in self.classifier:
            x = layer(x)
        return x
def gaussian_noise(input, std,device):
    input_shape =input.size()
    noise = torch.normal(mean=0, std=std, size =input_shape)
    noise = noise.to(device)
    return input + noise

def filp_time(input):
    input=torch.flip(input,[3])
    return input

def filp_channel(input):
    rand_index=torch.randperm(input.shape[1])
    input=input[:,rand_index,:,:]
    return input

def dropout_burst(input):
    for i in range(input.shape[1]):
        length=np.random.randint(input.shape[3]/2)
        discard_start=np.random.randint(length,input.shape[3]-length)
        input[:,i,:,discard_start-length:discard_start+length]=0
    return input

def tar_augmentation(input, type,device):
    if type=='Weak':
        aug_type=np.random.randint(4)
        if aug_type == 0:
            input = filp_time(input)
        if aug_type == 1:
            input = dropout_burst(input)
        if aug_type == 2:
            input = gaussian_noise(input, 0.05, device)
        if aug_type == 3:
            input = filp_channel(input)
    elif type=='Strong':
        aug_list = [0,1,2,3]
        std = 0.5
        aug_que=np.unique(np.random.choice(aug_list, 4))
        np.random.shuffle(aug_que)
        for aug_type in aug_que:
            if aug_type == 0:
                input = filp_time(input)
            if aug_type == 1:
                input = dropout_burst(input)
            if aug_type == 2:
                input = gaussian_noise(input, std, device)
            if aug_type == 3:
                input = filp_channel(input)
    return input


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.eps = 1e-6
    def forward(self, inputs, targets):
        inputs = inputs.sigmoid()
        loss = -self.alpha * (1 - inputs) ** self.gamma * targets * torch.log(inputs+self.eps) \
               - (1 - self.alpha) * inputs ** self.gamma * (1 - targets) * torch.log(1 - inputs+self.eps)

        if self.reduction == 'none':
            return loss
        elif self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            raise ValueError(f"Invalid reduction mode: {self.reduction}")


class DistributionBalancedLoss(nn.Module):
#https://github.com/tensorsense/faceflow/blob/d6059a28265d28392bde28c31f24ac9ec77901f0/lib/losses/db.py#L3
    def __init__(
        self,
        reduction="mean",
        pos_counts=None,
        neg_counts=None,
    ):
        super().__init__()

        self.reduction = reduction
        self.cls_criterion = binary_cross_entropy_with_logits

        # focal loss params
        self.gamma = 2.0
        self.balance_param = 2.0

        # mapping function params
        self.map_alpha = 0.1
        self.map_beta = 10.0
        self.map_gamma = 0.2

        self.pos_count = torch.from_numpy(pos_counts).float()
        self.neg_count = torch.from_numpy(neg_counts).float()
        self.num_classes = self.pos_count.shape[0]
        self.train_num = self.pos_count[0] + self.neg_count[0]

        # regularization params
        self.neg_scale = 2.0
        init_bias = 0.05

        self.init_bias = (
            -torch.log(self.train_num / self.pos_count - 1) * init_bias / self.neg_scale
        )
        self.freq_inv = torch.ones(self.pos_count.shape) / self.pos_count

    def forward(self, cls_score, label):
        cls_score = cls_score.clone()
        weight = self.rebalance_weight(label.float())
        cls_score, weight = self.logit_reg_functions(label.float(), cls_score, weight)

        logpt = -self.cls_criterion(
            cls_score.clone(), label, weight=None, reduction="none"
        )
        pt = torch.exp(logpt)
        loss = self.cls_criterion(
            cls_score, label.float(), weight=weight, reduction="none"
        )
        loss = ((1 - pt) ** self.gamma) * loss
        loss = self.balance_param * loss

        if self.reduction == "none":
            pass
        elif self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            self.reduction = loss.sum()

        return loss

    def logit_reg_functions(self, labels, logits, weight=None):
        self.init_bias = self.init_bias.to(logits)
        logits += self.init_bias
        logits = logits * (1 - labels) * self.neg_scale + logits * labels
        weight = weight / self.neg_scale * (1 - labels) + weight * labels
        return logits, weight

    def rebalance_weight(self, gt_labels):
        self.freq_inv = self.freq_inv.to(gt_labels)
        repeat_rate = torch.sum(gt_labels.float() * self.freq_inv, dim=1, keepdim=True)
        pos_weight = self.freq_inv.clone().detach().unsqueeze(0) / repeat_rate
        # pos and neg are equally treated
        weight = (
            torch.sigmoid(self.map_beta * (pos_weight - self.map_gamma))
            + self.map_alpha
        )
        return weight

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = inputs.sigmoid()

        intersection = (inputs * targets).sum(dim=1)
        union = inputs.sum(dim=1) + targets.sum(dim=1)

        dice_score = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1. - dice_score.mean()

        return dice_loss

# ===== benchmark wrapper =====
from layers.Pretrained_Alignment import resampling, reshape_ecg

import os, re
_CFG = {
    "tinylight": (14, 64),
    "tiny":      (23, 128),
    "light":     (35, 128),
    "base":      (35, 256),
    "mediumv2":  (35, 512),
    "medium":    (47, 512),
    "large":     (47, 768),
}
_NAME_ORDER = ["tinylight", "mediumv2", "tiny", "light", "medium", "large", "base"]


def _unwrap_state_dict(ckpt):
    sd = ckpt
    for k in ("state_dict", "model", "net", "model_state_dict"):
        if isinstance(ckpt, dict) and k in ckpt and isinstance(ckpt[k], dict):
            sd = ckpt[k]; break
    return {k.replace("module.", ""): v for k, v in sd.items()}


def _infer_arch_from_ckpt(sd):
    complexity = None
    for k, v in sd.items():
        if k.endswith("encoder_layers.0.conv1.conv.weight"):
            complexity = v.shape[0]; break
    idxs = set()
    for k in sd:
        m = re.search(r"transformer_layers\.(\d+)\.", k)
        if m:
            idxs.add(int(m.group(1)))
    T = len(idxs)                                    # number of transformer blocks
    num_layers = 3 * T + 11 if T > 0 else None       # 3*Tconv(=3) + 3*T + 2*cls
    return num_layers, complexity


def _arch_from_filename(path):
    name = os.path.basename(str(path)).lower()
    for key in _NAME_ORDER:
        if key in name:
            return _CFG[key], key
    return None, None


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.ecg_sample_rate = configs.ecg_sample_rate
        self.num_class = configs.num_class
        self.target_rate = getattr(configs, "ce_ssl_target_rate", 400)
        self.target_len = getattr(configs, "ce_ssl_input_len", 6144)
        self.rank = getattr(configs, "ce_ssl_rank", 16)
        self.deactivation_p = getattr(configs, "ce_ssl_p", 0.2)

        sd = None
        num_layers = complexity = None
        src = "default"
        if not configs.random_initialization:
            path = configs.pretrained_model_path
            sd = _unwrap_state_dict(torch.load(path, map_location="cpu"))
            num_layers, complexity = _infer_arch_from_ckpt(sd)
            if num_layers is not None and complexity is not None:
                src = "checkpoint-dims"
            fn_cfg, fn_name = _arch_from_filename(path)
            if num_layers is None and fn_cfg is not None:
                num_layers, complexity = fn_cfg; src = f"filename('{fn_name}')"
            elif fn_cfg is not None and (num_layers, complexity) != fn_cfg:
                print(f"[CE-SSL] NOTE: filename suggests '{fn_name}' {fn_cfg} but checkpoint "
                      f"dims say {(num_layers, complexity)} -> using checkpoint dims.")
        if num_layers is None or complexity is None:
            cfg = getattr(configs, "ce_ssl_config", "base")
            num_layers, complexity = _CFG[cfg]; src = f"configs/default('{cfg}')"

        self.num_layers, self.complexity = num_layers, complexity
        print(f"[CE-SSL] backbone arch = (num_layers={num_layers}, complexity={complexity}) "
              f"[source: {src}]")

        self.backbone = NN_default(nOUT=self.num_class, complexity=complexity,
                                   inputchannel=12, num_layers=num_layers,
                                   rank_list=self.rank, dropout_coef=self.deactivation_p)

        if not configs.random_initialization:
            self._load_pretrained(sd, configs.pretrained_model_path)
        else:
            print(f"[CE-SSL] random_initialization=True -> backbone from scratch "
                  f"(RD-LoRA still active).")

        self._n_lora = 0
        for m in self.backbone.modules():
            if hasattr(m, "enable_deactivation"):
                m.enable_deactivation = True
                m.merged = False
                self._n_lora += 1
        self._merged = False
        self._snapshot = None

        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in self.parameters())
        print(f"[CE-SSL] RD-LoRA r={self.rank}, p={self.deactivation_p}, "
              f"{self._n_lora} low-rank layers; trainable {n_train:,}/{n_tot:,} "
              f"({100*n_train/n_tot:.1f}%) = lora_A/B + classifier head (W0 frozen).")

    def _load_pretrained(self, sd, path):
        print(f"[CE-SSL] loading pretrained backbone W0 from {path} ...")
        msd = self.backbone.state_dict()
        # tensors we can actually load: name present AND shape matches
        keep = {k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}
        missing, unexpected = self.backbone.load_state_dict(keep, strict=False)

        # ---- coverage report: how much of THIS model architecture got loaded ----
        n_model_tensors = len(msd)
        n_model_params = sum(v.numel() for v in msd.values())
        n_loaded_tensors = len(keep)
        n_loaded_params = sum(msd[k].numel() for k in keep)
        # backbone W0 = base weights only (exclude the freshly-added lora_A/B)
        w0_keys = [k for k in msd if ("lora_A" not in k and "lora_B" not in k)]
        n_w0_tensors = len(w0_keys)
        n_w0_params = sum(msd[k].numel() for k in w0_keys)
        loaded_w0_tensors = sum(1 for k in keep if k in w0_keys)
        loaded_w0_params = sum(msd[k].numel() for k in keep if k in w0_keys)

        print(f"[CE-SSL] ===== checkpoint load coverage =====")
        print(f"[CE-SSL] whole model : {n_loaded_tensors}/{n_model_tensors} tensors "
              f"({100*n_loaded_tensors/n_model_tensors:.1f}%), "
              f"{n_loaded_params:,}/{n_model_params:,} params "
              f"({100*n_loaded_params/max(n_model_params,1):.1f}%) loaded")
        print(f"[CE-SSL] backbone W0 : {loaded_w0_tensors}/{n_w0_tensors} tensors "
              f"({100*loaded_w0_tensors/max(n_w0_tensors,1):.1f}%), "
              f"{loaded_w0_params:,}/{n_w0_params:,} params "
              f"({100*loaded_w0_params/max(n_w0_params,1):.1f}%) loaded "
              f"<-- key number: most of W0 should be loaded")
        print(f"[CE-SSL] not loaded  : missing={len(missing)} (fresh: lora_A/B + new head), "
              f"unexpected={len(unexpected)}, dropped_from_ckpt={len(sd)-len(keep)} "
              f"(e.g. 6-class pretrain head)")
        if n_w0_tensors and loaded_w0_tensors / n_w0_tensors < 0.5:
            print(f"[CE-SSL] WARNING: <50% of backbone W0 loaded -- likely a key-name/"
                  f"prefix mismatch. Inspect checkpoint keys vs model.state_dict().")

    def train(self, mode: bool = True):
        if mode and getattr(self, "_merged", False):
            self.backbone.load_state_dict(self._snapshot)
            for m in self.backbone.modules():
                if hasattr(m, "merged"):
                    m.merged = False
            self._merged = False
            self._snapshot = None
        elif (not mode) and (not getattr(self, "_merged", False)):
            self._snapshot = {k: v.detach().clone()
                              for k, v in self.backbone.state_dict().items()}
            self.backbone.merge_net()
            self._merged = True
        return super().train(mode)

    def forward(self, x):
        x = x.transpose(1, 2)
        if self.ecg_sample_rate != self.target_rate:
            x = resampling(x, sample_rate=self.ecg_sample_rate,
                           target_sample_rate=self.target_rate)
        x = reshape_ecg(x.shape[-1], self.target_len, x).float()
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        x = (x - mean) / (std + 1e-6)
        x = x.unsqueeze(2)
        return self.backbone(x)