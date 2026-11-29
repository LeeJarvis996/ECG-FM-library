import torch
import numpy as np

def freeze_except_prefix(model, prefix):
    """
    Freeze all layers in the model except those that start with the specified prefix.

    Args:
        model (torch.nn.Module): The model to modify.
        prefix (str): The prefix indicating which layers not to freeze.
    """
    for name, param in model.named_parameters():
        # Freeze parameters that do not start with the prefix
        if not name.startswith(prefix):
            param.requires_grad = False


def freeze_all(model):
    for name, param in model.named_parameters():
        param.requires_grad = False