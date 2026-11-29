"""Classifier initialization utilities."""

import torch
import torch.nn as nn


def initialize_output_bias_from_train_prior(model, train_data, model_name, class_names):
    """Optional: Initialize output biases from training-label prevalence to help stabilize early training."""
    labels = torch.as_tensor(train_data.labels, dtype=torch.float64,
                             device='cpu').detach()
    if labels.ndim == 1:
        labels = labels.unsqueeze(1)
    num_classes = int(len(class_names))
    if (labels.ndim != 2 or labels.shape[0] == 0
            or labels.shape != (len(train_data), num_classes)):
        raise ValueError(
            f"Prior bias requires nonempty [N, {num_classes}] training labels; "
            f"got {tuple(labels.shape)}."
        )
    if (not torch.isfinite(labels).all().item()
            or not ((labels == 0) | (labels == 1)).all().item()):
        raise ValueError("Prior bias requires finite binary training labels.")
    if list(train_data.class_names) != list(class_names):
        raise ValueError("Training label order does not match the model classes.")

    model = model.module if isinstance(model, nn.DataParallel) else model
    # Explicit output-head paths
    head_paths = {
        'ECG_JEPA_multiblock': 'classifier.fc',
        'MELP_tuned': 'classifier',
        'SuPreME_tuned': 'classifier',
        'CLEAR_HUG_tuned': 'clear_hug.mlp_head',
        'LGTemporalNet_tuned': 'model.finalLayer',
        'ECG_Fyler_tuned': 'classifier',
        'ResNet1d_merl_tuned': 'linear',
        'ResNet1d_ribeiro_diagnosis_tuned': 'lin',
        'HuBERT_small_tuned': 'hubert.classifier',
        'HuBERT_base_tuned': 'hubert.classifier',
        'HuBERT_large_tuned': 'hubert.classifier',
        'ECG_FM_tuned': 'lin',
        'ECGFounder': 'ft_12lead_ECGFounder.dense',
        'Heartlang_tuned': 'lin',
        'XResNet1d101_ked': 'linear',
        'ViT1d_ecgflow': 'vit.head',
        'CE_SSL': 'backbone.classifier',
        'DeepECG_SL_tuned': 'backbone.classifier',
        'DeepECG_SSL_tuned': 'wcr.proj',
        'FSL_ECGQA': 'wcr.proj',
        'CSFM': 'encoder.mlp_head',
        'PCLR': 'classifier',
        'ST_mem': 'encoder.head',
        'LFBT': 'fc',
        'xECG_tuned': 'classifier',
        'CPC': 'head',
        'ViT1d_merl_tuned': 'lin',
    }
    # All five scratch architectures expose their final layer via this API.
    get_output_layer = getattr(model, 'get_output_layer', None)
    if callable(get_output_layer):
        head = get_output_layer()
    elif model_name in head_paths:
        head = model.get_submodule(head_paths[model_name])
    else:
        raise ValueError(f"No prior-bias output-head mapping for {model_name}.")

    if isinstance(head, (nn.Sequential, nn.ModuleList)):
        layers = [layer for layer in head.modules() if isinstance(layer, nn.Linear)]
        if not layers:
            raise ValueError(f"No output Linear in {model_name}'s classifier.")
        head = layers[-1]
    if (not isinstance(head, nn.Linear) or head.out_features != num_classes
            or head.bias is None or not head.bias.requires_grad):
        raise ValueError(
            f"{model_name}: expected a trainable biased Linear "
            f"with {num_classes} outputs, got {head}."
        )

    positive_counts = labels.sum(dim=0)
    prevalence = positive_counts / labels.shape[0]
    prior_bias = torch.logit(prevalence.clamp(min=1e-4, max=1 - 1e-4))
    with torch.no_grad():
        head.bias.copy_(prior_bias.to(device=head.bias.device, dtype=head.bias.dtype))
    print(f"[OutputBias] Initialized {num_classes} classifier biases from training labels.")
