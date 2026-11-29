"""
DeepECG-SSL  (self-supervised foundation model from HeartWise-AI / Montreal Heart Institute)

Reference
- Paper : Nolin-Lapalme, Sowa et al. "Foundation models for electrocardiogram
          interpretation: clinical implications." European Heart Journal (2026)
          47:2174-2186. https://doi.org/10.1093/eurheartj/ehaf1119
- Code  : https://github.com/HeartWise-AI/DeepECG_Docker
          (models/wcr_ecg_transformer.py ; fine-tuning notebook: notebooks/ssl_fine_tuning.ipynb)
- Backbone: "WCR" = Wav2Vec2 + Contrastive Multi-segment Coding (CMSC) + Random Lead Masking,
            from Oh et al. 2022 (arXiv:2203.06889), implemented in the fairseq-signals
            library (https://github.com/Jwoo5/fairseq-signals). ~90.37 M parameters.

The fine-tuning architecture is fairseq-signals' ``ecg_transformer_classifier``:
a wav2vec2/CMSC transformer encoder (encoder_embed_dim = 768) followed by a masked
mean-pool over time and a single linear projection to ``num_labels``. We rebuild that
exact model here and initialise the encoder from the released SSL pre-trained weights.

External dependency
-------------------
This model needs the ``fairseq_signals`` package on the path (mirroring how HuBERT_tuned
depends on its vendored module). Install / clone it once:

    git clone https://github.com/Jwoo5/fairseq-signals
    cd fairseq-signals && pip install --editable ./
"""
import os
import torch
import torch.nn as nn

from layers.Pretrained_Alignment import resampling

try:
    from fairseq_signals.models.classification.ecg_transformer_classifier import (
        ECGTransformerClassificationModel,
        ECGTransformerClassificationConfig,
    )
    from fairseq_signals.utils import checkpoint_utils
    _FAIRSEQ_SIGNALS_AVAILABLE = True
except Exception as _e:  # pragma: no cover
    _FAIRSEQ_SIGNALS_AVAILABLE = False
    _IMPORT_ERROR = _e


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        if not _FAIRSEQ_SIGNALS_AVAILABLE:
            raise ImportError(
                "DeepECG-SSL requires the 'fairseq_signals' package "
                "(https://github.com/Jwoo5/fairseq-signals). "
                "Clone it and run `pip install --editable ./`. "
                f"Original import error: {_IMPORT_ERROR}"
            )

        self.configs = configs
        self.num_labels = configs.num_class
        self.ecg_sample_rate = configs.ecg_sample_rate
        # DeepECG operates natively at 250 Hz (Supp. S2 preprocessing, fs=250; 10 s =>
        # 2500 samples). The 500 Hz upsampling in the main text applies only to the
        # ECGFounder / ECG-FM baselines, not to DeepECG-SSL.
        self.target_sample_rate = 500

        if configs.random_initialization:
            self.random_initialization()
        else:
            self.pretrained_initialization(configs.pretrained_model_path)

    # ----------------------------------------------------------------- build #
    def _build_cfg(self, model_path):
        """Replicate examples/w2v_cmsc/config/finetuning/ecg_transformer/diagnosis.yaml."""
        cfg = ECGTransformerClassificationConfig()
        cfg.num_labels = self.num_labels
        cfg.in_d = 12                       # 12-lead input
        cfg.no_pretrained_weights = (model_path is None)
        cfg.model_path = model_path

        if model_path:
            cfg.data = os.path.dirname(os.path.abspath(model_path))
        else:
            cfg.data = "."
        # regularisation as in the released finetuning config
        cfg.dropout = 0.0
        cfg.attention_dropout = 0.0
        cfg.activation_dropout = 0.1
        cfg.feature_grad_mult = 0.0         # CNN feature extractor frozen (paper config)
        cfg.freeze_finetune_updates = 0
        cfg.apply_mask = False
        return cfg

    def pretrained_initialization(self, pretrained_weight_path):
        # `from_pretrained` (inside build_model) reads the encoder hyper-parameters
        # (incl. encoder_embed_dim) from the checkpoint's stored args and loads the
        # SSL backbone weights; the linear head is initialised fresh.
        cfg = self._build_cfg(pretrained_weight_path)

        # fairseq-signals asserts cfg.normalize == ckpt.task.normalize and
        # cfg.filter == ckpt.task.filter. These model-cfg fields are II("task.*")
        # interpolations that don't resolve when we build the config standalone, so we
        # peek at the checkpoint's stored task config and align them explicitly.
        try:
            state = checkpoint_utils.load_checkpoint_to_cpu(pretrained_weight_path)
            ckpt_cfg = state.get("cfg", None)
            if ckpt_cfg is None and "args" in state:
                from fairseq_signals.dataclass.utils import convert_namespace_to_omegaconf
                ckpt_cfg = convert_namespace_to_omegaconf(state["args"])
            if ckpt_cfg is not None:
                cfg.normalize = bool(ckpt_cfg.task.normalize)
                cfg.filter = bool(ckpt_cfg.task.filter)
                print(f"[INFO] Aligned to checkpoint preprocessing: "
                      f"normalize={cfg.normalize}, filter={cfg.filter}")
        except Exception as e:
            print(f"[WARN] Could not auto-read normalize/filter from checkpoint "
                  f"({e}); falling back to config defaults.")

        self.wcr = ECGTransformerClassificationModel.build_model(cfg, task=None)

        total = sum(p.numel() for p in self.wcr.parameters())
        loaded = sum(p.numel() for n, p in self.wcr.named_parameters()
                     if n.startswith("encoder."))
        print(f"Loaded {loaded} of {total} parameters from checkpoint "
              f"(encoder); {total - loaded} freshly initialised (classification head).")
        print(f"Load ratio: {loaded / total:.2%} ({loaded}/{total} parameters)")

        print(f"Loaded DeepECG-SSL (WCR) encoder from {pretrained_weight_path}; "
              f"fresh classification head with {self.num_labels} outputs.")

    def random_initialization(self):
        cfg = self._build_cfg(model_path=None)
        self.wcr = ECGTransformerClassificationModel.build_model(cfg, task=None)
        print(f"Initialised DeepECG-SSL (WCR) from scratch (e2e) with "
              f"{self.num_labels} outputs.")

    # --------------------------------------------------------------- forward #
    def forward(self, x):
        # x: (B, seq_len, 12) -> (B, 12, seq_len)
        x = x.transpose(1, 2)
        if self.ecg_sample_rate != self.target_sample_rate:
            x = resampling(x, sample_rate=self.ecg_sample_rate,
                           target_sample_rate=self.target_sample_rate)
        x = x.float()

        net_output = self.wcr(source=x, padding_mask=None)
        # ecg_transformer_classifier returns logits under "out" (masked mean-pooled + proj).
        logits = net_output["out"]
        return logits