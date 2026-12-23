from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

MODEL_CONFIG = Path(__file__).resolve().parent.parent / "model" / "config.yaml"
# Per set of model weights: its file in the weights folder, and whether its PAE heads use the fused kernels
# (fused_residual and fused_triangle_epilogue), as in the configuration that its training run stored with it; the
# two settings differ in rounding only. Otherwise the released models share one architecture.
CHECKPOINTS = {
    "promera2_design_50k": ("generation/22frwugt-50000.safetensors", True),
    "promera2_design_54k": ("generation/22frwugt-54000.safetensors", True),
    "promera2_score_a40k": ("heroes/22frwugt-40000.safetensors", True),
    "promera2_score_b40k": ("heroes/0wtpbort-40000.safetensors", False),
    "promera2_score_a52k": ("heroes/22frwugt-52000.safetensors", True),
    "promera2_score_c40k": ("heroes/7qmu4gfj-40000.safetensors", False),
}


def checkpoint_path(weights_dir, name):
    if name not in CHECKPOINTS:
        raise ValueError(f"{name} is not the name of released model weights: {', '.join(CHECKPOINTS)}")
    path = Path(str(weights_dir)).expanduser() / CHECKPOINTS[name][0]
    if not path.is_file():
        raise FileNotFoundError(f"{path}: download the promera2 weights and point PROMERA2_WEIGHTS at their folder")
    return path


def load_model(weights_dir, name, device):
    """Build promera2 and load one set of released model weights, frozen and in eval mode."""
    from ..model.model import Promera2

    path = checkpoint_path(weights_dir, name)
    cfg = OmegaConf.load(MODEL_CONFIG)
    head = cfg.model.confidence_module_args.pairformer
    head.fused_residual = head.fused_triangle_epilogue = CHECKPOINTS[name][1]
    from .esmc_weights import local_weights
    cfg.model.esmc_args.model_name = str(local_weights(cfg.model.esmc_args.model_name))
    with torch.device("meta"):
        model = Promera2(cfg)
    model.load_state_dict(load_file(str(path)), strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device)
