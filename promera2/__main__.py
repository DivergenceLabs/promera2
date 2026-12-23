"""python -m promera2 {fold,score,design,refine} key=value ...

Each command runs one task with the settings of its YAML file in promera2/inference/, changed by the key=value
arguments.
"""

import argparse
import os
from pathlib import Path
import sys

INFERENCE = Path(__file__).resolve().parent / "inference"
COMMANDS = {"fold": ("CofoldingTask", "cofolding.yaml"), "score": ("NanobodyScore", "nanobody_score.yaml"),
            "design": ("NanobodyDesign", "nanobody_design.yaml"), "refine": ("NanobodyRefine", "nanobody_refine.yaml")}

parser = argparse.ArgumentParser(prog="python -m promera2", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("command", choices=COMMANDS)
args, overrides = parser.parse_known_args()
task_class, settings = COMMANDS[args.command]

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from promera2 import inference
from promera2.utils.config import merge_overrides
from promera2.data.utils import collate

cfg = OmegaConf.load(INFERENCE / settings)
cfg = merge_overrides(cfg, OmegaConf.from_cli(overrides))
task = getattr(inference, task_class)(cfg)
if not len(task):
    print(f"nothing to do: every item of {cfg.input} is done in {cfg.output}")
    sys.exit()
if not torch.cuda.is_available():
    sys.exit("promera2 needs an NVIDIA GPU: torch finds no CUDA device")
model = task.load_model()
model.inference_task = task
# With srun --ntasks-per-node=<GPUs per node>, the items spread over the allocated nodes and GPUs.
trainer = pl.Trainer(accelerator="gpu", devices=int(os.environ.get("SLURM_NTASKS_PER_NODE", 1)),
                     num_nodes=int(os.environ.get("SLURM_NNODES", 1)), logger=False, enable_checkpointing=False)
trainer.predict(model, DataLoader(task, batch_size=1, collate_fn=collate, num_workers=1))
