"""What Lightning prints during a training: its warnings, not its notices.

Importing this module sets it. The processes of a training on several GPUs
import it too, when they receive the callbacks.
"""

import logging
import warnings

import lightning.pytorch  # noqa: F401  (sets its own log level when imported)

# Notices such as which precision is used, and an advertisement.
for name in ("lightning.pytorch", "lightning.fabric"):
    logging.getLogger(name).setLevel(logging.WARNING)

# MLflow's logger says so when it makes the experiment of a new name.
logging.getLogger("lightning.pytorch.loggers.mlflow").setLevel(logging.ERROR)

# Warnings about what is meant to be so here.
for message in (
    # `train/<stage>` holds the record and the previews next to the checkpoints.
    r"Checkpoint directory .* exists and is not empty",
    # The VQ-VAE of stage 2 and the LPIPS network are frozen.
    r"Found \d+ module\(s\) in eval mode",
    # From inside Lightning: Lightning-AI/pytorch-lightning#21326.
    r"`isinstance\(treespec, LeafSpec\)` is deprecated",
):
    warnings.filterwarnings("ignore", message=message)
