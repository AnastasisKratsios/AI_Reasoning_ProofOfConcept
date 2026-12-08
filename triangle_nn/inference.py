"""Load the saved model together with its explicit architecture metadata."""
from pathlib import Path
import torch
from .models import ExactTriangleMLP, BudgetMatchedMLP


def load_trained(path: str | Path, device="cpu"):
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    info=checkpoint["metadata"]
    exact=ExactTriangleMLP(info["k"],info["q"],info["task"])
    model=BudgetMatchedMLP(exact,info["multiplier"],info["initialization_seed"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model,info
