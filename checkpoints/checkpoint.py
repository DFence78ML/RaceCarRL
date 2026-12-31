
import torch
import numpy as np
import random
import os


def save_checkpoint(
    path,
    model,
    optimizer,
    update,
    total_episodes,
    completed_episodes,
    best_reward,
    config

):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),

        "update": update,
        "total_episodes": total_episodes,
        "completed_episodes": completed_episodes,

        # Random number generator states
        "cpu_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "best_reward": best_reward,
        "config":config 
        }

    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    # Save atomically to avoid corrupting the previous checkpoint
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    temporary_path = path + ".tmp"
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)

    print(f"Checkpoint saved at update {update}")


def load_checkpoint(path, model, optimizer):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Restore random number generators
    torch.set_rng_state(checkpoint["cpu_rng_state"].cpu())
    np.random.set_state(checkpoint["numpy_rng_state"])
    random.setstate(checkpoint["python_rng_state"])

    if "cuda_rng_state" in checkpoint and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])

    print(f"Resumed from update {checkpoint['update']}")

    return checkpoint
