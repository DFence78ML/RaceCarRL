from pathlib import Path

import torch
from torch.utils.data import random_split
from torch.utils.data import DataLoader

from demonstrations.dataset import DemonstrationDataset
from demonstrations.resumable_sampler import ResumableSampler

from models.actor_critic import ActorCritic
from training.behavioral_cloning import BehavioralCloningTrainer

device = "cuda" if torch.cuda.is_available() else "cpu"
data = Path(
    "demonstrations/data"
)
BATCH_SIZE = 64
val_frac = 0.2
EPOCHS = 50
RESUME_BOOL = False

checkpoint = Path(
    "checkpoints/latest_race.pt"
)

dataset = DemonstrationDataset(data)
SEED = 42

generator = torch.Generator().manual_seed(SEED)

train_size = int((1 - val_frac) * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=generator
)

sampler_generator = torch.Generator().manual_seed(SEED)

train_sampler = ResumableSampler(
    train_dataset,
    generator=sampler_generator,
    shuffle=True
)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=BATCH_SIZE,
    sampler = train_sampler,
    num_workers=0,
    drop_last=False
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=BATCH_SIZE,
    num_workers=0,
    drop_last=False
)

model = ActorCritic().to(device=device)

trainer = BehavioralCloningTrainer(model=model, train_loader=train_loader, val_loader=val_loader, device=device)

if not RESUME_BOOL:
    print("Not resuming")
    total_loss = 0.0
    total_samples = 0
else:
    assert checkpoint.exists()
    print("Resuming!")
    total_loss, total_samples = trainer.load_checkpoint(checkpoint)


for epoch in range(EPOCHS):
    if RESUME_BOOL:
        RESUME_BOOL = False
        train_loss, val_loss = trainer.train_epoch(total_loss=total_loss, total_samples = total_samples)
    else:
        train_loss, val_loss = trainer.train_epoch()
    print(f"Epoch: {trainer.epoch}")
    print(f"Train loss: {train_loss}")
    print(f"Val Loss: {val_loss}")


