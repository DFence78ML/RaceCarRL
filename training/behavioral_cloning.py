import torch
from torch.optim import AdamW
import itertools
import pathlib
import numpy as np
import random

class BehavioralCloningTrainer:
    def __init__(self, model, train_loader, val_loader, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.model.to(self.device)
        self.optimizer = AdamW(itertools.chain(self.model.cnn.parameters(), self.model.actor.parameters(), self.model.critic.parameters()), lr=3e-4)
        self.epoch = 0

    def prepare_batch(self, batch):
        obs, actions = batch
        obs = obs.to(self.device, dtype = torch.float32)
        actions = actions.to(self.device).clone()
        obs = obs / 255.0
        actions[:, 0] = (actions[:, 0] + 1) / 2
        actions = torch.clamp(actions, min=10e-6, max=1-10e-6)

        return obs, actions

    def train_step(self, batch):
        self.model.train()
        obs, actions = self.prepare_batch(batch)
        self.optimizer.zero_grad()
        actor, critic = self.model(obs)
        dist = self.model.get_distribution(actor)
        log_prob = dist.log_prob(actions)
        sum_log_prob = torch.sum(log_prob, dim=-1)
        loss = - (torch.mean(sum_log_prob))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(itertools.chain(self.model.actor.parameters(), self.model.cnn.parameters()), max_norm=0.5)
        self.optimizer.step()
        logging_loss = loss.item()
        return logging_loss

    def evaluate(self):
        self.model.eval()
        total_loss = 0.0
        total_batches = 0
        total_samples = 0
        with torch.no_grad():
            for i,batch in enumerate(self.val_loader):
                obs, actions = self.prepare_batch(batch)
                actor, critic = self.model(obs)
                dist = self.model.get_distribution(actor)
                log_prob = dist.log_prob(actions)
                sum_log_prob = torch.sum(log_prob, dim=-1)
                loss = - (torch.mean(sum_log_prob))
                total_loss += loss.item() * len(batch[0])
                total_batches += 1
                total_samples += len(batch[0])
            assert total_samples > 0
            average_loss = total_loss / total_samples
            return average_loss

    def train_epoch(self, total_loss: float = 0.0, total_samples: int = 0 ):
        for i, batch in enumerate(self.train_loader):
            loss = self.train_step(batch)
            total_loss += loss * len(batch[0])
            total_samples += len(batch[0])
            if (i+1) % 10 == 0:
                self.mid_train_checkpoint(total_loss, total_samples, self.train_loader.sampler.state_dict())
        assert total_samples > 0
        average_loss = total_loss / total_samples
        self.epoch += 1
        total_loss = 0.0
        total_samples = 0
        self.mid_train_checkpoint(total_loss, total_samples, self.train_loader.sampler.state_dict())
        val_loss = self.evaluate()
        return average_loss, val_loss


    def mid_train_checkpoint(self, total_loss, total_samples, sampler_state):
            checkpoint = {

                "epoch": self.epoch,

                "model_state_dict":
                    self.model.state_dict(),

                "optimizer_state_dict":
                    self.optimizer.state_dict(),

                "total_loss": 
                total_loss,

                "cpu_rng_state":
                torch.get_rng_state(),

                "total_samples":
                total_samples,

                "sampler_state_dict":
                sampler_state,

                "numpy_rng_state": np.random.get_state(),
                "python_rng_state": random.getstate(),
                "update": 0,
                "total_episodes": 0,
                "completed_episodes": []
            }

            if torch.cuda.is_available():
                checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()

            checkpoint_path = pathlib.Path("checkpoints")

            assert checkpoint_path.exists()
            torch.save(
                checkpoint,
                "checkpoints/latest_car.pt"
            )
    def load_checkpoint(self, path):

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

        assert checkpoint != None

        self.model.load_state_dict(checkpoint["model_state_dict"])

        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        self.epoch = checkpoint.get(
            "epoch", 0 
        )

        self.train_loader.sampler.load_state_dict(checkpoint["sampler_state_dict"])

        torch.set_rng_state(checkpoint["cpu_rng_state"])

        random.setstate(checkpoint["python_rng_state"])

        np.random.set_state(checkpoint["numpy_rng_state"])

        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state",None) != None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])

        total_loss = checkpoint.get(
            "total_loss", 0.0
        )

        total_samples = checkpoint.get(
            "total_samples", 0
        )

        return total_loss, total_samples


        

        