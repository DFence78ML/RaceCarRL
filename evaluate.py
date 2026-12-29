import torch
from environment.racing_env import RacingEnv
from models.actor_critic import ActorCritic, preprocess_observation
from training.rollout_buffer import RolloutBuffer
from training.collector import RolloutCollector
from training.ppo import PPOTrainer
import statistics
from torch.utils.tensorboard import SummaryWriter
from checkpoints.checkpoint import save_checkpoint, load_checkpoint
import os
import itertools


device = "cuda" if torch.cuda.is_available() else "cpu"
env = RacingEnv()
model = ActorCritic().to(device)

checkpoint_path = "checkpoints/best_ppo.pt"
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device=device)
model.eval()
num_episodes = 1
episode_reward = 0
episode_length = 0
total_episodes = 0
completed_episodes = []
truncated = False
terminated = False
for i in range(num_episodes):
    obs, info = env.reset()
    while not (truncated or terminated):
            with torch.inference_mode():
                obs = preprocess_observation(obs).to(device)
                action = model.get_deterministic_action(obs)
                env_action = action.squeeze(0).detach().cpu().numpy()
                next_obs, reward, terminated, truncated, info = env.step(env_action)
                episode_reward += reward
                episode_length += 1
                next_obs_tensor = preprocess_observation(next_obs).to(device)
                if terminated or truncated:
                    completed_episodes.append([episode_reward, episode_length])
                    
                    total_episodes += 1
                    episode_reward = 0
                    episode_length = 0

                    obs, info = env.reset()
                else:
                    obs = next_obs
    print(f"Reward: {completed_episodes[-1][0]}")

env.close()