from environment.racing_env import RacingEnv
from models.actor_critic import ActorCritic, preprocess_observation
from training.rollout_buffer import RolloutBuffer
import torch
import numpy as np

class RolloutCollector:
    def __init__(self,env, model, buffer, device):
        self.env = env
        self.model = model
        self.buffer = buffer
        self.device = device
        observation, info = self.env.reset()
        self.observation = observation
        self.episode_length = 0
        self.episode_reward = 0
        self.completed_episodes = []
        self.total_episodes = 0
        self.episode_metrics = info

    def collect(self):
        with torch.no_grad():
            for i in range(self.buffer.buffer_size):
                obs = preprocess_observation(self.observation).to(self.device)
                action, log_prob, value = self.model.get_action_and_value(obs)
                env_action = action.squeeze(0).detach().cpu().numpy()
                buffer_action = action.squeeze(0).detach().cpu()
                next_obs, reward, terminated, truncated, info = self.env.step(env_action)
                self.episode_reward += reward
                self.episode_length += 1
                for i, keys in enumerate(info):
                    self.episode_metrics[keys] = info.get(
                        keys, 0.0
                    )
                next_obs_tensor = preprocess_observation(next_obs).to(self.device)
                _, next_value = self.model(next_obs_tensor)
                if terminated:
                    next_value = torch.zeros_like(next_value)
                obs_add = torch.tensor(self.observation, dtype=torch.uint8).permute(2,0,1)
                self.buffer.add(obs_add, buffer_action, log_prob, reward, value, terminated, truncated, next_value.item())
                if terminated or truncated:
                    self.completed_episodes.append([self.episode_reward, self.episode_length])
                    
                    self.total_episodes += 1
                    self.episode_reward = 0
                    self.episode_length = 0

                    self.observation, info = self.env.reset()
                else:
                    self.observation = next_obs

