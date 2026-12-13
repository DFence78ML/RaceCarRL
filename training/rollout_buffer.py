import torch

class RolloutBuffer:
    def __init__(self, buffer_size):
        self.buffer_size = buffer_size
        self.position = 0
        self.obs = torch.zeros((buffer_size,3,96,96),dtype=torch.uint8)
        self.actions = torch.zeros((buffer_size,3),dtype=torch.float32)
        self.log_probs = torch.zeros((buffer_size,),dtype=torch.float32)
        self.rewards = torch.zeros((buffer_size,),dtype=torch.float32)
        self.values = torch.zeros((buffer_size,),dtype=torch.float32)
        self.terminated = torch.zeros((buffer_size),dtype=torch.bool)
        self.truncated = torch.zeros((buffer_size),dtype=torch.bool)   
        self.next_value = torch.zeros((buffer_size,), dtype=torch.float32)

    def add(self, obs, action, log_probs, rewards, values, terminated, truncated, next_value):  
        if self.position >= self.buffer_size:
            raise ValueError("Buffer is full")  
        self.next_value[self.position] = next_value
        self.obs[self.position] = obs
        self.actions[self.position] = action
        self.log_probs[self.position] = log_probs.item()
        self.rewards[self.position] = rewards
        self.values[self.position] = values.item()
        self.terminated[self.position] = terminated
        self.truncated[self.position] = truncated
        self.position += 1

    def reset(self):
        self.position = 0

    def calculate_gae(self, gamma = 0.99, gae_lambda = 0.95):
        advantages = torch.zeros_like(self.values[:self.position])
        last_advantage = 0
        for t in reversed(range(self.position)):
            td = self.rewards[t] + (gamma*(1-self.terminated[t].float())*self.next_value[t]) - self.values[t]
            advantages[t] = td + (gamma * gae_lambda * (1-self.terminated[t].float()) * (1 - self.truncated[t].float()) * last_advantage)
            last_advantage = advantages[t]
        returns = advantages + self.values[:self.position]
        return advantages, returns
