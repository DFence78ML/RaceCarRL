import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3,32,8,4),
            nn.ReLU(),
            nn.Conv2d(32,64,4,2),
            nn.ReLU(),
            nn.Conv2d(64,64,3,1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(4096,512),
            nn.ReLU()
        )
    def forward(self,x):
        x = self.network(x)
        return x

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = CNN()
        self.actor = nn.Sequential(
            nn.Linear(512,256),
            nn.ReLU(),
            nn.Linear(256,6)
        )
        self.critic = nn.Sequential(
            nn.Linear(512,256),
            nn.ReLU(),
            nn.Linear(256,1)
        )

    def forward(self,x):
        features = self.cnn(x)
        actor = self.actor(features)
        critic = self.critic(features)
        return actor, critic

    def get_distribution(self, actor):
        alpha, beta = torch.chunk(actor, 2, dim=-1)
        alpha = F.softplus(alpha) + 1
        beta = F.softplus(beta) + 1

        return torch.distributions.Beta(alpha, beta)

    def get_action_and_value(self, obs, action=None):
        actor, critic = self.forward(obs)
        distribution = self.get_distribution(actor)

        if action is None:
            raw_actions = distribution.sample()
            actions = raw_actions.clone()
            actions[..., 0] = 2 * raw_actions[..., 0] - 1
        else:
            actions = action
            raw_actions = action.clone()
            raw_actions[..., 0] = (action[..., 0] + 1) / 2

        log_prob = distribution.log_prob(raw_actions)

        correction = torch.tensor(
            [-0.69314718056, 0.0, 0.0],
            device=raw_actions.device
        )

        log_prob = (log_prob + correction).sum(dim=-1)

        return actions, log_prob, critic

    def get_deterministic_action(self, obs):
        actor, critic = self.forward(obs)
        dist = self.get_distribution(actor)
        means = dist.mean
        actions = means.clone()
        actions[:, 0] = 2 * means[:, 0] - 1
        return actions



def preprocess_observation(obs):
     obs = torch.tensor(obs, dtype=torch.uint8)
     obs = obs.permute(2,0,1).contiguous()
     obs = obs / 255.0
     obs = obs.unsqueeze(0)
     return obs


if __name__ == "__main__":
    
    cnn = CNN()
    x = torch.randn(1,3,96,96)
    y = cnn(x)
    print(y.shape)
    AcCrit = ActorCritic()
    actor, critic = AcCrit(x)
    print(actor.shape)
    print(critic.shape)
    dists = AcCrit.get_distribution(actor)
    print(dists.sample())
    actions, log_prob, value = AcCrit.get_action_and_value(x)
    print(actions)
    print(log_prob.shape)
    print(value.shape)
    