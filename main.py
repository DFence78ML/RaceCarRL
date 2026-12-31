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
import random

LR = 1e-5
BUFFER_SIZE = 512
CONT = "BC"
RESUME = True
SAVE_INTERVAL = 10
UPDATES = 1000
EXACT_RESUME = True

seeds = [44,45,46,47,48]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

###TEST###
"""
env = RacingEnv()
model = ActorCritic()

obs, info = env.reset()

x = preprocess_observation(obs)
actions, log_prob, value = model.get_action_and_value(x)

action = actions.squeeze(0).detach().numpy()

obs, reward, terminated, truncated, info = env.step(action)

print("Reward:", reward)
print("Action:", action)

env.close()
"""

###

####Training###

def eval_pol(model, seeds):
    assert seeds != None
    model_mode = model.training
    env = RacingEnv(render_mode=None)
    try:
        model.eval()
        rewards_over_seeds = []
        for seed in seeds:
                episode_reward = 0
                truncated = False
                terminated = False
                obs, info = env.reset(seed=seed)
                while not (truncated or terminated):
                        with torch.inference_mode():
                            obs = preprocess_observation(obs).to(device)
                            action = model.get_deterministic_action(obs)
                            env_action = action.squeeze(0).detach().cpu().numpy()
                            next_obs, reward, terminated, truncated, info = env.step(env_action)
                            episode_reward += reward
                            if terminated or truncated: 
                                break                           
                            else:
                                obs = next_obs
                rewards_over_seeds.append(episode_reward)
    finally:
        model.train(model_mode)
        env.close()
    return statistics.mean(rewards_over_seeds)
env = RacingEnv()
model = ActorCritic().to(device)

optimizer = torch.optim.AdamW(itertools.chain(model.cnn.parameters(),model.actor.parameters(),  model.critic.parameters()), lr = LR)
buffer = RolloutBuffer(BUFFER_SIZE)
collector = RolloutCollector(env, model, buffer, device)
ppo = PPOTrainer(model, optimizer, device)
writer = SummaryWriter("logs/training_logs")

start_update = 0
last_logged_episode = 0
config = {
            # Training
            "lr": LR,
            "buffer_size": BUFFER_SIZE,

            # PPO
            "gamma": ppo.gamma,
            "gae_lambda": ppo.gae_lambda,
            "clip_coef": ppo.clip_coef,
            "entropy_coef": ppo.entropy_coef,
            "value_coef": ppo.value_coef,
            "max_grad_norm": ppo.max_grad_norm,
            "num_epochs": ppo.num_epochs,
            "num_minibatches": ppo.num_minibatches,
            "target_kl": ppo.target_kl,

            # Evaluation
            "eval_seeds": seeds,

            # Experiment
            "environment": "CarRacing-v3",
}

if RESUME:
    if CONT == "BC":
        CHECKPOINT_PATH = "checkpoints/latest_bc.pt"
        assert os.path.exists(CHECKPOINT_PATH)
        checkpoint = torch.load(
                CHECKPOINT_PATH,
                map_location=device,
                weights_only=False
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        start_update = 0
        best_reward = -float("inf")
    elif CONT == "PPO":
        CHECKPOINT_PATH = "checkpoints/latest_ppo.pt"
        checkpoint = load_checkpoint(
            CHECKPOINT_PATH,
            model,
            optimizer
        )
        start_update = checkpoint["update"]
        collector.total_episodes = checkpoint["total_episodes"]
        collector.completed_episodes = checkpoint["completed_episodes"]
        last_logged_episode = len(collector.completed_episodes)
        best_reward = checkpoint.get(
             "best_reward", -float("inf")
        )
        checkpoint_config = checkpoint["config"]                 
        for key in checkpoint_config:
            print(f"{key}: saved={checkpoint_config[key]}, current={config[key]}")
        if EXACT_RESUME:
             assert config == checkpoint_config
else:
    start_update = 0
    best_reward = -float("inf")
print(optimizer.param_groups[0]["lr"])
for update in range(start_update, UPDATES):
    collector.collect()
    advantages, returns = buffer.calculate_gae()
    mean_k1, clip_frac = ppo.update(buffer, advantages, returns)
    print(f"Update: {update+1}/{UPDATES}")
    for keys, values in enumerate(collector.episode_metrics):
        print(f"{values}: {collector.episode_metrics[values]}")
    if len(collector.completed_episodes) > 0:
        most_recent = collector.completed_episodes[-10:]
        rewards = [reward[0] for reward in most_recent]
        length = [length[1] for length in most_recent]
        mean_reward = statistics.mean(rewards)
        mean_length = statistics.mean(length)
        new_episodes = collector.completed_episodes[last_logged_episode:]
        for episode_number, episode in enumerate(new_episodes, start=last_logged_episode + 1):
            writer.add_scalar("charts/individual_episode_reward", episode[0], episode_number)
        last_logged_episode = len(collector.completed_episodes)

    
        writer.add_scalar("charts/mean_episode_reward", mean_reward, update + 1)
        writer.add_scalar("charts/mean_episode_length", mean_length, update + 1)
        

        print(f"Completed episodes: {collector.total_episodes}")
        print(f"Mean reward: {mean_reward}")
        print(f"Mean length: {mean_length}")
        print(f"Approx KL: {mean_k1:.4f}")
        print(f"Clip Frac: {clip_frac:.4f}")
        print(f"Last episodes reward: {rewards[-1]:.4f}")
        print(f"Total reward over 10 episodes: {sum(rewards):.4f}")
        print(f"Episode length: {length[-1]:.4f}")
    else:
        print("No episodes completed")
    writer.add_scalar("charts/total_episodes", collector.total_episodes, update + 1)
    buffer.reset()
    collector.episode_metrics.clear()

    if (update + 1) % SAVE_INTERVAL == 0 or update+1 == UPDATES:
        mean_reward_eval = eval_pol(model, seeds)
        writer.add_scalar("charts/eval_mean_reward", mean_reward_eval, update + 1)
        if mean_reward_eval > best_reward:
                    best_reward = mean_reward_eval
                    save_checkpoint(
                        "checkpoints/best_ppo.pt",
                        model,
                        optimizer,
                        update + 1,
                        collector.total_episodes,
                        collector.completed_episodes,
                        best_reward,
                        config
                    )
        save_checkpoint(
            "checkpoints/latest_ppo.pt",
            model,
            optimizer,
            update + 1,
            collector.total_episodes,
            collector.completed_episodes,
            best_reward,
            config
        )

writer.close()
env.close()