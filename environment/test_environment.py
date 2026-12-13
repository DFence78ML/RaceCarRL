import racing_env as race_env
import numpy as np
import random

env = race_env.RacingEnv()

env.reset()

total_reward = 0
episode_length = 0

while True:
    steering = random.randint(-10,10) / 10
    gas = random.randint(0,10) / 10
    brake = random.randint(0,10) / 10

    observation, reward, terminated, truncated, info = env.step(np.array([steering, gas, brake]))
    episode_length += 1
    total_reward += reward

    if terminated or truncated:
        break
print(total_reward)
print(episode_length)

env.close()
