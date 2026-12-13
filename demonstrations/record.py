
import time
from pathlib import Path
from datetime import datetime

import numpy as np

from environment.racing_env import RacingEnv
from demonstrations.recorder import HumanController


DATA_DIR = Path("demonstrations/data")


def save_episode(observations, actions, rewards, episode_number):
    if len(observations) == 0:
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = (
        f"episode_{episode_number}_{timestamp}.npz"
    )

    path = DATA_DIR / filename

    np.savez_compressed(
        path,
        observations=np.asarray(observations, dtype=np.uint8),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32)
    )

    print(f"\nSaved: {path}")
    print(f"Transitions: {len(observations)}")


def main():
    env = RacingEnv()
    controller = HumanController()

    observations = []
    actions = []
    rewards = []

    episode_number = 1

    try:
        observation, info = env.reset()

        previous_time = time.monotonic()

        print("Recording started!")
        print("W = accelerate | A/D = steer | S = brake")
        print("Close the controller window to finish.")

        while controller.running:

            # Calculate elapsed time
            current_time = time.monotonic()

            dt = min(
                current_time - previous_time,
                0.1
            )

            previous_time = current_time

            # Get human action
            action = controller.get_action(dt)

            # Store the observation BEFORE applying the action
            observations.append(observation.copy())
            actions.append(action.copy())

            # Apply action
            next_observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            rewards.append(reward)

            observation = next_observation

            # Save when an episode finishes
            if terminated or truncated:

                save_episode(
                    observations,
                    actions,
                    rewards,
                    episode_number
                )

                observations.clear()
                actions.clear()
                rewards.clear()

                episode_number += 1

                observation, info = env.reset()
                controller.reset()

                previous_time = time.monotonic()

    finally:
        # Save any unfinished episode
        save_episode(
            observations,
            actions,
            rewards,
            episode_number
        )

        env.close()
        controller.close()

        print("\nRecording finished.")


if __name__ == "__main__":
    main()
