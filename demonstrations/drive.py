
import time

from environment.racing_env import RacingEnv
from demonstrations.recorder import HumanController


def main():
    env = RacingEnv()
    controller = HumanController()

    try:
        observation, info = env.reset()

        previous_time = time.monotonic()

        while controller.running:
            # Calculate actual elapsed time
            current_time = time.monotonic()
            dt = min(current_time - previous_time, 0.1)
            previous_time = current_time

            # Get keyboard action
            action = controller.get_action(dt)

            # Apply action to the environment
            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Start a new episode when the current one ends
            if terminated or truncated:
                observation, info = env.reset()
                controller.reset()

    finally:
        env.close()
        controller.close()


if __name__ == "__main__":
    main()
