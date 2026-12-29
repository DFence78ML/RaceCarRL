import gymnasium as gym

class RacingEnv:

    def __init__(self, render_mode = "human"):
        env = gym.make("CarRacing-v3", render_mode=render_mode)
        self.env = env

    def reset(self, seed = 42):
        observation, info = self.env.reset(seed = seed)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        car = self.env.unwrapped.car

        """angular_velocity = car.hull.angularVelocity

        ang_penalty = 0.00 * angular_velocity

        reward -= ang_penalty

        steering = float(action[0])

        steering_penalty = 0.00 * abs(steering)

        reward -= steering_penalty

        offroad = sum(
            len(wheel.tiles) == 0
            for wheel in car.wheels
        )

        on_road = 4 - offroad

        offroad_penalty = 0.95 * offroad

        on_road_reward = 0.00 * on_road

        reward -= offroad_penalty

        reward += on_road_reward

        forward = car.hull.GetWorldVector((0,1))

        velocity = car.hull.linearVelocity

        forward_speed = (
            velocity.x * forward[0] +
            velocity.y * forward[1]
        )

        vel_reward = (
            0.2 * max(forward_speed, 0) * (on_road / 4)
        )

        reward += vel_reward

        info["offroad_wheels"] = offroad
        info["offroad_penalty"] = offroad_penalty
        info["forward_speed"] = forward_speed
        info["on-road"] = on_road
        info["velocity_reward"] = vel_reward
        info["angular_velocity"] = angular_velocity
        info["angular_penalty"] = ang_penalty"""

        return observation, reward, terminated, truncated, info
    def close(self):
        self.env.close()