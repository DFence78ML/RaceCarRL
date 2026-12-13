
import pygame
import numpy as np


class HumanController:
    def __init__(self):
        pygame.init()

        self.screen = pygame.display.set_mode((360, 120))
        pygame.display.set_caption("CarRacing Keyboard Controller")

        self.running = True

        # Current control values
        self.steering = 0.0
        self.gas = 0.0
        self.brake = 0.0

        # Control settings
        self.max_steering = 0.45
        self.steering_rate = 1.8

        self.max_gas = 0.5

        self.max_brake = 0.10
        self.brake_rate = 0.25

    def get_action(self, dt):
        # Handle window events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

        keys = pygame.key.get_pressed()

        # Steering target
        left = keys[pygame.K_a] or keys[pygame.K_LEFT]
        right = keys[pygame.K_d] or keys[pygame.K_LEFT]

        if left and not right:
            steering_target = -self.max_steering
        elif right and not left:
            steering_target = self.max_steering
        else:
            steering_target = 0.0

        # Smoothly approach the steering target
        steering_change = self.steering_rate * dt
        difference = steering_target - self.steering

        self.steering += np.clip(
            difference,
            -steering_change,
            steering_change
        )

        # Acceleration
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            self.gas = self.max_gas
        else:
            self.gas = 0.0

        # Smooth braking
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            brake_target = self.max_brake
        else:
            brake_target = 0.0

        brake_change = self.brake_rate * dt
        brake_difference = brake_target - self.brake

        self.brake += np.clip(
            brake_difference,
            -brake_change,
            brake_change
        )

        # Display controls
        pygame.display.set_caption(
            f"Steering: {self.steering:.2f} | "
            f"Gas: {self.gas:.2f} | "
            f"Brake: {self.brake:.2f}"
        )

        return np.array(
            [self.steering, self.gas, self.brake],
            dtype=np.float32
        )

    def reset(self):
        self.steering = 0.0
        self.gas = 0.0
        self.brake = 0.0

    def close(self):
        pygame.quit()
