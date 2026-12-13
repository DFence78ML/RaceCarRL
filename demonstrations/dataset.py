
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class DemonstrationDataset(Dataset):

    def __init__(self, data_dir):

        self.data_dir = Path(data_dir)

        files = sorted(self.data_dir.glob("episode_*.npz"))

        if not files:
            raise FileNotFoundError(
                f"No demonstration files found in {self.data_dir}"
            )

        all_observations = []
        all_actions = []

        for file in files:

            with np.load(file) as data:

                observations = data["observations"]
                actions = data["actions"]

                if len(observations) != len(actions):
                    raise ValueError(
                        f"Observation/action mismatch in {file}"
                    )

                if observations.ndim != 4 or observations.shape[1:] != (96, 96, 3):
                    raise ValueError(
                        f"Unexpected observation shape in {file}: "
                        f"{observations.shape}"
                    )

                if actions.ndim != 2 or actions.shape[1] != 3:
                    raise ValueError(
                        f"Unexpected action shape in {file}: "
                        f"{actions.shape}"
                    )

                all_observations.append(observations)
                all_actions.append(actions)

        # Combine all episodes
        observations = np.concatenate(all_observations, axis=0)
        actions = np.concatenate(all_actions, axis=0)

        # Convert observations from NHWC to NCHW
        observations = observations.transpose(0, 3, 1, 2)

        self.observations = torch.from_numpy(
            np.ascontiguousarray(observations)
        )

        self.actions = torch.from_numpy(
            np.ascontiguousarray(actions, dtype=np.float32)
        )

        print(f"Loaded {len(files)} demonstration files")
        print(f"Total samples: {len(self.observations)}")

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, index):

        observation = self.observations[index]
        action = self.actions[index]

        return observation, action
