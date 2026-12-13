import torch

class ResumableSampler:
    def __init__(self, data_source, generator, shuffle):
        self.data_source = data_source
        self.generator = generator
        self.shuffle = shuffle
        self.permutation = torch.arange(len(self.data_source))
        self.position = 0
        self.needs_new_permutation = True

    def __iter__(self):
        if self.position == len(self.data_source):
            self.needs_new_permutation = True
        if self.needs_new_permutation and self.shuffle:
            self.permutation = torch.randperm(len(self.data_source), generator=self.generator)
            self.needs_new_permutation = False
            self.position = 0
        if self.needs_new_permutation and not self.shuffle:
            self.permutation = torch.arange(len(self.data_source))
            self.needs_new_permutation = False
            self.position = 0
        while self.position < len(self.permutation):
            index = self.permutation[self.position]

            self.position += 1
            yield index

    def state_dict(self):
        return {
            "permutation": self.permutation.clone(),
            "position": self.position,
            "generator": self.generator.get_state(),
            "needs_new_permutation": self.needs_new_permutation
        }

    def __len__(self):
        return len(self.data_source)

    def load_state_dict(self, state):
        self.permutation = state["permutation"].clone()
        self.position = state["position"]
        assert self.position >= 0
        assert self.position <= len(self.data_source)
        self.generator.set_state(state["generator"])
        self.needs_new_permutation = state["needs_new_permutation"]