import torch

class PPOTrainer:
    def __init__(self, model, optimizer, device, clip_coef = 0.2, value_coef = 0.5, entropy_coef = 0.01):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.clip_coef = clip_coef
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.target_KL = 0.02 

    def update(self, buffer, advantages, returns, num_epochs=4, num_minibatches = 4,):
        num_transitions = buffer.position
        obs = buffer.obs[:num_transitions].to(self.device, dtype=torch.float32) / 255.0
        actions = buffer.actions[:num_transitions].to(self.device)
        log_probs = buffer.log_probs[:num_transitions].to(self.device)
        advantages = advantages[:num_transitions].to(self.device)
        returns = returns[:num_transitions].to(self.device)
        norm_adv = (advantages - torch.mean(advantages)) / (torch.std(advantages, unbiased=False) + 10**-8)

        acc_kl = []
        clip_frac = 0 
        mini_processed = 0
        high_kl = False

        assert num_transitions > 0
        assert num_minibatches > 0
        assert num_epochs > 0
        assert num_minibatches <= num_transitions and num_minibatches > 0

        for epoch in range(num_epochs):


            indices = torch.randperm(num_transitions, device=self.device)
            minibatches = torch.tensor_split(indices, num_minibatches)


            for minibatch_indices in minibatches:
                obs_batch = obs[minibatch_indices]
                actions_batch = actions[minibatch_indices]
                old_log_probs_batch = log_probs[minibatch_indices]
                advantages_batch = norm_adv[minibatch_indices]
                returns_batch = returns[minibatch_indices]

                _, new_log_probs, new_values = self.model.get_action_and_value(obs_batch, actions_batch)
                new_values = new_values.squeeze(-1)

                ratio = torch.exp(new_log_probs - old_log_probs_batch)

                kl = torch.mean((ratio-1)-torch.log(ratio.clamp(min=1e-8)))

                acc_kl.append(kl.item())

                if kl >= 1.5 * self.target_KL:
                    print("High KL (early stopping this rollout update)")
                    high_kl = True
                    break

                clip_fraction = torch.mean(
                    ((ratio < 1 - self.clip_coef) |
                    (ratio > 1 + self.clip_coef)).float()
                )

                clip_frac += clip_fraction.item()

                policy_loss_1 = ratio * advantages_batch

                policy_loss_2 = torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef) * advantages_batch
                
                policy_clip = torch.min(policy_loss_1,policy_loss_2)

                policy_loss = -torch.mean(policy_clip)

                loss_values = 0.5 * torch.nn.functional.mse_loss(new_values, returns_batch) 

                actor, critic = self.model(obs_batch)
                distribution = self.model.get_distribution(actor)
                entropy = distribution.entropy().sum(dim=-1).mean()

                loss = policy_loss + self.value_coef*loss_values - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                self.optimizer.step()
                mini_processed += 1
            if high_kl:
                break
        mean_kl = sum(acc_kl) / len(acc_kl)
        print(f"Max KL: {max(acc_kl):.4f}")
        if mini_processed > 0:
            mean_clip_fraction = clip_frac / (mini_processed)
        else:
            mean_clip_fraction = float("nan")
        return mean_kl, mean_clip_fraction


    
