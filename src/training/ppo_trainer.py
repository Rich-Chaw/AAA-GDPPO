"""
PPO Training Engine for Network Dismantling.

This module implements the core PPO training algorithm including:
- Experience collection from parallel environments
- Generalized Advantage Estimation (GAE)
- Policy and value network updates with clipping
- Entropy regularization for exploration
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Dict, Tuple, Optional, Any, Union
import numpy as np
from collections import defaultdict
import logging
from dataclasses import dataclass
import time

try:
    from ..models.actor_critic import ActorCritic
    from ..utils.config_manager import ConfigManager
except ImportError:
    # Fallback for direct execution
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from models.actor_critic import ActorCritic
    try:
        from utils.config_manager import ConfigManager
    except ImportError:
        # ConfigManager not implemented yet, create a placeholder
        ConfigManager = None


@dataclass
class PPOConfig:
    """Configuration for PPO training."""
    
    # Learning rates
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    
    # PPO hyperparameters
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    
    # Training parameters
    num_epochs: int = 4
    batch_size: int = 64
    max_grad_norm: float = 0.5
    
    # Experience collection
    rollout_steps: int = 2048
    num_envs: int = 8
    
    # Optimization
    optimizer_type: str = 'adam'
    eps: float = 1e-5
    weight_decay: float = 0.0
    
    # Learning rate scheduling
    use_lr_scheduler: bool = True
    lr_scheduler_type: str = 'linear'
    lr_decay_steps: int = 1000000
    
    # Early stopping
    target_kl: float = 0.01
    
    # Logging
    log_interval: int = 10
    save_interval: int = 100


class ExperienceBuffer:
    """
    Buffer for storing and managing PPO experience data.
    
    Stores trajectories from multiple parallel environments and provides
    methods for sampling batches during policy updates.
    """
    
    def __init__(self, 
                 buffer_size: int,
                 num_envs: int,
                 state_dim: int,
                 max_nodes: int,
                 device: torch.device = torch.device('cpu')):
        """
        Initialize experience buffer.
        
        Args:
            buffer_size: Maximum number of steps to store per environment
            num_envs: Number of parallel environments
            state_dim: Dimension of state representations
            max_nodes: Maximum number of nodes (action space size)
            device: Device to store tensors on
        """
        self.buffer_size = buffer_size
        self.num_envs = num_envs
        self.state_dim = state_dim
        self.max_nodes = max_nodes
        self.device = device
        
        # Initialize storage tensors
        self.reset()
    
    def reset(self):
        """Reset the buffer."""
        self.ptr = 0
        self.size = 0
        
        # Storage tensors [buffer_size, num_envs, ...]
        self.states = torch.zeros(
            (self.buffer_size, self.num_envs, self.state_dim), 
            dtype=torch.float32, device=self.device
        )
        self.actions = torch.zeros(
            (self.buffer_size, self.num_envs), 
            dtype=torch.long, device=self.device
        )
        self.rewards = torch.zeros(
            (self.buffer_size, self.num_envs), 
            dtype=torch.float32, device=self.device
        )
        self.values = torch.zeros(
            (self.buffer_size, self.num_envs), 
            dtype=torch.float32, device=self.device
        )
        self.log_probs = torch.zeros(
            (self.buffer_size, self.num_envs), 
            dtype=torch.float32, device=self.device
        )
        self.dones = torch.zeros(
            (self.buffer_size, self.num_envs), 
            dtype=torch.bool, device=self.device
        )
        self.available_actions = torch.zeros(
            (self.buffer_size, self.num_envs, self.max_nodes), 
            dtype=torch.bool, device=self.device
        )
        
        # Computed during GAE
        self.advantages = torch.zeros(
            (self.buffer_size, self.num_envs), 
            dtype=torch.float32, device=self.device
        )
        self.returns = torch.zeros(
            (self.buffer_size, self.num_envs), 
            dtype=torch.float32, device=self.device
        )
    
    def store(self, 
              states: torch.Tensor,
              actions: torch.Tensor,
              rewards: torch.Tensor,
              values: torch.Tensor,
              log_probs: torch.Tensor,
              dones: torch.Tensor,
              available_actions: torch.Tensor):
        """
        Store experience step.
        
        Args:
            states: State representations [num_envs, state_dim]
            actions: Actions taken [num_envs]
            rewards: Rewards received [num_envs]
            values: State values [num_envs]
            log_probs: Log probabilities of actions [num_envs]
            dones: Episode termination flags [num_envs]
            available_actions: Available action masks [num_envs, max_nodes]
        """
        assert self.ptr < self.buffer_size, "Buffer overflow"
        
        self.states[self.ptr] = states.to(self.device)
        self.actions[self.ptr] = actions.to(self.device)
        self.rewards[self.ptr] = rewards.to(self.device)
        self.values[self.ptr] = values.squeeze(-1).to(self.device)  # Remove last dim
        self.log_probs[self.ptr] = log_probs.to(self.device)
        self.dones[self.ptr] = dones.to(self.device)
        self.available_actions[self.ptr] = available_actions.to(self.device)
        
        self.ptr += 1
        self.size = min(self.size + 1, self.buffer_size)
    
    def compute_gae(self, 
                   next_values: torch.Tensor,
                   gamma: float = 0.99,
                   gae_lambda: float = 0.95):
        """
        Compute Generalized Advantage Estimation.
        
        Args:
            next_values: Values of next states [num_envs]
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
        """
        # Append next values for bootstrap
        values_with_next = torch.cat([
            self.values[:self.size], 
            next_values.unsqueeze(0).to(self.device)
        ], dim=0)
        
        # Compute GAE
        gae = 0
        for t in reversed(range(self.size)):
            if t == self.size - 1:
                next_non_terminal = 1.0 - self.dones[t].float()
                next_value = next_values.to(self.device)
            else:
                next_non_terminal = 1.0 - self.dones[t].float()
                next_value = self.values[t + 1]
            
            delta = (self.rewards[t] + 
                    gamma * next_value * next_non_terminal - 
                    self.values[t])
            
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae
        
        # Compute returns
        self.returns[:self.size] = self.advantages[:self.size] + self.values[:self.size]
    
    def get_batch_iterator(self, batch_size: int, shuffle: bool = True):
        """
        Get iterator over batches of experience.
        
        Args:
            batch_size: Batch size for training
            shuffle: Whether to shuffle the data
            
        Yields:
            Dictionary containing batch data
        """
        # Flatten data [buffer_size * num_envs, ...]
        total_samples = self.size * self.num_envs
        
        states = self.states[:self.size].reshape(-1, self.state_dim)
        actions = self.actions[:self.size].reshape(-1)
        old_log_probs = self.log_probs[:self.size].reshape(-1)
        advantages = self.advantages[:self.size].reshape(-1)
        returns = self.returns[:self.size].reshape(-1)
        values = self.values[:self.size].reshape(-1)
        available_actions = self.available_actions[:self.size].reshape(-1, self.max_nodes)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Create indices
        indices = torch.arange(total_samples)
        if shuffle:
            indices = indices[torch.randperm(total_samples)]
        
        # Yield batches
        for start in range(0, total_samples, batch_size):
            end = min(start + batch_size, total_samples)
            batch_indices = indices[start:end]
            
            yield {
                'states': states[batch_indices],
                'actions': actions[batch_indices],
                'old_log_probs': old_log_probs[batch_indices],
                'advantages': advantages[batch_indices],
                'returns': returns[batch_indices],
                'old_values': values[batch_indices],
                'available_actions': available_actions[batch_indices]
            }


class PPOTrainer:
    """
    Main PPO training engine implementing the complete PPO algorithm.
    
    Handles experience collection, advantage estimation, and policy updates
    with proper clipping and entropy regularization.
    """
    
    def __init__(self,
                 actor_critic: ActorCritic,
                 config: Optional[PPOConfig] = None,
                 device: torch.device = None,
                 logger: Optional[logging.Logger] = None):
        """
        Initialize PPO trainer.
        
        Args:
            actor_critic: Actor-Critic network
            config: PPO configuration
            device: Device for training
            logger: Logger for training metrics
        """
        self.actor_critic = actor_critic
        self.config = config or PPOConfig()
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = logger or logging.getLogger(__name__)
        
        # Move model to device
        self.actor_critic.to(self.device)
        
        # Initialize optimizers
        self._setup_optimizers()
        
        # Initialize experience buffer
        self.buffer = ExperienceBuffer(
            buffer_size=self.config.rollout_steps,
            num_envs=self.config.num_envs,
            state_dim=self.actor_critic.graph_encoder.get_output_dim(),
            max_nodes=self.actor_critic.max_nodes,
            device=self.device
        )
        
        # Training statistics
        self.training_stats = defaultdict(list)
        self.step_count = 0
        self.update_count = 0
        
    def _setup_optimizers(self):
        """Setup optimizers for actor and critic networks."""
        param_groups = self.actor_critic.get_parameters_for_optimizer()
        
        if self.config.optimizer_type.lower() == 'adam':
            self.actor_optimizer = optim.Adam(
                param_groups['actor'],
                lr=self.config.lr_actor,
                eps=self.config.eps,
                weight_decay=self.config.weight_decay
            )
            self.critic_optimizer = optim.Adam(
                param_groups['critic'],
                lr=self.config.lr_critic,
                eps=self.config.eps,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer_type.lower() == 'rmsprop':
            self.actor_optimizer = optim.RMSprop(
                param_groups['actor'],
                lr=self.config.lr_actor,
                eps=self.config.eps,
                weight_decay=self.config.weight_decay
            )
            self.critic_optimizer = optim.RMSprop(
                param_groups['critic'],
                lr=self.config.lr_critic,
                eps=self.config.eps,
                weight_decay=self.config.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer type: {self.config.optimizer_type}")
        
        # Setup learning rate schedulers
        if self.config.use_lr_scheduler:
            self._setup_lr_schedulers()
    
    def _setup_lr_schedulers(self):
        """Setup learning rate schedulers."""
        if self.config.lr_scheduler_type == 'linear':
            def lr_lambda(step):
                return max(0.0, 1.0 - step / self.config.lr_decay_steps)
            
            self.actor_scheduler = optim.lr_scheduler.LambdaLR(
                self.actor_optimizer, lr_lambda
            )
            self.critic_scheduler = optim.lr_scheduler.LambdaLR(
                self.critic_optimizer, lr_lambda
            )
        elif self.config.lr_scheduler_type == 'cosine':
            self.actor_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.actor_optimizer, T_max=self.config.lr_decay_steps
            )
            self.critic_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.critic_optimizer, T_max=self.config.lr_decay_steps
            )
        else:
            self.actor_scheduler = None
            self.critic_scheduler = None
    
    def collect_experience(self, 
                          envs: List[Any],
                          num_steps: int) -> Dict[str, float]:
        """
        Collect experience from parallel environments.
        
        Args:
            envs: List of environment instances
            num_steps: Number of steps to collect
            
        Returns:
            Dictionary with collection statistics
        """
        self.actor_critic.eval()
        
        # Reset buffer
        self.buffer.reset()
        
        # Initialize environment states
        states = []
        available_actions_list = []
        
        for env in envs:
            state_info = env.reset()
            states.append(state_info['graph'])
            available_actions_list.append(state_info['available_actions'])
        
        # Convert to tensors
        available_actions = torch.stack([
            actions.clone().detach().bool() if torch.is_tensor(actions) 
            else torch.tensor(actions, dtype=torch.bool) 
            for actions in available_actions_list
        ])
        
        # Collection statistics
        episode_rewards = []
        episode_lengths = []
        current_episode_rewards = [0.0] * len(envs)
        current_episode_lengths = [0] * len(envs)
        
        for step in range(num_steps):
            with torch.no_grad():
                # Get actions and values
                actions, log_probs, values = self.actor_critic.act(
                    states, available_actions
                )
                
                # Encode states for storage
                state_embeddings = self.actor_critic.encode_states(states)
            
            # Step environments
            next_states = []
            next_available_actions_list = []
            rewards = []
            dones = []
            
            for i, (env, action) in enumerate(zip(envs, actions)):
                obs, reward, done, info = env.step(action.item())
                
                next_states.append(obs['graph'])
                next_available_actions_list.append(obs['available_actions'])
                rewards.append(reward)
                dones.append(done)
                
                # Update episode statistics
                current_episode_rewards[i] += reward
                current_episode_lengths[i] += 1
                
                if done:
                    episode_rewards.append(current_episode_rewards[i])
                    episode_lengths.append(current_episode_lengths[i])
                    current_episode_rewards[i] = 0.0
                    current_episode_lengths[i] = 0
            
            # Convert to tensors
            rewards = torch.tensor(rewards, dtype=torch.float32)
            dones = torch.tensor(dones, dtype=torch.bool)
            next_available_actions = torch.stack([
                torch.tensor(actions, dtype=torch.bool) 
                for actions in next_available_actions_list
            ])
            
            # Store experience
            self.buffer.store(
                states=state_embeddings,
                actions=actions,
                rewards=rewards,
                values=values,
                log_probs=log_probs,
                dones=dones,
                available_actions=available_actions
            )
            
            # Update for next step
            states = next_states
            available_actions = next_available_actions
            self.step_count += len(envs)
        
        # Compute final values for GAE
        with torch.no_grad():
            final_state_embeddings = self.actor_critic.encode_states(states)
            final_values = self.actor_critic.critic(final_state_embeddings).squeeze(-1)
        
        # Compute GAE
        self.buffer.compute_gae(
            next_values=final_values,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda
        )
        
        # Return statistics
        stats = {
            'mean_episode_reward': np.mean(episode_rewards) if episode_rewards else 0.0,
            'mean_episode_length': np.mean(episode_lengths) if episode_lengths else 0.0,
            'num_episodes': len(episode_rewards),
            'total_steps': num_steps * len(envs)
        }
        
        return stats
    
    def update_policy(self) -> Dict[str, float]:
        """
        Perform PPO policy updates.
        
        Returns:
            Dictionary with update statistics
        """
        self.actor_critic.train()
        
        # Update statistics
        policy_losses = []
        value_losses = []
        entropies = []
        kl_divergences = []
        clip_fractions = []
        
        # Perform multiple epochs of updates
        for epoch in range(self.config.num_epochs):
            epoch_policy_losses = []
            epoch_value_losses = []
            epoch_entropies = []
            epoch_kl_divs = []
            epoch_clip_fracs = []
            
            # Iterate over batches
            for batch in self.buffer.get_batch_iterator(self.config.batch_size):
                # Move batch to device
                for key in batch:
                    batch[key] = batch[key].to(self.device)
                
                # Forward pass - need to handle state embeddings properly
                # Since we stored state embeddings, we need to use them directly
                # Get action logits and values from embeddings
                actor_states = batch['states']
                critic_states = batch['states']
                
                # Evaluate actions using state embeddings
                action_logits = self.actor_critic.actor(actor_states, batch['available_actions'])
                values = self.actor_critic.critic(critic_states)
                
                # Compute log probabilities and entropy
                from torch.distributions import Categorical
                dist = Categorical(logits=action_logits)
                log_probs = dist.log_prob(batch['actions'])
                entropy = dist.entropy()
                
                values = values.squeeze(-1)
                
                # Compute policy loss
                ratio = torch.exp(log_probs - batch['old_log_probs'])
                surr1 = ratio * batch['advantages']
                surr2 = torch.clamp(
                    ratio, 
                    1.0 - self.config.clip_ratio, 
                    1.0 + self.config.clip_ratio
                ) * batch['advantages']
                
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Compute value loss
                value_loss = F.mse_loss(values, batch['returns'])
                
                # Compute entropy loss
                entropy_loss = entropy.mean()
                
                # Total loss
                total_loss = (policy_loss + 
                             self.config.value_coef * value_loss - 
                             self.config.entropy_coef * entropy_loss)
                
                # Backward pass
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                total_loss.backward()
                
                # Gradient clipping
                actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.actor_critic.actor.parameters(), 
                    self.config.max_grad_norm
                )
                critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.actor_critic.critic.parameters(), 
                    self.config.max_grad_norm
                )
                
                # Optimizer step
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                
                # Compute additional statistics
                with torch.no_grad():
                    kl_div = (batch['old_log_probs'] - log_probs).mean()
                    clip_frac = ((ratio - 1.0).abs() > self.config.clip_ratio).float().mean()
                
                # Store statistics
                epoch_policy_losses.append(policy_loss.item())
                epoch_value_losses.append(value_loss.item())
                epoch_entropies.append(entropy_loss.item())
                epoch_kl_divs.append(kl_div.item())
                epoch_clip_fracs.append(clip_frac.item())
            
            # Store epoch statistics
            policy_losses.extend(epoch_policy_losses)
            value_losses.extend(epoch_value_losses)
            entropies.extend(epoch_entropies)
            kl_divergences.extend(epoch_kl_divs)
            clip_fractions.extend(epoch_clip_fracs)
            
            # Early stopping based on KL divergence
            mean_kl = np.mean(epoch_kl_divs)
            if mean_kl > self.config.target_kl:
                self.logger.info(f"Early stopping at epoch {epoch} due to KL divergence: {mean_kl:.4f}")
                break
        
        # Update learning rate schedulers
        if self.config.use_lr_scheduler:
            if self.actor_scheduler is not None:
                self.actor_scheduler.step()
            if self.critic_scheduler is not None:
                self.critic_scheduler.step()
        
        self.update_count += 1
        
        # Return statistics
        stats = {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropies),
            'kl_divergence': np.mean(kl_divergences),
            'clip_fraction': np.mean(clip_fractions),
            'actor_lr': self.actor_optimizer.param_groups[0]['lr'],
            'critic_lr': self.critic_optimizer.param_groups[0]['lr']
        }
        
        return stats
    
    def train_step(self, envs: List[Any]) -> Dict[str, float]:
        """
        Perform one complete training step (collect + update).
        
        Args:
            envs: List of environment instances
            
        Returns:
            Combined statistics from collection and update
        """
        # Collect experience
        collection_stats = self.collect_experience(envs, self.config.rollout_steps)
        
        # Update policy
        update_stats = self.update_policy()
        
        # Combine statistics
        combined_stats = {**collection_stats, **update_stats}
        
        # Store in training history
        for key, value in combined_stats.items():
            self.training_stats[key].append(value)
        
        # Log statistics
        if self.update_count % self.config.log_interval == 0:
            self._log_training_stats(combined_stats)
        
        return combined_stats
    
    def _log_training_stats(self, stats: Dict[str, float]):
        """Log training statistics."""
        log_msg = f"Update {self.update_count}, Step {self.step_count}"
        log_msg += f" | Reward: {stats['mean_episode_reward']:.3f}"
        log_msg += f" | Policy Loss: {stats['policy_loss']:.4f}"
        log_msg += f" | Value Loss: {stats['value_loss']:.4f}"
        log_msg += f" | Entropy: {stats['entropy']:.4f}"
        log_msg += f" | KL: {stats['kl_divergence']:.4f}"
        
        self.logger.info(log_msg)
    
    def save_checkpoint(self, filepath: str):
        """Save training checkpoint."""
        checkpoint = {
            'model_state_dict': self.actor_critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'config': self.config,
            'step_count': self.step_count,
            'update_count': self.update_count,
            'training_stats': dict(self.training_stats)
        }
        
        if self.config.use_lr_scheduler:
            if self.actor_scheduler is not None:
                checkpoint['actor_scheduler_state_dict'] = self.actor_scheduler.state_dict()
            if self.critic_scheduler is not None:
                checkpoint['critic_scheduler_state_dict'] = self.critic_scheduler.state_dict()
        
        torch.save(checkpoint, filepath)
        self.logger.info(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load training checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.actor_critic.load_state_dict(checkpoint['model_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        
        self.step_count = checkpoint['step_count']
        self.update_count = checkpoint['update_count']
        self.training_stats = defaultdict(list, checkpoint['training_stats'])
        
        if self.config.use_lr_scheduler:
            if 'actor_scheduler_state_dict' in checkpoint and self.actor_scheduler is not None:
                self.actor_scheduler.load_state_dict(checkpoint['actor_scheduler_state_dict'])
            if 'critic_scheduler_state_dict' in checkpoint and self.critic_scheduler is not None:
                self.critic_scheduler.load_state_dict(checkpoint['critic_scheduler_state_dict'])
        
        self.logger.info(f"Checkpoint loaded from {filepath}")
    
    def get_training_stats(self) -> Dict[str, List[float]]:
        """Get training statistics history."""
        return dict(self.training_stats)