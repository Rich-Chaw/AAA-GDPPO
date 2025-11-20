"""
Unit tests for PPO Trainer implementation.

Tests the PPOTrainer, PPOConfig, and ExperienceBuffer classes
to ensure proper functionality and integration.
"""

import unittest
import torch
import torch.nn as nn
import networkx as nx
import numpy as np
from typing import List, Dict, Any
from unittest.mock import Mock, MagicMock
import tempfile
import os

# Import the modules to test
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.graph_encoder import GraphSageEncoder
from models.actor_critic import ActorCritic

# Import PPO trainer components directly
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src', 'training'))
from ppo_trainer import PPOTrainer, PPOConfig, ExperienceBuffer


class MockEnvironment:
    """Mock environment for testing PPO trainer."""
    
    def __init__(self, max_steps: int = 10):
        self.max_steps = max_steps
        self.current_step = 0
        self.graph = None
        
    def reset(self) -> Dict[str, Any]:
        """Reset environment and return initial state."""
        self.current_step = 0
        # Create a simple test graph
        self.graph = nx.erdos_renyi_graph(15, 0.3)
        
        # Ensure graph is connected
        if not nx.is_connected(self.graph):
            components = list(nx.connected_components(self.graph))
            for i in range(len(components) - 1):
                node1 = list(components[i])[0]
                node2 = list(components[i + 1])[0]
                self.graph.add_edge(node1, node2)
        
        available_actions = torch.zeros(20)  # Assume max 20 nodes
        available_actions[:len(self.graph.nodes())] = 1
        
        return {
            'graph': self.graph,
            'available_actions': available_actions
        }
    
    def step(self, action: int) -> tuple:
        """Take a step in the environment."""
        self.current_step += 1
        
        # Remove the selected node
        if action < len(self.graph.nodes()):
            nodes_to_remove = [action]
            self.graph.remove_nodes_from(nodes_to_remove)
            
            # Relabel nodes to be consecutive
            mapping = {old: new for new, old in enumerate(sorted(self.graph.nodes()))}
            self.graph = nx.relabel_nodes(self.graph, mapping)
        
        # Calculate reward (simple: reduction in largest connected component)
        if len(self.graph.nodes()) > 0:
            lcc_size = len(max(nx.connected_components(self.graph), key=len))
            reward = 1.0 / (lcc_size + 1)  # Simple reward
        else:
            reward = 1.0
        
        # Check if done
        done = (self.current_step >= self.max_steps or 
                len(self.graph.nodes()) <= 2)
        
        # Create new available actions
        available_actions = torch.zeros(20)
        if len(self.graph.nodes()) > 0:
            available_actions[:len(self.graph.nodes())] = 1
        
        obs = {
            'graph': self.graph,
            'available_actions': available_actions
        }
        
        return obs, reward, done, {}


class TestPPOConfig(unittest.TestCase):
    """Test PPOConfig functionality."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = PPOConfig()
        
        # Check some key default values
        self.assertEqual(config.lr_actor, 3e-4)
        self.assertEqual(config.lr_critic, 1e-3)
        self.assertEqual(config.gamma, 0.99)
        self.assertEqual(config.gae_lambda, 0.95)
        self.assertEqual(config.clip_ratio, 0.2)
        self.assertEqual(config.entropy_coef, 0.01)
        self.assertEqual(config.value_coef, 0.5)
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = PPOConfig(
            lr_actor=1e-3,
            lr_critic=5e-4,
            gamma=0.95,
            clip_ratio=0.1
        )
        
        self.assertEqual(config.lr_actor, 1e-3)
        self.assertEqual(config.lr_critic, 5e-4)
        self.assertEqual(config.gamma, 0.95)
        self.assertEqual(config.clip_ratio, 0.1)


class TestExperienceBuffer(unittest.TestCase):
    """Test ExperienceBuffer functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.buffer_size = 10
        self.num_envs = 4
        self.state_dim = 64
        self.max_nodes = 20
        self.device = torch.device('cpu')
        
        self.buffer = ExperienceBuffer(
            buffer_size=self.buffer_size,
            num_envs=self.num_envs,
            state_dim=self.state_dim,
            max_nodes=self.max_nodes,
            device=self.device
        )
    
    def test_initialization(self):
        """Test buffer initialization."""
        self.assertEqual(self.buffer.buffer_size, self.buffer_size)
        self.assertEqual(self.buffer.num_envs, self.num_envs)
        self.assertEqual(self.buffer.state_dim, self.state_dim)
        self.assertEqual(self.buffer.max_nodes, self.max_nodes)
        self.assertEqual(self.buffer.ptr, 0)
        self.assertEqual(self.buffer.size, 0)
    
    def test_store_experience(self):
        """Test storing experience in buffer."""
        # Create dummy experience
        states = torch.randn(self.num_envs, self.state_dim)
        actions = torch.randint(0, self.max_nodes, (self.num_envs,))
        rewards = torch.randn(self.num_envs)
        values = torch.randn(self.num_envs, 1)
        log_probs = torch.randn(self.num_envs)
        dones = torch.randint(0, 2, (self.num_envs,)).bool()
        available_actions = torch.randint(0, 2, (self.num_envs, self.max_nodes)).bool()
        
        # Store experience
        self.buffer.store(states, actions, rewards, values, log_probs, dones, available_actions)
        
        # Check that data was stored
        self.assertEqual(self.buffer.ptr, 1)
        self.assertEqual(self.buffer.size, 1)
        
        # Check stored data shapes
        self.assertEqual(self.buffer.states[0].shape, (self.num_envs, self.state_dim))
        self.assertEqual(self.buffer.actions[0].shape, (self.num_envs,))
        self.assertEqual(self.buffer.rewards[0].shape, (self.num_envs,))
    
    def test_gae_computation(self):
        """Test GAE computation."""
        # Fill buffer with dummy data
        for i in range(5):
            states = torch.randn(self.num_envs, self.state_dim)
            actions = torch.randint(0, self.max_nodes, (self.num_envs,))
            rewards = torch.ones(self.num_envs) * 0.1  # Small positive rewards
            values = torch.randn(self.num_envs, 1)
            log_probs = torch.randn(self.num_envs)
            dones = torch.zeros(self.num_envs).bool()  # No episodes end
            available_actions = torch.ones(self.num_envs, self.max_nodes).bool()
            
            self.buffer.store(states, actions, rewards, values, log_probs, dones, available_actions)
        
        # Compute GAE
        next_values = torch.randn(self.num_envs)
        self.buffer.compute_gae(next_values, gamma=0.99, gae_lambda=0.95)
        
        # Check that advantages and returns were computed
        self.assertTrue(torch.isfinite(self.buffer.advantages[:self.buffer.size]).all())
        self.assertTrue(torch.isfinite(self.buffer.returns[:self.buffer.size]).all())
        
        # Check that returns = advantages + values
        expected_returns = self.buffer.advantages[:self.buffer.size] + self.buffer.values[:self.buffer.size]
        torch.testing.assert_close(
            self.buffer.returns[:self.buffer.size], 
            expected_returns, 
            rtol=1e-5, atol=1e-5
        )
    
    def test_batch_iterator(self):
        """Test batch iterator functionality."""
        # Fill buffer with dummy data
        for i in range(self.buffer_size):
            states = torch.randn(self.num_envs, self.state_dim)
            actions = torch.randint(0, self.max_nodes, (self.num_envs,))
            rewards = torch.randn(self.num_envs)
            values = torch.randn(self.num_envs, 1)
            log_probs = torch.randn(self.num_envs)
            dones = torch.randint(0, 2, (self.num_envs,)).bool()
            available_actions = torch.randint(0, 2, (self.num_envs, self.max_nodes)).bool()
            
            self.buffer.store(states, actions, rewards, values, log_probs, dones, available_actions)
        
        # Compute GAE
        next_values = torch.randn(self.num_envs)
        self.buffer.compute_gae(next_values)
        
        # Test batch iterator
        batch_size = 8
        batches = list(self.buffer.get_batch_iterator(batch_size))
        
        # Check that we get the expected number of batches
        total_samples = self.buffer_size * self.num_envs
        expected_batches = (total_samples + batch_size - 1) // batch_size
        self.assertEqual(len(batches), expected_batches)
        
        # Check batch contents
        for batch in batches:
            self.assertIn('states', batch)
            self.assertIn('actions', batch)
            self.assertIn('advantages', batch)
            self.assertIn('returns', batch)
            
            # Check batch sizes
            batch_actual_size = batch['states'].shape[0]
            self.assertLessEqual(batch_actual_size, batch_size)
            self.assertEqual(batch['states'].shape[1], self.state_dim)


class TestPPOTrainer(unittest.TestCase):
    """Test PPOTrainer functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.node_feature_dim = 5
        self.embedding_dim = 32  # Smaller for faster testing
        self.max_nodes = 20
        self.num_envs = 2  # Small number for testing
        
        # Create graph encoder
        self.graph_encoder = GraphSageEncoder(
            node_feature_dim=self.node_feature_dim,
            embedding_dim=self.embedding_dim,
            num_layers=2
        )
        
        # Create Actor-Critic
        self.actor_critic = ActorCritic(
            graph_encoder=self.graph_encoder,
            max_nodes=self.max_nodes,
            hidden_dim=64
        )
        
        # Create config
        self.config = PPOConfig(
            rollout_steps=5,  # Small for testing
            num_envs=self.num_envs,
            batch_size=4,
            num_epochs=2,
            lr_actor=1e-3,
            lr_critic=1e-3
        )
        
        # Create trainer
        self.trainer = PPOTrainer(
            actor_critic=self.actor_critic,
            config=self.config,
            device=torch.device('cpu')
        )
    
    def test_initialization(self):
        """Test trainer initialization."""
        self.assertIsInstance(self.trainer.actor_critic, ActorCritic)
        self.assertEqual(self.trainer.config.num_envs, self.num_envs)
        self.assertIsNotNone(self.trainer.actor_optimizer)
        self.assertIsNotNone(self.trainer.critic_optimizer)
        self.assertEqual(self.trainer.step_count, 0)
        self.assertEqual(self.trainer.update_count, 0)
    
    def test_experience_collection(self):
        """Test experience collection from environments."""
        # Create mock environments
        envs = [MockEnvironment(max_steps=10) for _ in range(self.num_envs)]
        
        # Collect experience
        stats = self.trainer.collect_experience(envs, num_steps=3)
        
        # Check statistics
        self.assertIn('mean_episode_reward', stats)
        self.assertIn('mean_episode_length', stats)
        self.assertIn('num_episodes', stats)
        self.assertIn('total_steps', stats)
        
        # Check that buffer was filled
        self.assertEqual(self.trainer.buffer.size, 3)
        
        # Check that step count was updated
        self.assertEqual(self.trainer.step_count, 3 * self.num_envs)
    
    def test_policy_update(self):
        """Test policy update functionality."""
        # Fill buffer with dummy experience
        for i in range(self.config.rollout_steps):
            states = torch.randn(self.num_envs, self.embedding_dim)
            actions = torch.randint(0, self.max_nodes, (self.num_envs,))
            rewards = torch.randn(self.num_envs)
            values = torch.randn(self.num_envs, 1)
            log_probs = torch.randn(self.num_envs)
            dones = torch.zeros(self.num_envs).bool()
            available_actions = torch.ones(self.num_envs, self.max_nodes).bool()
            
            self.trainer.buffer.store(
                states, actions, rewards, values, log_probs, dones, available_actions
            )
        
        # Compute GAE
        next_values = torch.randn(self.num_envs)
        self.trainer.buffer.compute_gae(next_values)
        
        # Perform policy update
        stats = self.trainer.update_policy()
        
        # Check statistics
        self.assertIn('policy_loss', stats)
        self.assertIn('value_loss', stats)
        self.assertIn('entropy', stats)
        self.assertIn('kl_divergence', stats)
        self.assertIn('clip_fraction', stats)
        
        # Check that update count was incremented
        self.assertEqual(self.trainer.update_count, 1)
    
    def test_checkpoint_save_load(self):
        """Test checkpoint saving and loading."""
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as f:
            checkpoint_path = f.name
        
        try:
            # Save checkpoint
            self.trainer.step_count = 100
            self.trainer.update_count = 10
            self.trainer.save_checkpoint(checkpoint_path)
            
            # Create new trainer
            new_trainer = PPOTrainer(
                actor_critic=ActorCritic(
                    graph_encoder=GraphSageEncoder(
                        node_feature_dim=self.node_feature_dim,
                        embedding_dim=self.embedding_dim,
                        num_layers=2
                    ),
                    max_nodes=self.max_nodes,
                    hidden_dim=64
                ),
                config=self.config,
                device=torch.device('cpu')
            )
            
            # Load checkpoint
            new_trainer.load_checkpoint(checkpoint_path)
            
            # Check that state was restored
            self.assertEqual(new_trainer.step_count, 100)
            self.assertEqual(new_trainer.update_count, 10)
            
        finally:
            # Clean up
            if os.path.exists(checkpoint_path):
                os.unlink(checkpoint_path)
    
    def test_training_step_integration(self):
        """Test complete training step integration."""
        # Create mock environments
        envs = [MockEnvironment(max_steps=5) for _ in range(self.num_envs)]
        
        # Perform training step
        stats = self.trainer.train_step(envs)
        
        # Check that we get combined statistics
        self.assertIn('mean_episode_reward', stats)
        self.assertIn('policy_loss', stats)
        self.assertIn('value_loss', stats)
        
        # Check that counters were updated
        self.assertGreater(self.trainer.step_count, 0)
        self.assertEqual(self.trainer.update_count, 1)
        
        # Check that statistics were stored
        self.assertGreater(len(self.trainer.training_stats), 0)


if __name__ == '__main__':
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run tests
    unittest.main()