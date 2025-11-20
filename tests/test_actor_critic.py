"""
Unit tests for Actor-Critic network architecture.

Tests the ActorNetwork, CriticNetwork, and ActorCritic classes
to ensure proper functionality and integration.
"""

import unittest
import torch
import torch.nn as nn
import networkx as nx
import numpy as np
from typing import List

# Import the modules to test
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.graph_encoder import GraphSageEncoder, GINEncoder, S2VEncoder
from models.actor_critic import ActorNetwork, CriticNetwork, ActorCritic


class TestActorNetwork(unittest.TestCase):
    """Test ActorNetwork functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.state_dim = 128
        self.max_nodes = 50
        self.batch_size = 4
        self.hidden_dim = 64
        
        self.actor = ActorNetwork(
            state_dim=self.state_dim,
            max_nodes=self.max_nodes,
            hidden_dim=self.hidden_dim,
            num_layers=2
        )
    
    def test_forward_pass(self):
        """Test forward pass through actor network."""
        # Create dummy state embeddings
        state_embeddings = torch.randn(self.batch_size, self.state_dim)
        
        # Forward pass
        action_logits = self.actor(state_embeddings)
        
        # Check output shape
        self.assertEqual(action_logits.shape, (self.batch_size, self.max_nodes))
        
        # Check that logits are finite
        self.assertTrue(torch.isfinite(action_logits).all())
    
    def test_action_masking(self):
        """Test action masking functionality."""
        state_embeddings = torch.randn(self.batch_size, self.state_dim)
        
        # Create action mask (some actions unavailable)
        available_actions = torch.ones(self.batch_size, self.max_nodes)
        available_actions[:, :10] = 0  # First 10 actions unavailable
        
        # Forward pass with masking
        action_logits = self.actor(state_embeddings, available_actions)
        
        # Check that masked actions have very low logits
        masked_logits = action_logits[:, :10]
        self.assertTrue((masked_logits < -1e7).all())
        
        # Check that unmasked actions have reasonable logits
        unmasked_logits = action_logits[:, 10:]
        self.assertTrue((unmasked_logits > -1e7).all())
    
    def test_action_sampling(self):
        """Test action sampling functionality."""
        state_embeddings = torch.randn(self.batch_size, self.state_dim)
        
        # Test stochastic sampling
        actions, log_probs = self.actor.sample_action(state_embeddings, deterministic=False)
        
        # Check output shapes
        self.assertEqual(actions.shape, (self.batch_size,))
        self.assertEqual(log_probs.shape, (self.batch_size,))
        
        # Check that actions are valid indices
        self.assertTrue((actions >= 0).all())
        self.assertTrue((actions < self.max_nodes).all())
        
        # Check that log probabilities are negative (since probs < 1)
        self.assertTrue((log_probs <= 0).all())
        
        # Test deterministic sampling
        det_actions, det_log_probs = self.actor.sample_action(state_embeddings, deterministic=True)
        
        # Check output shapes
        self.assertEqual(det_actions.shape, (self.batch_size,))
        self.assertEqual(det_log_probs.shape, (self.batch_size,))
    
    def test_action_evaluation(self):
        """Test action evaluation functionality."""
        state_embeddings = torch.randn(self.batch_size, self.state_dim)
        actions = torch.randint(0, self.max_nodes, (self.batch_size,))
        
        # Evaluate actions
        log_probs, entropy = self.actor.evaluate_actions(state_embeddings, actions)
        
        # Check output shapes
        self.assertEqual(log_probs.shape, (self.batch_size,))
        self.assertEqual(entropy.shape, (self.batch_size,))
        
        # Check that entropy is non-negative
        self.assertTrue((entropy >= 0).all())


class TestCriticNetwork(unittest.TestCase):
    """Test CriticNetwork functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.state_dim = 128
        self.batch_size = 4
        self.hidden_dim = 64
        
        self.critic = CriticNetwork(
            state_dim=self.state_dim,
            hidden_dim=self.hidden_dim,
            num_layers=2
        )
    
    def test_forward_pass(self):
        """Test forward pass through critic network."""
        # Create dummy state embeddings
        state_embeddings = torch.randn(self.batch_size, self.state_dim)
        
        # Forward pass
        state_values = self.critic(state_embeddings)
        
        # Check output shape
        self.assertEqual(state_values.shape, (self.batch_size, 1))
        
        # Check that values are finite
        self.assertTrue(torch.isfinite(state_values).all())
    
    def test_value_target_computation(self):
        """Test value target computation."""
        rewards = torch.randn(self.batch_size)
        next_values = torch.randn(self.batch_size)
        dones = torch.randint(0, 2, (self.batch_size,)).float()
        gamma = 0.99
        
        # Compute value targets
        value_targets = self.critic.compute_value_targets(rewards, next_values, dones, gamma)
        
        # Check output shape
        self.assertEqual(value_targets.shape, (self.batch_size,))
        
        # Check that targets are finite
        self.assertTrue(torch.isfinite(value_targets).all())
        
        # Check that done episodes only use immediate reward
        done_mask = dones.bool()
        if done_mask.any():
            expected_done_targets = rewards[done_mask]
            actual_done_targets = value_targets[done_mask]
            torch.testing.assert_close(actual_done_targets, expected_done_targets, rtol=1e-5, atol=1e-5)
    
    def test_gae_computation(self):
        """Test Generalized Advantage Estimation computation."""
        seq_len = 10
        batch_size = 4
        
        rewards = torch.randn(seq_len, batch_size)
        values = torch.randn(seq_len, batch_size)
        next_values = torch.randn(seq_len, batch_size)
        dones = torch.randint(0, 2, (seq_len, batch_size)).float()
        
        # Compute GAE
        advantages, returns = self.critic.compute_advantages(
            rewards, values, next_values, dones, gamma=0.99, gae_lambda=0.95
        )
        
        # Check output shapes
        self.assertEqual(advantages.shape, (seq_len, batch_size))
        self.assertEqual(returns.shape, (seq_len, batch_size))
        
        # Check that outputs are finite
        self.assertTrue(torch.isfinite(advantages).all())
        self.assertTrue(torch.isfinite(returns).all())
        
        # Check that returns = advantages + values
        expected_returns = advantages + values
        torch.testing.assert_close(returns, expected_returns, rtol=1e-5, atol=1e-5)
    
    def test_attention_head(self):
        """Test attention-based value head."""
        critic_attention = CriticNetwork(
            state_dim=self.state_dim,
            hidden_dim=self.hidden_dim,
            value_head_type='attention'
        )
        
        state_embeddings = torch.randn(self.batch_size, self.state_dim)
        state_values = critic_attention(state_embeddings)
        
        # Check output shape
        self.assertEqual(state_values.shape, (self.batch_size, 1))
        
        # Check that values are finite
        self.assertTrue(torch.isfinite(state_values).all())


class TestActorCritic(unittest.TestCase):
    """Test ActorCritic integration."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.node_feature_dim = 5
        self.embedding_dim = 64
        self.max_nodes = 30
        self.batch_size = 4
        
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
            hidden_dim=128
        )
    
    def _create_test_graphs(self) -> List[nx.Graph]:
        """Create test graphs for testing."""
        graphs = []
        for i in range(self.batch_size):
            # Create random graph
            n_nodes = np.random.randint(10, 25)
            p = 0.3
            graph = nx.erdos_renyi_graph(n_nodes, p)
            
            # Ensure graph is connected
            if not nx.is_connected(graph):
                # Add edges to make it connected
                components = list(nx.connected_components(graph))
                for j in range(len(components) - 1):
                    node1 = list(components[j])[0]
                    node2 = list(components[j + 1])[0]
                    graph.add_edge(node1, node2)
            
            graphs.append(graph)
        
        return graphs
    
    def test_forward_pass(self):
        """Test forward pass through Actor-Critic."""
        graphs = self._create_test_graphs()
        
        # Forward pass
        action_logits, state_values = self.actor_critic(graphs)
        
        # Check output shapes
        self.assertEqual(action_logits.shape, (self.batch_size, self.max_nodes))
        self.assertEqual(state_values.shape, (self.batch_size, 1))
        
        # Check that outputs are finite
        self.assertTrue(torch.isfinite(action_logits).all())
        self.assertTrue(torch.isfinite(state_values).all())
    
    def test_action_sampling(self):
        """Test action sampling through Actor-Critic."""
        graphs = self._create_test_graphs()
        
        # Create action masks based on actual graph sizes
        available_actions = torch.zeros(self.batch_size, self.max_nodes)
        for i, graph in enumerate(graphs):
            available_actions[i, :len(graph.nodes())] = 1
        
        # Sample actions
        actions, log_probs, state_values = self.actor_critic.act(
            graphs, available_actions, deterministic=False
        )
        
        # Check output shapes
        self.assertEqual(actions.shape, (self.batch_size,))
        self.assertEqual(log_probs.shape, (self.batch_size,))
        self.assertEqual(state_values.shape, (self.batch_size, 1))
        
        # Check that actions are valid (within available actions)
        for i in range(self.batch_size):
            action = actions[i].item()
            self.assertTrue(available_actions[i, action].item() == 1)
    
    def test_action_evaluation(self):
        """Test action evaluation through Actor-Critic."""
        graphs = self._create_test_graphs()
        
        # Create random actions (valid ones)
        actions = torch.zeros(self.batch_size, dtype=torch.long)
        available_actions = torch.zeros(self.batch_size, self.max_nodes)
        
        for i, graph in enumerate(graphs):
            n_nodes = len(graph.nodes())
            available_actions[i, :n_nodes] = 1
            actions[i] = torch.randint(0, n_nodes, (1,)).item()
        
        # Evaluate actions
        log_probs, state_values, entropy = self.actor_critic.evaluate(
            graphs, actions, available_actions
        )
        
        # Check output shapes
        self.assertEqual(log_probs.shape, (self.batch_size,))
        self.assertEqual(state_values.shape, (self.batch_size, 1))
        self.assertEqual(entropy.shape, (self.batch_size,))
        
        # Check that entropy is non-negative
        self.assertTrue((entropy >= 0).all())
    
    def test_parameter_grouping(self):
        """Test parameter grouping for optimizers."""
        param_groups = self.actor_critic.get_parameters_for_optimizer()
        
        # Check that we have actor and critic parameter groups
        self.assertIn('actor', param_groups)
        self.assertIn('critic', param_groups)
        
        # Check that parameter groups are not empty
        self.assertTrue(len(param_groups['actor']) > 0)
        self.assertTrue(len(param_groups['critic']) > 0)
        
        # Check that parameters are torch.nn.Parameter objects
        for param in param_groups['actor']:
            self.assertIsInstance(param, torch.nn.Parameter)
        
        for param in param_groups['critic']:
            self.assertIsInstance(param, torch.nn.Parameter)
    
    def test_separate_encoders(self):
        """Test Actor-Critic with separate encoders."""
        actor_critic_separate = ActorCritic(
            graph_encoder=self.graph_encoder,
            max_nodes=self.max_nodes,
            hidden_dim=128,
            shared_encoder=False
        )
        
        graphs = self._create_test_graphs()
        
        # Forward pass
        action_logits, state_values = actor_critic_separate(graphs)
        
        # Check output shapes
        self.assertEqual(action_logits.shape, (self.batch_size, self.max_nodes))
        self.assertEqual(state_values.shape, (self.batch_size, 1))
        
        # Check that outputs are finite
        self.assertTrue(torch.isfinite(action_logits).all())
        self.assertTrue(torch.isfinite(state_values).all())


if __name__ == '__main__':
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run tests
    unittest.main()