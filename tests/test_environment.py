"""
Tests for network dismantling environment.
"""

import unittest
import networkx as nx
import torch
import numpy as np

from src.environment import NetworkDismantlingEnv, DismantlingState, RewardCalculator, ActionSpace, ActionValidator


class TestNetworkDismantlingEnv(unittest.TestCase):
    """Test network dismantling environment."""
    
    def setUp(self):
        """Set up test environment."""
        self.env = NetworkDismantlingEnv(
            max_steps=50,
            reward_type='robustness',
            max_nodes=100,
            seed=42
        )
    
    def test_environment_initialization(self):
        """Test environment initialization."""
        self.assertIsNotNone(self.env.reward_calculator)
        self.assertIsNotNone(self.env.action_space)
        self.assertIsNotNone(self.env.action_validator)
        self.assertEqual(self.env.max_nodes, 100)
        self.assertEqual(self.env.max_steps, 50)
    
    def test_reset_with_default_graph(self):
        """Test environment reset with default graph generation."""
        obs = self.env.reset()
        
        self.assertIsInstance(obs, dict)
        self.assertIn('state_tensor', obs)
        self.assertIn('action_mask', obs)
        self.assertIn('available_actions', obs)
        self.assertIn('graph', obs)
        
        # Check state is properly initialized
        self.assertIsNotNone(self.env.current_state)
        self.assertEqual(self.env.current_state.step_count, 0)
        self.assertEqual(len(self.env.current_state.removed_nodes), 0)
    
    def test_reset_with_custom_graph(self):
        """Test environment reset with custom graph."""
        # Create test graph
        test_graph = nx.path_graph(10)  # Simple path graph
        obs = self.env.reset(graph=test_graph)
        
        self.assertEqual(self.env.current_state.graph.number_of_nodes(), 10)
        self.assertEqual(self.env.current_state.original_node_count, 10)
        self.assertEqual(len(obs['available_actions']), 10)
    
    def test_step_valid_action(self):
        """Test taking a valid step."""
        self.env.reset()
        initial_nodes = self.env.current_state.graph.number_of_nodes()
        available_actions = self.env.get_available_actions()
        
        # Take first available action
        action = available_actions[0]
        obs, reward, done, info = self.env.step(action)
        
        # Check state updated correctly
        self.assertEqual(self.env.current_state.graph.number_of_nodes(), initial_nodes - 1)
        self.assertEqual(self.env.current_state.step_count, 1)
        self.assertIn(action, self.env.current_state.removed_nodes)
        
        # Check return values
        self.assertIsInstance(obs, dict)
        self.assertIsInstance(reward, (int, float))
        self.assertIsInstance(done, bool)
        self.assertIsInstance(info, dict)
    
    def test_step_invalid_action(self):
        """Test taking an invalid step."""
        self.env.reset()
        
        # Try to remove a node that doesn't exist
        invalid_action = 9999
        obs, reward, done, info = self.env.step(invalid_action)
        
        # Should return negative reward and terminate
        self.assertEqual(reward, -1.0)
        self.assertTrue(done)
        self.assertIn('error', info)


class TestDismantlingState(unittest.TestCase):
    """Test dismantling state representation."""
    
    def test_state_creation_from_graph(self):
        """Test creating state from graph."""
        graph = nx.karate_club_graph()
        state = DismantlingState.from_graph(graph)
        
        self.assertEqual(state.original_node_count, graph.number_of_nodes())
        self.assertEqual(state.step_count, 0)
        self.assertEqual(len(state.removed_nodes), 0)
        self.assertEqual(len(state.available_actions), graph.number_of_nodes())
    
    def test_state_tensor_conversion(self):
        """Test converting state to tensor."""
        graph = nx.path_graph(10)
        state = DismantlingState.from_graph(graph)
        
        tensor = state.to_tensor()
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertTrue(tensor.numel() > 0)
    
    def test_action_mask(self):
        """Test action mask generation."""
        graph = nx.path_graph(5)
        state = DismantlingState.from_graph(graph)
        
        mask = state.get_action_mask(10)
        self.assertEqual(mask.sum().item(), 5)  # 5 valid actions
        self.assertTrue(mask[:5].all())  # First 5 should be True
        self.assertFalse(mask[5:].any())  # Rest should be False


class TestRewardCalculator(unittest.TestCase):
    """Test reward calculation."""
    
    def test_robustness_reward(self):
        """Test robustness-based reward calculation."""
        calculator = RewardCalculator(reward_type='robustness')
        
        # Create test states
        graph1 = nx.path_graph(10)
        graph2 = graph1.copy()
        graph2.remove_node(5)  # Remove middle node to fragment
        
        prev_state = DismantlingState.from_graph(graph1)
        next_state = DismantlingState.from_graph(graph2)
        next_state.step_count = 1
        next_state.removed_nodes = [5]
        
        reward = calculator.calculate_reward(prev_state, 5, next_state)
        self.assertIsInstance(reward, (int, float))
    
    def test_different_reward_types(self):
        """Test different reward calculation types."""
        reward_types = ['robustness', 'efficiency', 'fragmentation', 'shaped']
        
        for reward_type in reward_types:
            calculator = RewardCalculator(reward_type=reward_type)
            
            # Create simple test case
            graph1 = nx.complete_graph(5)
            graph2 = graph1.copy()
            graph2.remove_node(0)
            
            prev_state = DismantlingState.from_graph(graph1)
            next_state = DismantlingState.from_graph(graph2)
            next_state.step_count = 1
            next_state.removed_nodes = [0]
            
            reward = calculator.calculate_reward(prev_state, 0, next_state)
            self.assertIsInstance(reward, (int, float))


class TestActionSpace(unittest.TestCase):
    """Test action space and validation."""
    
    def test_action_space_creation(self):
        """Test action space creation."""
        action_space = ActionSpace(max_nodes=50)
        self.assertEqual(action_space.n, 50)
        self.assertEqual(action_space.max_nodes, 50)
    
    def test_action_sampling(self):
        """Test action sampling."""
        action_space = ActionSpace(max_nodes=50)
        available_actions = [0, 1, 2, 5, 10]
        
        # Sample multiple times to check randomness
        samples = [action_space.sample(available_actions) for _ in range(10)]
        
        # All samples should be valid
        for sample in samples:
            self.assertIn(sample, available_actions)
    
    def test_action_masking(self):
        """Test action masking."""
        action_space = ActionSpace(max_nodes=10)
        available_actions = [1, 3, 5, 7]
        
        mask = action_space.get_action_mask(available_actions)
        self.assertEqual(mask.sum().item(), 4)
        
        # Check specific positions
        self.assertTrue(mask[1])
        self.assertTrue(mask[3])
        self.assertTrue(mask[5])
        self.assertTrue(mask[7])
        self.assertFalse(mask[0])
        self.assertFalse(mask[2])


if __name__ == '__main__':
    unittest.main()