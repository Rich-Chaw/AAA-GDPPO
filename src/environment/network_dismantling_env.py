"""
Network dismantling environment following OpenAI Gym interface.

This module implements the main environment class for network dismantling
using reinforcement learning with PPO.
"""

from typing import Dict, Any, Tuple, List, Optional, Union
import numpy as np
import networkx as nx
import torch
from copy import deepcopy

from .state_representation import DismantlingState
from .reward_calculator import RewardCalculator
from .action_space import ActionSpace, ActionValidator


class NetworkDismantlingEnv:
    """
    Network dismantling environment implementing the sequential decision process.
    
    This environment follows the OpenAI Gym interface and represents network
    dismantling as a Markov Decision Process where:
    - State: Current graph structure and dismantling history
    - Action: Node selection for removal
    - Reward: Based on network fragmentation improvement
    - Done: Episode termination when sufficiently fragmented or max steps reached
    """
    
    def __init__(self, 
                 graph_generator=None,
                 max_steps: Optional[int] = None,
                 reward_type: str = 'robustness',
                 max_nodes: int = 200,
                 target_lcc_ratio: float = 0.1,
                 normalize_rewards: bool = True,
                 seed: Optional[int] = None):
        """
        Initialize network dismantling environment.
        
        Args:
            graph_generator: Graph generator for creating training graphs
            max_steps: Maximum steps per episode (None for no limit)
            reward_type: Type of reward calculation
            max_nodes: Maximum number of nodes (for action space)
            target_lcc_ratio: Target LCC ratio for episode termination
            normalize_rewards: Whether to normalize rewards
            seed: Random seed for reproducibility
        """
        self.graph_generator = graph_generator
        self.max_steps = max_steps
        self.target_lcc_ratio = target_lcc_ratio
        self.max_nodes = max_nodes
        self.seed = seed
        
        # Initialize components
        self.reward_calculator = RewardCalculator(
            reward_type=reward_type,
            normalize=normalize_rewards
        )
        self.action_space = ActionSpace(max_nodes)
        self.action_validator = ActionValidator()
        
        # Environment state
        self.current_state: Optional[DismantlingState] = None
        self.initial_graph: Optional[nx.Graph] = None
        self.episode_count = 0
        
        # Set random seed
        if seed is not None:
            np.random.seed(seed)
    
    def reset(self, graph: Optional[nx.Graph] = None) -> Dict[str, Any]:
        """
        Reset environment with new graph.
        
        Args:
            graph: Optional graph to use (if None, generates new graph)
            
        Returns:
            Dict: Initial observation
        """   
     # Get or generate graph
        if graph is not None:
            self.initial_graph = graph.copy()
        elif self.graph_generator is not None:
            self.initial_graph = self.graph_generator.generate_single()
        else:
            # Create a simple default graph for testing
            self.initial_graph = nx.barabasi_albert_graph(30, 2)
        
        # Ensure consecutive node labeling
        self.initial_graph = nx.convert_node_labels_to_integers(
            self.initial_graph, first_label=0
        )
        
        # Create initial state
        self.current_state = DismantlingState.from_graph(self.initial_graph)
        
        # Update available actions
        self.current_state.available_actions = self.action_validator.get_available_actions(
            self.current_state
        )
        
        self.episode_count += 1
        
        return self._get_observation()
    
    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Execute action (remove node) and return transition.
        
        Args:
            action: Node index to remove
            
        Returns:
            Tuple containing:
            - next_state: Updated observation
            - reward: Reward for the action
            - done: Whether episode is terminated
            - info: Additional information
        """
        if self.current_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        
        # Validate action
        is_valid, error_msg = self.action_validator.validate_action(action, self.current_state)
        if not is_valid:
            # Return negative reward for invalid action
            return self._get_observation(), -1.0, True, {'error': error_msg}
        
        # Store previous state for reward calculation
        prev_state = self.current_state.copy()
        
        # Execute action (remove node)
        self._remove_node(action)
        
        # Calculate reward
        reward = self.reward_calculator.calculate_reward(
            prev_state, action, self.current_state
        )
        
        # Check if episode is done
        done = self._is_done()
        
        # Add terminal reward if episode is complete
        if done:
            terminal_reward = self.reward_calculator.calculate_terminal_reward(self.current_state)
            reward += terminal_reward
        
        # Get additional info
        info = self._get_info(prev_state, action, reward)
        
        return self._get_observation(), reward, done, info
    
    def _remove_node(self, node: int):
        """Remove node from current graph and update state."""
        # Remove node from graph
        self.current_state.graph.remove_node(node)
        
        # Update state
        self.current_state.removed_nodes.append(node)
        self.current_state.step_count += 1
        self.current_state.lcc_size = self.current_state._calculate_lcc_size()
        
        # Update available actions
        self.current_state.available_actions = self.action_validator.get_available_actions(
            self.current_state
        )
    
    def _is_done(self) -> bool:
        """Check if episode should terminate."""
        return self.current_state.is_terminal(self.max_steps, self.target_lcc_ratio)
    
    def _get_observation(self) -> Dict[str, Any]:
        """Get current observation."""
        if self.current_state is None:
            raise RuntimeError("No current state available")
        
        return {
            'state_tensor': self.current_state.to_tensor(),
            'node_features': self.current_state.get_node_features(),
            'action_mask': self.current_state.get_action_mask(self.max_nodes),
            'available_actions': self.current_state.available_actions.copy(),
            'graph': self.current_state.graph.copy(),
            'step_count': self.current_state.step_count,
            'lcc_size': self.current_state.lcc_size
        }    

    def _get_info(self, prev_state: DismantlingState, action: int, reward: float) -> Dict[str, Any]:
        """Get additional information about the step."""
        info = self.current_state.get_info()
        
        # Add reward information
        reward_info = self.reward_calculator.get_reward_info(
            prev_state, action, self.current_state
        )
        info.update(reward_info)
        
        # Add action information
        info.update({
            'action_taken': action,
            'reward': reward,
            'episode_count': self.episode_count,
            'is_terminal': self._is_done()
        })
        
        return info
    
    def render(self, mode: str = 'human') -> Optional[Any]:
        """
        Render the environment.
        
        Args:
            mode: Rendering mode ('human', 'rgb_array', 'ansi')
            
        Returns:
            Rendered output (depends on mode)
        """
        if self.current_state is None:
            print("Environment not initialized")
            return None
        
        if mode == 'human':
            self._render_human()
        elif mode == 'ansi':
            return self._render_ansi()
        else:
            print(f"Render mode '{mode}' not supported")
            return None
    
    def _render_human(self):
        """Render environment state in human-readable format."""
        state = self.current_state
        print(f"\n=== Network Dismantling Environment ===")
        print(f"Episode: {self.episode_count}")
        print(f"Step: {state.step_count}")
        print(f"Nodes remaining: {state.graph.number_of_nodes()}")
        print(f"Edges remaining: {state.graph.number_of_edges()}")
        print(f"LCC size: {state.lcc_size}")
        print(f"LCC ratio: {state.lcc_size / state.original_node_count:.3f}")
        print(f"Removed nodes: {len(state.removed_nodes)}")
        print(f"Available actions: {len(state.available_actions)}")
        
        if state.available_actions:
            print(f"Next actions: {state.available_actions[:10]}{'...' if len(state.available_actions) > 10 else ''}")
        
        print(f"Terminal: {self._is_done()}")
        print("=" * 40)
    
    def _render_ansi(self) -> str:
        """Render environment state as ANSI string."""
        state = self.current_state
        lines = [
            "Network Dismantling Environment",
            f"Episode: {self.episode_count}, Step: {state.step_count}",
            f"Nodes: {state.graph.number_of_nodes()}, Edges: {state.graph.number_of_edges()}",
            f"LCC: {state.lcc_size} ({state.lcc_size / state.original_node_count:.3f})",
            f"Removed: {len(state.removed_nodes)}, Available: {len(state.available_actions)}",
            f"Terminal: {self._is_done()}"
        ]
        return "\n".join(lines)
    
    def get_available_actions(self) -> List[int]:
        """Get list of currently available actions."""
        if self.current_state is None:
            return []
        return self.current_state.available_actions.copy()
    
    def get_action_mask(self) -> torch.Tensor:
        """Get action mask for current state."""
        if self.current_state is None:
            return torch.zeros(self.max_nodes, dtype=torch.bool)
        return self.current_state.get_action_mask(self.max_nodes)
    
    def get_state_info(self) -> Dict[str, Any]:
        """Get detailed information about current state."""
        if self.current_state is None:
            return {}
        return self.current_state.get_info()
    
    def seed_env(self, seed: int):
        """Set random seed for environment."""
        self.seed = seed
        np.random.seed(seed)
        if self.graph_generator is not None and hasattr(self.graph_generator, 'seed'):
            self.graph_generator.seed(seed)
    
    def close(self):
        """Clean up environment resources."""
        self.current_state = None
        self.initial_graph = None
    
    # Properties for compatibility
    @property
    def observation_space(self):
        """Observation space (for compatibility with some RL libraries)."""
        # This is a simplified representation
        # In practice, observations are dictionaries with variable-sized components
        return None
    
    @property
    def action_space_size(self) -> int:
        """Size of action space."""
        return self.max_nodes
    
    def is_terminal(self) -> bool:
        """Check if current state is terminal."""
        if self.current_state is None:
            return True
        return self._is_done()
    
    def get_graph_copy(self) -> nx.Graph:
        """Get copy of current graph."""
        if self.current_state is None:
            raise RuntimeError("No current state available")
        return self.current_state.graph.copy()
    
    def get_initial_graph_copy(self) -> nx.Graph:
        """Get copy of initial graph."""
        if self.initial_graph is None:
            raise RuntimeError("No initial graph available")
        return self.initial_graph.copy()