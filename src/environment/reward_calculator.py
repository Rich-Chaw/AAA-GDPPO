"""
Reward calculation system for network dismantling environment.

This module implements various reward formulations for network dismantling,
including robustness-based, efficiency-based, and shaped rewards.
"""

from typing import Dict, Any, Optional
import networkx as nx
import numpy as np
from .state_representation import DismantlingState


class RewardCalculator:
    """
    Flexible reward calculation for different dismantling objectives.
    
    Supports multiple reward formulations:
    - robustness: Based on largest connected component reduction
    - efficiency: Reward per node removed
    - fragmentation: Based on number of components increase
    - shaped: Combination of immediate and potential-based rewards
    """
    
    def __init__(self, 
                 reward_type: str = 'robustness',
                 normalize: bool = True,
                 shaping_factor: float = 0.1):
        """
        Initialize reward calculator.
        
        Args:
            reward_type: Type of reward ('robustness', 'efficiency', 'fragmentation', 'shaped')
            normalize: Whether to normalize rewards
            shaping_factor: Factor for reward shaping (used in 'shaped' mode)
        """
        self.reward_type = reward_type
        self.normalize = normalize
        self.shaping_factor = shaping_factor
        
        # Validate reward type
        valid_types = ['robustness', 'efficiency', 'fragmentation', 'shaped']
        if reward_type not in valid_types:
            raise ValueError(f"Invalid reward_type: {reward_type}. Must be one of {valid_types}")
    
    def calculate_reward(self, 
                        prev_state: DismantlingState, 
                        action: int, 
                        next_state: DismantlingState) -> float:
        """
        Calculate reward based on dismantling progress.
        
        Args:
            prev_state: Previous state before action
            action: Action taken (node removed)
            next_state: Resulting state after action
            
        Returns:
            float: Calculated reward
        """
        if self.reward_type == 'robustness':
            return self._robustness_reward(prev_state, action, next_state)
        elif self.reward_type == 'efficiency':
            return self._efficiency_reward(prev_state, action, next_state)
        elif self.reward_type == 'fragmentation':
            return self._fragmentation_reward(prev_state, action, next_state)
        elif self.reward_type == 'shaped':
            return self._shaped_reward(prev_state, action, next_state)
        else:
            raise ValueError(f"Unknown reward type: {self.reward_type}")
    
    def _robustness_reward(self, 
                          prev_state: DismantlingState, 
                          action: int, 
                          next_state: DismantlingState) -> float:
        """
        Calculate reward based on largest connected component reduction.
        
        This is the primary reward signal focusing on network robustness.
        """
        # Calculate LCC size reduction
        lcc_reduction = prev_state.lcc_size - next_state.lcc_size
        
        # Base reward is the absolute reduction
        reward = float(lcc_reduction)
        
        # Bonus for significant fragmentation
        if lcc_reduction > 0:
            # Additional reward for relative improvement
            if prev_state.lcc_size > 0:
                relative_improvement = lcc_reduction / prev_state.lcc_size
                reward += relative_improvement * 10.0  # Scale factor
        
        # Penalty for no improvement
        if lcc_reduction <= 0:
            reward = -0.1  # Small penalty for ineffective actions
        
        # Normalize if requested
        if self.normalize and prev_state.original_node_count > 0:
            reward = reward / prev_state.original_node_count
        
        return reward
    
    def _efficiency_reward(self, 
                          prev_state: DismantlingState, 
                          action: int, 
                          next_state: DismantlingState) -> float:
        """
        Calculate reward based on efficiency (fragmentation per node removed).
        """
        lcc_reduction = prev_state.lcc_size - next_state.lcc_size
        
        # Efficiency is fragmentation achieved per step
        steps_taken = next_state.step_count
        if steps_taken == 0:
            return 0.0
        
        # Total fragmentation achieved so far
        total_fragmentation = prev_state.original_node_count - next_state.lcc_size
        efficiency = total_fragmentation / steps_taken
        
        # Immediate reward based on current step efficiency
        immediate_efficiency = lcc_reduction if lcc_reduction > 0 else -0.1
        
        # Combine immediate and cumulative efficiency
        reward = immediate_efficiency + 0.1 * efficiency
        
        if self.normalize and prev_state.original_node_count > 0:
            reward = reward / prev_state.original_node_count
        
        return reward
    
    def _fragmentation_reward(self, 
                             prev_state: DismantlingState, 
                             action: int, 
                             next_state: DismantlingState) -> float:
        """
        Calculate reward based on number of connected components increase.
        """
        # Count connected components
        prev_components = nx.number_connected_components(prev_state.graph)
        next_components = nx.number_connected_components(next_state.graph)
        
        component_increase = next_components - prev_components
        
        # Base reward for creating new components
        reward = float(component_increase) * 2.0
        
        # Additional reward for LCC reduction
        lcc_reduction = prev_state.lcc_size - next_state.lcc_size
        reward += lcc_reduction * 0.5
        
        # Penalty for no fragmentation
        if component_increase <= 0 and lcc_reduction <= 0:
            reward = -0.1
        
        if self.normalize and prev_state.original_node_count > 0:
            reward = reward / prev_state.original_node_count
        
        return reward
    
    def _shaped_reward(self, 
                      prev_state: DismantlingState, 
                      action: int, 
                      next_state: DismantlingState) -> float:
        """
        Calculate shaped reward combining immediate and potential-based rewards.
        """
        # Primary robustness reward
        robustness_reward = self._robustness_reward(prev_state, action, next_state)
        
        # Potential-based shaping
        potential_reward = self._calculate_potential_reward(prev_state, next_state)
        
        # Combine rewards
        total_reward = robustness_reward + self.shaping_factor * potential_reward
        
        return total_reward
    
    def _calculate_potential_reward(self, 
                                   prev_state: DismantlingState, 
                                   next_state: DismantlingState) -> float:
        """
        Calculate potential-based reward shaping.
        
        This provides additional guidance by estimating the potential
        for future fragmentation.
        """
        # Potential based on remaining high-degree nodes
        if next_state.graph.number_of_nodes() == 0:
            return 0.0
        
        # Calculate average degree of remaining nodes
        degrees = [d for n, d in next_state.graph.degree()]
        if not degrees:
            return 0.0
        
        avg_degree = np.mean(degrees)
        max_degree = max(degrees)
        
        # Higher potential for graphs with high-degree nodes
        degree_potential = (max_degree + avg_degree) / 2.0
        
        # Potential based on current fragmentation state
        lcc_ratio = next_state.lcc_size / next_state.original_node_count if next_state.original_node_count > 0 else 0.0
        fragmentation_potential = 1.0 - lcc_ratio  # Higher when more fragmented
        
        # Combine potentials
        potential = degree_potential * fragmentation_potential
        
        if self.normalize and next_state.original_node_count > 0:
            potential = potential / next_state.original_node_count
        
        return potential
    
    def calculate_terminal_reward(self, final_state: DismantlingState) -> float:
        """
        Calculate terminal reward at the end of an episode.
        
        Args:
            final_state: Final state of the episode
            
        Returns:
            float: Terminal reward
        """
        # Reward based on final fragmentation achieved
        if final_state.original_node_count == 0:
            return 0.0
        
        final_lcc_ratio = final_state.lcc_size / final_state.original_node_count
        fragmentation_achieved = 1.0 - final_lcc_ratio
        
        # Base terminal reward
        terminal_reward = fragmentation_achieved * 100.0  # Scale factor
        
        # Efficiency bonus (less steps is better)
        if final_state.step_count > 0:
            efficiency_bonus = fragmentation_achieved / final_state.step_count * 10.0
            terminal_reward += efficiency_bonus
        
        # Bonus for achieving high fragmentation
        if final_lcc_ratio <= 0.1:  # Less than 10% of original size
            terminal_reward += 50.0  # Significant bonus
        elif final_lcc_ratio <= 0.2:  # Less than 20% of original size
            terminal_reward += 25.0  # Moderate bonus
        
        return terminal_reward
    
    def get_reward_info(self, 
                       prev_state: DismantlingState, 
                       action: int, 
                       next_state: DismantlingState) -> Dict[str, Any]:
        """
        Get detailed information about reward calculation.
        
        Returns:
            Dict containing reward breakdown and metrics
        """
        lcc_reduction = prev_state.lcc_size - next_state.lcc_size
        prev_components = nx.number_connected_components(prev_state.graph)
        next_components = nx.number_connected_components(next_state.graph)
        component_increase = next_components - prev_components
        
        info = {
            'reward_type': self.reward_type,
            'lcc_reduction': lcc_reduction,
            'prev_lcc_size': prev_state.lcc_size,
            'next_lcc_size': next_state.lcc_size,
            'component_increase': component_increase,
            'prev_components': prev_components,
            'next_components': next_components,
            'action_taken': action,
            'step_count': next_state.step_count
        }
        
        # Add reward type specific information
        if self.reward_type == 'robustness':
            info['robustness_reward'] = self._robustness_reward(prev_state, action, next_state)
        elif self.reward_type == 'efficiency':
            info['efficiency_reward'] = self._efficiency_reward(prev_state, action, next_state)
        elif self.reward_type == 'fragmentation':
            info['fragmentation_reward'] = self._fragmentation_reward(prev_state, action, next_state)
        elif self.reward_type == 'shaped':
            info['robustness_component'] = self._robustness_reward(prev_state, action, next_state)
            info['potential_component'] = self._calculate_potential_reward(prev_state, next_state)
            info['shaped_reward'] = self._shaped_reward(prev_state, action, next_state)
        
        return info