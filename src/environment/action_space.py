"""
Action space management and validation for network dismantling environment.

This module handles action space definition, masking, and validation
for node selection in network dismantling.
"""

from typing import List, Set, Optional, Tuple, Dict
import torch
import networkx as nx
import numpy as np
from .state_representation import DismantlingState


class ActionSpace:
    """
    Discrete action space for node selection with dynamic masking.
    
    Manages valid actions, action masking, and action validation
    for network dismantling environment.
    """
    
    def __init__(self, max_nodes: int):
        """
        Initialize action space.
        
        Args:
            max_nodes: Maximum number of nodes across all graphs
        """
        self.n = max_nodes  # Maximum number of nodes
        self.max_nodes = max_nodes
    
    def sample(self, available_actions: List[int]) -> int:
        """
        Sample random valid action.
        
        Args:
            available_actions: List of valid node indices
            
        Returns:
            int: Randomly sampled valid action
        """
        if not available_actions:
            raise ValueError("No available actions to sample from")
        
        return np.random.choice(available_actions)
    
    def contains(self, action: int, available_actions: List[int]) -> bool:
        """
        Check if action is valid.
        
        Args:
            action: Action to validate
            available_actions: List of valid actions
            
        Returns:
            bool: True if action is valid
        """
        return action in available_actions
    
    def get_action_mask(self, available_actions: List[int]) -> torch.Tensor:
        """
        Get binary mask for valid actions.
        
        Args:
            available_actions: List of valid node indices
            
        Returns:
            torch.Tensor: Binary mask [max_nodes] where 1 indicates valid action
        """
        mask = torch.zeros(self.max_nodes, dtype=torch.bool)
        for action in available_actions:
            if 0 <= action < self.max_nodes:
                mask[action] = True
        return mask
    
    def mask_invalid_actions(self, 
                           action_logits: torch.Tensor, 
                           available_actions: List[int]) -> torch.Tensor:
        """
        Mask invalid actions by setting their logits to negative infinity.
        
        Args:
            action_logits: Raw action logits [batch_size, max_nodes] or [max_nodes]
            available_actions: List of valid actions
            
        Returns:
            torch.Tensor: Masked action logits
        """
        if action_logits.dim() == 1:
            # Single sample case
            masked_logits = action_logits.clone()
            mask = self.get_action_mask(available_actions)
            masked_logits[~mask] = float('-inf')
            return masked_logits
        else:
            # Batch case - assume all samples have same available actions
            masked_logits = action_logits.clone()
            mask = self.get_action_mask(available_actions)
            masked_logits[:, ~mask] = float('-inf')
            return masked_logits


class ActionValidator:
    """
    Validates actions and manages action availability in network dismantling.
    
    Handles dynamic action masking, disconnected components, and isolated nodes.
    """
    
    def __init__(self):
        """Initialize action validator."""
        pass
    
    def get_available_actions(self, state: DismantlingState) -> List[int]:
        """
        Get list of valid actions (nodes that can be removed).
        
        Args:
            state: Current dismantling state
            
        Returns:
            List[int]: Valid node indices for removal
        """
        if state.graph.number_of_nodes() == 0:
            return []
        
        # All remaining nodes are potentially removable
        available_nodes = list(state.graph.nodes())
        
        # Filter out any nodes that shouldn't be removed
        # (e.g., isolated nodes if we want to prioritize connected nodes)
        filtered_nodes = self._filter_actions(state, available_nodes)
        
        return sorted(filtered_nodes)
    
    def _filter_actions(self, state: DismantlingState, candidate_actions: List[int]) -> List[int]:
        """
        Filter candidate actions based on dismantling strategy.
        
        Args:
            state: Current dismantling state
            candidate_actions: Candidate node indices
            
        Returns:
            List[int]: Filtered valid actions
        """
        if not candidate_actions:
            return []
        
        # For now, allow all remaining nodes to be removed
        # Future enhancements could prioritize based on:
        # - Node degree
        # - Centrality measures
        # - Component membership
        
        return candidate_actions
    
    def validate_action(self, action: int, state: DismantlingState) -> Tuple[bool, str]:
        """
        Validate if an action is legal in the current state.
        
        Args:
            action: Node index to remove
            state: Current dismantling state
            
        Returns:
            Tuple[bool, str]: (is_valid, error_message)
        """
        # Check if action is an integer
        if not isinstance(action, (int, np.integer)):
            return False, f"Action must be an integer, got {type(action)}"
        
        # Check if action is in valid range
        if action < 0:
            return False, f"Action must be non-negative, got {action}"
        
        # Check if node exists in current graph
        if action not in state.graph.nodes():
            return False, f"Node {action} does not exist in current graph"
        
        # Check if node was already removed
        if action in state.removed_nodes:
            return False, f"Node {action} was already removed"
        
        # Check if action is in available actions
        if action not in state.available_actions:
            return False, f"Node {action} is not in available actions"
        
        return True, ""
    
    def update_available_actions(self, state: DismantlingState) -> List[int]:
        """
        Update available actions after state change.
        
        Args:
            state: Current dismantling state
            
        Returns:
            List[int]: Updated available actions
        """
        return self.get_available_actions(state)
    
    def handle_disconnected_components(self, 
                                     state: DismantlingState,
                                     prioritize_largest: bool = True) -> List[int]:
        """
        Handle action selection when graph has disconnected components.
        
        Args:
            state: Current dismantling state
            prioritize_largest: Whether to prioritize nodes in largest component
            
        Returns:
            List[int]: Prioritized available actions
        """
        if state.graph.number_of_nodes() == 0:
            return []
        
        # Get connected components
        components = list(nx.connected_components(state.graph))
        
        if len(components) <= 1:
            # Single component or empty graph
            return self.get_available_actions(state)
        
        if prioritize_largest:
            # Sort components by size (largest first)
            components.sort(key=len, reverse=True)
            
            # Return nodes from largest component first
            prioritized_actions = []
            for component in components:
                component_nodes = sorted(list(component))
                prioritized_actions.extend(component_nodes)
            
            return prioritized_actions
        else:
            # Return all available actions without prioritization
            return self.get_available_actions(state)
    
    def handle_isolated_nodes(self, 
                            state: DismantlingState,
                            remove_isolated_first: bool = False) -> List[int]:
        """
        Handle isolated nodes in the graph.
        
        Args:
            state: Current dismantling state
            remove_isolated_first: Whether to prioritize isolated nodes for removal
            
        Returns:
            List[int]: Actions with isolated node handling
        """
        if state.graph.number_of_nodes() == 0:
            return []
        
        # Identify isolated nodes (degree 0)
        isolated_nodes = [node for node, degree in state.graph.degree() if degree == 0]
        connected_nodes = [node for node in state.graph.nodes() if node not in isolated_nodes]
        
        if remove_isolated_first:
            # Prioritize isolated nodes for removal
            return sorted(isolated_nodes) + sorted(connected_nodes)
        else:
            # Prioritize connected nodes (isolated nodes last)
            return sorted(connected_nodes) + sorted(isolated_nodes)
    
    def get_strategic_actions(self, 
                            state: DismantlingState,
                            strategy: str = 'degree') -> List[int]:
        """
        Get strategically ordered actions based on node importance.
        
        Args:
            state: Current dismantling state
            strategy: Strategy for ordering ('degree', 'betweenness', 'closeness')
            
        Returns:
            List[int]: Strategically ordered actions
        """
        if state.graph.number_of_nodes() == 0:
            return []
        
        available_actions = self.get_available_actions(state)
        
        if not available_actions:
            return []
        
        if strategy == 'degree':
            # Order by degree (highest first)
            node_degrees = [(node, state.graph.degree(node)) for node in available_actions]
            node_degrees.sort(key=lambda x: x[1], reverse=True)
            return [node for node, _ in node_degrees]
        
        elif strategy == 'betweenness':
            # Order by betweenness centrality (highest first)
            betweenness = nx.betweenness_centrality(state.graph)
            node_betweenness = [(node, betweenness[node]) for node in available_actions]
            node_betweenness.sort(key=lambda x: x[1], reverse=True)
            return [node for node, _ in node_betweenness]
        
        elif strategy == 'closeness':
            # Order by closeness centrality (highest first)
            closeness = nx.closeness_centrality(state.graph)
            node_closeness = [(node, closeness[node]) for node in available_actions]
            node_closeness.sort(key=lambda x: x[1], reverse=True)
            return [node for node, _ in node_closeness]
        
        else:
            # Default: return available actions as-is
            return available_actions
    
    def get_action_priorities(self, 
                            state: DismantlingState) -> Dict[int, float]:
        """
        Get priority scores for each available action.
        
        Args:
            state: Current dismantling state
            
        Returns:
            Dict[int, float]: Mapping from action to priority score
        """
        available_actions = self.get_available_actions(state)
        
        if not available_actions:
            return {}
        
        priorities = {}
        
        # Calculate degree-based priorities
        for node in available_actions:
            degree = state.graph.degree(node)
            priorities[node] = float(degree)
        
        # Normalize priorities
        if priorities:
            max_priority = max(priorities.values())
            if max_priority > 0:
                priorities = {node: score / max_priority for node, score in priorities.items()}
        
        return priorities