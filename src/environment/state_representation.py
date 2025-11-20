"""
State representation for network dismantling environment.

This module defines the state representation that combines graph structure
and dismantling history for the PPO agent.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import torch
import networkx as nx
import numpy as np


@dataclass
class DismantlingState:
    """
    Complete state representation for network dismantling.
    
    This class encapsulates all information needed to represent the current
    state of a network dismantling episode, including the graph structure,
    dismantling history, and derived features.
    """
    
    graph: nx.Graph                    # Current graph structure
    removed_nodes: List[int]           # History of removed nodes
    step_count: int                    # Current step in episode
    lcc_size: int                     # Current largest connected component size
    available_actions: List[int]       # Valid nodes for removal
    original_node_count: int          # Original number of nodes
    
    # Optional embeddings (set by graph encoder if available)
    node_embeddings: Optional[torch.Tensor] = None  # [num_nodes, embed_dim]
    graph_embedding: Optional[torch.Tensor] = None  # [embed_dim]
    
    def __post_init__(self):
        """Initialize derived properties after object creation."""
        if self.lcc_size == 0:
            self.lcc_size = self._calculate_lcc_size()
    
    def _calculate_lcc_size(self) -> int:
        """Calculate the size of the largest connected component."""
        if self.graph.number_of_nodes() == 0:
            return 0
        
        connected_components = list(nx.connected_components(self.graph))
        if not connected_components:
            return 0
        
        return len(max(connected_components, key=len))
    
    def to_tensor(self) -> torch.Tensor:
        """
        Convert state to tensor representation for neural networks.
        
        Returns:
            torch.Tensor: Flattened state representation
        """
        # Basic graph statistics
        num_nodes = self.graph.number_of_nodes()
        num_edges = self.graph.number_of_edges()
        density = nx.density(self.graph) if num_nodes > 1 else 0.0
        
        # Dismantling progress
        removal_ratio = len(self.removed_nodes) / self.original_node_count
        lcc_ratio = self.lcc_size / self.original_node_count if self.original_node_count > 0 else 0.0
        
        # Step information
        step_ratio = self.step_count / self.original_node_count if self.original_node_count > 0 else 0.0
        
        # Basic features
        basic_features = torch.tensor([
            num_nodes,
            num_edges, 
            density,
            removal_ratio,
            lcc_ratio,
            step_ratio,
            len(self.available_actions)
        ], dtype=torch.float32)
        
        # If we have graph embeddings, concatenate them
        if self.graph_embedding is not None:
            return torch.cat([basic_features, self.graph_embedding])
        
        return basic_features
    
    def get_node_features(self) -> torch.Tensor:
        """
        Extract node-level features for the current graph.
        
        Returns:
            torch.Tensor: Node features [num_nodes, feature_dim]
        """
        if self.graph.number_of_nodes() == 0:
            return torch.empty(0, 4)  # 4 features per node
        
        # Calculate node features
        degrees = dict(self.graph.degree())
        betweenness = nx.betweenness_centrality(self.graph)
        closeness = nx.closeness_centrality(self.graph)
        clustering = nx.clustering(self.graph)
        
        # Create feature matrix
        node_features = []
        for node in self.graph.nodes():
            features = [
                degrees[node],
                betweenness[node],
                closeness[node],
                clustering[node]
            ]
            node_features.append(features)
        
        return torch.tensor(node_features, dtype=torch.float32)
    
    def get_action_mask(self, max_nodes: int) -> torch.Tensor:
        """
        Get action mask for valid actions.
        
        Args:
            max_nodes: Maximum number of nodes (action space size)
            
        Returns:
            torch.Tensor: Binary mask where 1 indicates valid action
        """
        mask = torch.zeros(max_nodes, dtype=torch.bool)
        for action in self.available_actions:
            if action < max_nodes:
                mask[action] = True
        return mask
    
    def copy(self) -> 'DismantlingState':
        """Create a deep copy of the state."""
        return DismantlingState(
            graph=self.graph.copy(),
            removed_nodes=self.removed_nodes.copy(),
            step_count=self.step_count,
            lcc_size=self.lcc_size,
            available_actions=self.available_actions.copy(),
            original_node_count=self.original_node_count,
            node_embeddings=self.node_embeddings.clone() if self.node_embeddings is not None else None,
            graph_embedding=self.graph_embedding.clone() if self.graph_embedding is not None else None
        )
    
    @classmethod
    def from_graph(cls, graph: nx.Graph, encoder=None) -> 'DismantlingState':
        """
        Create initial state from graph.
        
        Args:
            graph: NetworkX graph
            encoder: Optional graph encoder for embeddings
            
        Returns:
            DismantlingState: Initial state
        """
        # Ensure nodes are numbered consecutively from 0
        graph = nx.convert_node_labels_to_integers(graph, first_label=0)
        
        # Calculate initial properties
        lcc_size = len(max(nx.connected_components(graph), key=len)) if graph.number_of_nodes() > 0 else 0
        available_actions = list(graph.nodes())
        
        state = cls(
            graph=graph,
            removed_nodes=[],
            step_count=0,
            lcc_size=lcc_size,
            available_actions=available_actions,
            original_node_count=graph.number_of_nodes()
        )
        
        # Generate embeddings if encoder is provided
        if encoder is not None:
            try:
                node_features = state.get_node_features()
                if node_features.size(0) > 0:
                    node_embeddings, graph_embedding = encoder([graph], node_features.unsqueeze(0))
                    state.node_embeddings = node_embeddings.squeeze(0)
                    state.graph_embedding = graph_embedding.squeeze(0)
            except Exception as e:
                # If encoding fails, continue without embeddings
                print(f"Warning: Failed to generate embeddings: {e}")
        
        return state
    
    def is_terminal(self, max_steps: Optional[int] = None, target_lcc_ratio: float = 0.1) -> bool:
        """
        Check if the state is terminal.
        
        Args:
            max_steps: Maximum number of steps allowed
            target_lcc_ratio: Target LCC size ratio for termination
            
        Returns:
            bool: True if state is terminal
        """
        # No more nodes to remove
        if len(self.available_actions) == 0:
            return True
        
        # Reached target fragmentation
        lcc_ratio = self.lcc_size / self.original_node_count if self.original_node_count > 0 else 0.0
        if lcc_ratio <= target_lcc_ratio:
            return True
        
        # Exceeded maximum steps
        if max_steps is not None and self.step_count >= max_steps:
            return True
        
        return False
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get additional information about the current state.
        
        Returns:
            Dict containing state information
        """
        lcc_ratio = self.lcc_size / self.original_node_count if self.original_node_count > 0 else 0.0
        removal_ratio = len(self.removed_nodes) / self.original_node_count if self.original_node_count > 0 else 0.0
        
        return {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'lcc_size': self.lcc_size,
            'lcc_ratio': lcc_ratio,
            'removed_nodes': len(self.removed_nodes),
            'removal_ratio': removal_ratio,
            'step_count': self.step_count,
            'available_actions': len(self.available_actions),
            'density': nx.density(self.graph) if self.graph.number_of_nodes() > 1 else 0.0
        }