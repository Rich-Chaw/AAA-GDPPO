"""
Graph Neural Network Encoders for PPO-based Network Dismantling.

This module implements various graph neural network architectures:
- GraphEncoder: Abstract base class for all graph encoders
- GraphSageEncoder: GraphSage implementation with neighbor sampling
- GINEncoder: Graph Isomorphism Network implementation
- S2VEncoder: Structure2Vec implementation with full neighborhood aggregation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree
from torch_geometric.data import Data, Batch
import networkx as nx
from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Optional, Union
import numpy as np
from torch_scatter import scatter_add, scatter_mean, scatter_max


class GraphBatchProcessor:
    """Utility class for batching and processing variable-sized graphs."""
    
    def __init__(self):
        pass
    
    @staticmethod
    def networkx_to_pyg(graphs: List[nx.Graph], node_features: Optional[torch.Tensor] = None) -> Batch:
        """
        Convert list of NetworkX graphs to PyTorch Geometric batch.
        
        Args:
            graphs: List of NetworkX graphs
            node_features: Optional pre-computed node features [total_nodes, feature_dim]
            
        Returns:
            PyTorch Geometric batch object
        """
        data_list = []
        node_offset = 0
        
        for i, graph in enumerate(graphs):
            # Convert to edge index format
            edge_index = torch.tensor(list(graph.edges)).t().contiguous()
            if edge_index.numel() == 0:  # Handle empty graphs
                edge_index = torch.empty((2, 0), dtype=torch.long)
            
            # Extract node features for this graph
            num_nodes = len(graph.nodes())
            if node_features is not None:
                x = node_features[node_offset:node_offset + num_nodes]
            else:
                # Use default features (degree, clustering coefficient, etc.)
                x = GraphBatchProcessor.extract_default_node_features(graph)
            
            data = Data(x=x, edge_index=edge_index, num_nodes=num_nodes)
            data_list.append(data)
            node_offset += num_nodes
        
        return Batch.from_data_list(data_list)
    
    @staticmethod
    def extract_default_node_features(graph: nx.Graph) -> torch.Tensor:
        """
        Extract default structural node features from NetworkX graph.
        
        Args:
            graph: NetworkX graph
            
        Returns:
            Node features tensor [num_nodes, feature_dim]
        """
        features = []
        
        # Degree centrality
        degree_centrality = nx.degree_centrality(graph)
        
        # Clustering coefficient
        clustering = nx.clustering(graph)
        
        # Betweenness centrality (approximate for large graphs)
        if len(graph) <= 100:
            betweenness = nx.betweenness_centrality(graph)
        else:
            # Use approximate betweenness for large graphs
            betweenness = nx.betweenness_centrality(graph, k=min(100, len(graph)))
        
        # Closeness centrality (approximate for large graphs)
        if len(graph) <= 100:
            closeness = nx.closeness_centrality(graph)
        else:
            closeness = {node: 0.0 for node in graph.nodes()}  # Skip for large graphs
        
        # Combine features
        for node in sorted(graph.nodes()):
            node_features = [
                degree_centrality.get(node, 0.0),
                clustering.get(node, 0.0),
                betweenness.get(node, 0.0),
                closeness.get(node, 0.0),
                float(graph.degree(node))  # Raw degree
            ]
            features.append(node_features)
        
        return torch.tensor(features, dtype=torch.float32)
    
    @staticmethod
    def extract_graph_features(graphs: List[nx.Graph]) -> torch.Tensor:
        """
        Extract graph-level features from list of NetworkX graphs.
        
        Args:
            graphs: List of NetworkX graphs
            
        Returns:
            Graph features tensor [batch_size, feature_dim]
        """
        features = []
        
        for graph in graphs:
            num_nodes = len(graph)
            num_edges = len(graph.edges())
            
            # Basic graph statistics
            density = nx.density(graph) if num_nodes > 1 else 0.0
            
            # Clustering coefficient
            avg_clustering = nx.average_clustering(graph) if num_nodes > 0 else 0.0
            
            # Connected components
            num_components = nx.number_connected_components(graph)
            
            # Largest connected component size
            if num_components > 0:
                largest_cc_size = len(max(nx.connected_components(graph), key=len))
            else:
                largest_cc_size = 0
            
            graph_features = [
                float(num_nodes),
                float(num_edges),
                density,
                avg_clustering,
                float(num_components),
                float(largest_cc_size),
                float(largest_cc_size) / max(num_nodes, 1)  # Relative LCC size
            ]
            features.append(graph_features)
        
        return torch.tensor(features, dtype=torch.float32)


class GraphEncoder(nn.Module, ABC):
    """
    Abstract base class for graph neural network encoders.
    
    All graph encoders should inherit from this class and implement the forward method.
    Provides common functionality for graph processing and feature extraction.
    """
    
    def __init__(self, 
                 node_feature_dim: int,
                 embedding_dim: int,
                 num_layers: int = 3,
                 dropout: float = 0.1,
                 batch_norm: bool = True):
        """
        Initialize base graph encoder.
        
        Args:
            node_feature_dim: Dimension of input node features
            embedding_dim: Dimension of output node embeddings
            num_layers: Number of GNN layers
            dropout: Dropout probability
            batch_norm: Whether to use batch normalization
        """
        super(GraphEncoder, self).__init__()
        
        self.node_feature_dim = node_feature_dim
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.batch_norm = batch_norm
        
        # Graph batch processor
        self.batch_processor = GraphBatchProcessor()
        
        # Common components
        if batch_norm:
            self.batch_norms = nn.ModuleList([
                nn.BatchNorm1d(embedding_dim) for _ in range(num_layers)
            ])
        
        self.dropout_layer = nn.Dropout(dropout)
        
        # Graph-level readout layers
        self.graph_readout = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim)
        )
    
    @abstractmethod
    def forward(self, 
                batch_graphs: Union[List[nx.Graph], Batch], 
                node_features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the graph encoder.
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            node_features: Optional pre-computed node features
            
        Returns:
            Tuple of (node_embeddings, graph_embeddings)
            - node_embeddings: [total_nodes, embedding_dim]
            - graph_embeddings: [batch_size, embedding_dim]
        """
        pass
    
    def _prepare_batch(self, 
                      batch_graphs: Union[List[nx.Graph], Batch], 
                      node_features: Optional[torch.Tensor] = None) -> Batch:
        """
        Prepare batch for processing.
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            node_features: Optional pre-computed node features
            
        Returns:
            PyTorch Geometric batch object
        """
        if isinstance(batch_graphs, list):
            return self.batch_processor.networkx_to_pyg(batch_graphs, node_features)
        else:
            return batch_graphs
    
    def _graph_readout_pooling(self, 
                              node_embeddings: torch.Tensor, 
                              batch: torch.Tensor,
                              pooling: str = 'mean') -> torch.Tensor:
        """
        Perform graph-level readout pooling.
        
        Args:
            node_embeddings: Node embeddings [total_nodes, embedding_dim]
            batch: Batch assignment tensor [total_nodes]
            pooling: Pooling method ('mean', 'sum', 'max')
            
        Returns:
            Graph embeddings [batch_size, embedding_dim]
        """
        if pooling == 'mean':
            graph_embeddings = scatter_mean(node_embeddings, batch, dim=0)
        elif pooling == 'sum':
            graph_embeddings = scatter_add(node_embeddings, batch, dim=0)
        elif pooling == 'max':
            graph_embeddings, _ = scatter_max(node_embeddings, batch, dim=0)
        else:
            raise ValueError(f"Unknown pooling method: {pooling}")
        
        # Apply readout MLP
        graph_embeddings = self.graph_readout(graph_embeddings)
        
        return graph_embeddings
    
    def get_output_dim(self) -> int:
        """Return the output embedding dimension."""
        return self.embedding_dim


class GraphSageLayer(MessagePassing):
    """
    Single GraphSage layer with configurable aggregation.
    """
    
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int, 
                 aggr: str = 'mean',
                 bias: bool = True,
                 normalize: bool = True):
        """
        Initialize GraphSage layer.
        
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension
            aggr: Aggregation method ('mean', 'max', 'sum')
            bias: Whether to use bias in linear layers
            normalize: Whether to normalize embeddings
        """
        super(GraphSageLayer, self).__init__(aggr=aggr)
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalize = normalize
        
        # Linear transformations
        self.lin_self = nn.Linear(in_channels, out_channels, bias=bias)
        self.lin_neigh = nn.Linear(in_channels, out_channels, bias=bias)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Reset layer parameters."""
        self.lin_self.reset_parameters()
        self.lin_neigh.reset_parameters()
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through GraphSage layer.
        
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            Updated node embeddings [num_nodes, out_channels]
        """
        # Add self-loops
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        
        # Propagate messages
        out = self.propagate(edge_index, x=x)
        
        # Combine self and neighbor information
        out = self.lin_self(x) + self.lin_neigh(out)
        
        # Normalize if specified
        if self.normalize:
            out = F.normalize(out, p=2, dim=-1)
        
        return out
    
    def message(self, x_j: torch.Tensor) -> torch.Tensor:
        """Message function for neighbor aggregation."""
        return x_j


class GraphSageEncoder(GraphEncoder):
    """
    GraphSage encoder implementation with neighbor sampling support.
    
    GraphSage (Graph Sample and Aggregate) is designed for large-scale graphs
    by sampling and aggregating features from node neighborhoods.
    """
    
    def __init__(self, 
                 node_feature_dim: int,
                 embedding_dim: int,
                 num_layers: int = 3,
                 hidden_dim: Optional[int] = None,
                 aggr: str = 'mean',
                 dropout: float = 0.1,
                 batch_norm: bool = True,
                 residual: bool = True,
                 sample_sizes: Optional[List[int]] = None):
        """
        Initialize GraphSage encoder.
        
        Args:
            node_feature_dim: Dimension of input node features
            embedding_dim: Dimension of output embeddings
            num_layers: Number of GraphSage layers
            hidden_dim: Hidden dimension (defaults to embedding_dim)
            aggr: Aggregation method ('mean', 'max', 'sum')
            dropout: Dropout probability
            batch_norm: Whether to use batch normalization
            residual: Whether to use residual connections
            sample_sizes: Number of neighbors to sample per layer
        """
        super(GraphSageEncoder, self).__init__(
            node_feature_dim, embedding_dim, num_layers, dropout, batch_norm
        )
        
        self.hidden_dim = hidden_dim or embedding_dim
        self.aggr = aggr
        self.residual = residual
        self.sample_sizes = sample_sizes or [25, 10] * (num_layers // 2 + 1)
        
        # Build GraphSage layers
        self.sage_layers = nn.ModuleList()
        
        # Input layer
        self.sage_layers.append(
            GraphSageLayer(node_feature_dim, self.hidden_dim, aggr=aggr)
        )
        
        # Hidden layers
        for i in range(num_layers - 2):
            self.sage_layers.append(
                GraphSageLayer(self.hidden_dim, self.hidden_dim, aggr=aggr)
            )
        
        # Output layer
        if num_layers > 1:
            self.sage_layers.append(
                GraphSageLayer(self.hidden_dim, embedding_dim, aggr=aggr)
            )
        
        # Residual connection layers
        if residual:
            self.residual_layers = nn.ModuleList()
            for i in range(num_layers):
                in_dim = node_feature_dim if i == 0 else self.hidden_dim
                out_dim = embedding_dim if i == num_layers - 1 else self.hidden_dim
                
                if in_dim != out_dim:
                    self.residual_layers.append(nn.Linear(in_dim, out_dim))
                else:
                    self.residual_layers.append(nn.Identity())
    
    def forward(self, 
                batch_graphs: Union[List[nx.Graph], Batch], 
                node_features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through GraphSage encoder.
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            node_features: Optional pre-computed node features
            
        Returns:
            Tuple of (node_embeddings, graph_embeddings)
        """
        # Prepare batch
        batch = self._prepare_batch(batch_graphs, node_features)
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        
        # Store original features for residual connections
        residual_x = x
        
        # Apply GraphSage layers
        for i, sage_layer in enumerate(self.sage_layers):
            # Apply GraphSage layer
            x = sage_layer(x, edge_index)
            
            # Apply batch normalization
            if self.batch_norm and i < len(self.batch_norms):
                x = self.batch_norms[i](x)
            
            # Apply activation
            x = F.relu(x)
            
            # Apply dropout
            x = self.dropout_layer(x)
            
            # Add residual connection
            if self.residual:
                residual_transformed = self.residual_layers[i](residual_x)
                x = x + residual_transformed
                residual_x = x
        
        # Graph-level readout
        graph_embeddings = self._graph_readout_pooling(x, batch_idx, pooling=self.aggr)
        
        return x, graph_embeddings
    
    def sample_neighbors(self, 
                        edge_index: torch.Tensor, 
                        node_idx: torch.Tensor, 
                        num_neighbors: int) -> torch.Tensor:
        """
        Sample neighbors for given nodes (for large-scale graphs).
        
        Args:
            edge_index: Edge indices [2, num_edges]
            node_idx: Nodes to sample neighbors for
            num_neighbors: Number of neighbors to sample
            
        Returns:
            Sampled edge indices
        """
        # This is a simplified neighbor sampling implementation
        # In practice, you might want to use PyTorch Geometric's sampling utilities
        
        row, col = edge_index
        sampled_edges = []
        
        for node in node_idx:
            # Find neighbors of the node
            neighbors = col[row == node]
            
            if len(neighbors) > num_neighbors:
                # Sample without replacement
                sampled_neighbors = neighbors[torch.randperm(len(neighbors))[:num_neighbors]]
            else:
                sampled_neighbors = neighbors
            
            # Add edges
            for neighbor in sampled_neighbors:
                sampled_edges.append([node.item(), neighbor.item()])
        
        if sampled_edges:
            return torch.tensor(sampled_edges).t().contiguous()
        else:
            return torch.empty((2, 0), dtype=torch.long)


class GINLayer(MessagePassing):
    """
    Single Graph Isomorphism Network (GIN) layer.
    
    GIN is designed to be as expressive as the Weisfeiler-Lehman test
    for graph isomorphism by using learnable epsilon and MLPs.
    """
    
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int,
                 eps: float = 0.0,
                 train_eps: bool = True,
                 mlp_layers: int = 2):
        """
        Initialize GIN layer.
        
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension
            eps: Initial epsilon value for self-loop weighting
            train_eps: Whether epsilon is trainable
            mlp_layers: Number of MLP layers
        """
        super(GINLayer, self).__init__(aggr='add')  # GIN uses sum aggregation
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Learnable epsilon parameter
        if train_eps:
            self.eps = nn.Parameter(torch.tensor(eps))
        else:
            self.register_buffer('eps', torch.tensor(eps))
        
        # MLP for feature transformation
        if mlp_layers == 1:
            self.mlp = nn.Linear(in_channels, out_channels)
        else:
            layers = []
            layers.append(nn.Linear(in_channels, out_channels))
            layers.append(nn.ReLU())
            
            for _ in range(mlp_layers - 2):
                layers.append(nn.Linear(out_channels, out_channels))
                layers.append(nn.ReLU())
            
            layers.append(nn.Linear(out_channels, out_channels))
            self.mlp = nn.Sequential(*layers)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Reset layer parameters."""
        if hasattr(self.mlp, 'reset_parameters'):
            self.mlp.reset_parameters()
        else:
            for layer in self.mlp:
                if hasattr(layer, 'reset_parameters'):
                    layer.reset_parameters()
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through GIN layer.
        
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            Updated node embeddings [num_nodes, out_channels]
        """
        # Aggregate neighbor features
        out = self.propagate(edge_index, x=x)
        
        # Add self-loop with learnable epsilon
        out = (1 + self.eps) * x + out
        
        # Apply MLP
        out = self.mlp(out)
        
        return out
    
    def message(self, x_j: torch.Tensor) -> torch.Tensor:
        """Message function for neighbor aggregation."""
        return x_j


class GINEncoder(GraphEncoder):
    """
    Graph Isomorphism Network (GIN) encoder implementation.
    
    GIN is designed to be as expressive as the Weisfeiler-Lehman test
    and can distinguish different graph structures effectively.
    """
    
    def __init__(self, 
                 node_feature_dim: int,
                 embedding_dim: int,
                 num_layers: int = 3,
                 hidden_dim: Optional[int] = None,
                 eps: float = 0.0,
                 train_eps: bool = True,
                 mlp_layers: int = 2,
                 dropout: float = 0.1,
                 batch_norm: bool = True,
                 graph_pooling: str = 'sum'):
        """
        Initialize GIN encoder.
        
        Args:
            node_feature_dim: Dimension of input node features
            embedding_dim: Dimension of output embeddings
            num_layers: Number of GIN layers
            hidden_dim: Hidden dimension (defaults to embedding_dim)
            eps: Initial epsilon value for self-loop weighting
            train_eps: Whether epsilon is trainable
            mlp_layers: Number of MLP layers in each GIN layer
            dropout: Dropout probability
            batch_norm: Whether to use batch normalization
            graph_pooling: Graph-level pooling method ('sum', 'mean', 'max')
        """
        super(GINEncoder, self).__init__(
            node_feature_dim, embedding_dim, num_layers, dropout, batch_norm
        )
        
        self.hidden_dim = hidden_dim or embedding_dim
        self.eps = eps
        self.train_eps = train_eps
        self.mlp_layers = mlp_layers
        self.graph_pooling = graph_pooling
        
        # Build GIN layers
        self.gin_layers = nn.ModuleList()
        
        # Input layer
        self.gin_layers.append(
            GINLayer(node_feature_dim, self.hidden_dim, eps, train_eps, mlp_layers)
        )
        
        # Hidden layers
        for i in range(num_layers - 2):
            self.gin_layers.append(
                GINLayer(self.hidden_dim, self.hidden_dim, eps, train_eps, mlp_layers)
            )
        
        # Output layer
        if num_layers > 1:
            self.gin_layers.append(
                GINLayer(self.hidden_dim, embedding_dim, eps, train_eps, mlp_layers)
            )
        
        # Layer-wise graph pooling for hierarchical representation
        self.layer_pooling = nn.ModuleList()
        for i in range(num_layers):
            out_dim = embedding_dim if i == num_layers - 1 else self.hidden_dim
            self.layer_pooling.append(
                nn.Linear(out_dim, embedding_dim)
            )
    
    def forward(self, 
                batch_graphs: Union[List[nx.Graph], Batch], 
                node_features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through GIN encoder.
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            node_features: Optional pre-computed node features
            
        Returns:
            Tuple of (node_embeddings, graph_embeddings)
        """
        # Prepare batch
        batch = self._prepare_batch(batch_graphs, node_features)
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        
        # Store layer-wise representations for hierarchical pooling
        layer_representations = []
        
        # Apply GIN layers
        for i, gin_layer in enumerate(self.gin_layers):
            # Apply GIN layer
            x = gin_layer(x, edge_index)
            
            # Apply batch normalization
            if self.batch_norm and i < len(self.batch_norms):
                x = self.batch_norms[i](x)
            
            # Apply activation (except for the last layer)
            if i < len(self.gin_layers) - 1:
                x = F.relu(x)
            
            # Apply dropout
            x = self.dropout_layer(x)
            
            # Store layer representation for hierarchical pooling
            layer_repr = self._graph_readout_pooling(x, batch_idx, pooling=self.graph_pooling)
            layer_representations.append(self.layer_pooling[i](layer_repr))
        
        # Combine layer-wise representations
        graph_embeddings = torch.stack(layer_representations, dim=0).sum(dim=0)
        
        # Final graph readout
        graph_embeddings = self.graph_readout(graph_embeddings)
        
        return x, graph_embeddings
    
    def get_layer_representations(self, 
                                 batch_graphs: Union[List[nx.Graph], Batch], 
                                 node_features: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        """
        Get representations from all layers (useful for analysis).
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            node_features: Optional pre-computed node features
            
        Returns:
            List of node representations from each layer
        """
        # Prepare batch
        batch = self._prepare_batch(batch_graphs, node_features)
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        
        layer_representations = [x]
        
        # Apply GIN layers and store representations
        for i, gin_layer in enumerate(self.gin_layers):
            x = gin_layer(x, edge_index)
            
            if self.batch_norm and i < len(self.batch_norms):
                x = self.batch_norms[i](x)
            
            if i < len(self.gin_layers) - 1:
                x = F.relu(x)
            
            x = self.dropout_layer(x)
            layer_representations.append(x)
        
        return layer_representations


class S2VLayer(nn.Module):
    """
    Single Structure2Vec (S2V) layer for iterative embedding updates.
    
    S2V performs full neighborhood message passing with iterative updates
    until convergence or maximum iterations are reached.
    """
    
    def __init__(self, 
                 feature_dim: int,
                 embedding_dim: int,
                 aggr: str = 'mean',
                 bias: bool = True):
        """
        Initialize S2V layer.
        
        Args:
            feature_dim: Input feature dimension
            embedding_dim: Embedding dimension
            aggr: Aggregation method ('mean', 'sum', 'max')
            bias: Whether to use bias in linear layers
        """
        super(S2VLayer, self).__init__()
        
        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.aggr = aggr
        
        # Transformation networks
        self.feature_transform = nn.Linear(feature_dim, embedding_dim, bias=bias)
        self.neighbor_transform = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.self_transform = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        
        # Combination network
        self.combine = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Reset layer parameters."""
        self.feature_transform.reset_parameters()
        self.neighbor_transform.reset_parameters()
        self.self_transform.reset_parameters()
        
        for layer in self.combine:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()
    
    def forward(self, 
                node_features: torch.Tensor,
                embeddings: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through S2V layer.
        
        Args:
            node_features: Original node features [num_nodes, feature_dim]
            embeddings: Current node embeddings [num_nodes, embedding_dim]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            Updated node embeddings [num_nodes, embedding_dim]
        """
        num_nodes = node_features.size(0)
        
        # Transform original features
        feature_repr = self.feature_transform(node_features)
        
        # Aggregate neighbor embeddings
        row, col = edge_index
        neighbor_embeddings = embeddings[col]  # Get neighbor embeddings
        
        # Aggregate based on method
        if self.aggr == 'mean':
            neighbor_aggr = scatter_mean(neighbor_embeddings, row, dim=0, dim_size=num_nodes)
        elif self.aggr == 'sum':
            neighbor_aggr = scatter_add(neighbor_embeddings, row, dim=0, dim_size=num_nodes)
        elif self.aggr == 'max':
            neighbor_aggr, _ = scatter_max(neighbor_embeddings, row, dim=0, dim_size=num_nodes)
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggr}")
        
        # Transform aggregated neighbors
        neighbor_repr = self.neighbor_transform(neighbor_aggr)
        
        # Transform self embeddings
        self_repr = self.self_transform(embeddings)
        
        # Combine representations
        combined = torch.cat([feature_repr + self_repr, neighbor_repr], dim=-1)
        new_embeddings = self.combine(combined)
        
        return new_embeddings


class S2VEncoder(GraphEncoder):
    """
    Structure2Vec (S2V) encoder implementation with iterative embedding updates.
    
    S2V performs iterative message passing until convergence, making it suitable
    for smaller graphs where full neighborhood aggregation is feasible.
    """
    
    def __init__(self, 
                 node_feature_dim: int,
                 embedding_dim: int,
                 num_layers: int = 3,
                 max_iterations: int = 5,
                 aggr: str = 'mean',
                 dropout: float = 0.1,
                 batch_norm: bool = True,
                 convergence_threshold: float = 1e-6,
                 graph_pooling: str = 'mean'):
        """
        Initialize S2V encoder.
        
        Args:
            node_feature_dim: Dimension of input node features
            embedding_dim: Dimension of output embeddings
            num_layers: Number of S2V layers (different from iterations)
            max_iterations: Maximum iterations per layer
            aggr: Aggregation method ('mean', 'sum', 'max')
            dropout: Dropout probability
            batch_norm: Whether to use batch normalization
            convergence_threshold: Threshold for convergence detection
            graph_pooling: Graph-level pooling method
        """
        super(S2VEncoder, self).__init__(
            node_feature_dim, embedding_dim, num_layers, dropout, batch_norm
        )
        
        self.max_iterations = max_iterations
        self.aggr = aggr
        self.convergence_threshold = convergence_threshold
        self.graph_pooling = graph_pooling
        
        # Build S2V layers
        self.s2v_layers = nn.ModuleList()
        
        # All layers have the same structure in S2V
        for i in range(num_layers):
            self.s2v_layers.append(
                S2VLayer(node_feature_dim, embedding_dim, aggr)
            )
        
        # Initial embedding layer
        self.initial_embedding = nn.Linear(node_feature_dim, embedding_dim)
        
        # Layer combination weights
        self.layer_weights = nn.Parameter(torch.ones(num_layers) / num_layers)
    
    def forward(self, 
                batch_graphs: Union[List[nx.Graph], Batch], 
                node_features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through S2V encoder.
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            node_features: Optional pre-computed node features
            
        Returns:
            Tuple of (node_embeddings, graph_embeddings)
        """
        # Prepare batch
        batch = self._prepare_batch(batch_graphs, node_features)
        node_features, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        
        # Initialize embeddings
        embeddings = self.initial_embedding(node_features)
        embeddings = F.relu(embeddings)
        
        # Store layer outputs for combination
        layer_outputs = []
        
        # Apply S2V layers
        for layer_idx, s2v_layer in enumerate(self.s2v_layers):
            # Iterative updates within each layer
            layer_embeddings = embeddings.clone()
            
            for iteration in range(self.max_iterations):
                prev_embeddings = layer_embeddings.clone()
                
                # Update embeddings
                layer_embeddings = s2v_layer(node_features, layer_embeddings, edge_index)
                
                # Apply batch normalization
                if self.batch_norm and layer_idx < len(self.batch_norms):
                    layer_embeddings = self.batch_norms[layer_idx](layer_embeddings)
                
                # Apply activation
                layer_embeddings = F.relu(layer_embeddings)
                
                # Apply dropout
                layer_embeddings = self.dropout_layer(layer_embeddings)
                
                # Check for convergence
                if iteration > 0:
                    diff = torch.norm(layer_embeddings - prev_embeddings, dim=-1).mean()
                    if diff < self.convergence_threshold:
                        break
            
            layer_outputs.append(layer_embeddings)
            embeddings = layer_embeddings
        
        # Combine layer outputs with learned weights
        weighted_outputs = []
        for i, output in enumerate(layer_outputs):
            weighted_outputs.append(self.layer_weights[i] * output)
        
        final_embeddings = torch.stack(weighted_outputs, dim=0).sum(dim=0)
        
        # Graph-level readout
        graph_embeddings = self._graph_readout_pooling(
            final_embeddings, batch_idx, pooling=self.graph_pooling
        )
        
        return final_embeddings, graph_embeddings
    
    def get_convergence_info(self, 
                           batch_graphs: Union[List[nx.Graph], Batch], 
                           node_features: Optional[torch.Tensor] = None) -> Dict[str, List[int]]:
        """
        Get convergence information for analysis.
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            node_features: Optional pre-computed node features
            
        Returns:
            Dictionary with convergence iterations per layer
        """
        # Prepare batch
        batch = self._prepare_batch(batch_graphs, node_features)
        node_features, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        
        # Initialize embeddings
        embeddings = self.initial_embedding(node_features)
        embeddings = F.relu(embeddings)
        
        convergence_info = {'iterations_per_layer': []}
        
        # Track convergence for each layer
        for layer_idx, s2v_layer in enumerate(self.s2v_layers):
            layer_embeddings = embeddings.clone()
            
            for iteration in range(self.max_iterations):
                prev_embeddings = layer_embeddings.clone()
                
                # Update embeddings
                layer_embeddings = s2v_layer(node_features, layer_embeddings, edge_index)
                
                if self.batch_norm and layer_idx < len(self.batch_norms):
                    layer_embeddings = self.batch_norms[layer_idx](layer_embeddings)
                
                layer_embeddings = F.relu(layer_embeddings)
                layer_embeddings = self.dropout_layer(layer_embeddings)
                
                # Check for convergence
                if iteration > 0:
                    diff = torch.norm(layer_embeddings - prev_embeddings, dim=-1).mean()
                    if diff < self.convergence_threshold:
                        convergence_info['iterations_per_layer'].append(iteration + 1)
                        break
            else:
                # Max iterations reached
                convergence_info['iterations_per_layer'].append(self.max_iterations)
            
            embeddings = layer_embeddings
        
        return convergence_info


# Factory function for creating encoders
def create_graph_encoder(encoder_type: str, 
                        node_feature_dim: int,
                        embedding_dim: int,
                        **kwargs) -> GraphEncoder:
    """
    Factory function to create graph encoders.
    
    Args:
        encoder_type: Type of encoder ('graphsage', 'gin', 's2v')
        node_feature_dim: Dimension of input node features
        embedding_dim: Dimension of output embeddings
        **kwargs: Additional arguments for specific encoders
        
    Returns:
        Graph encoder instance
    """
    encoder_type = encoder_type.lower()
    
    if encoder_type == 'graphsage':
        return GraphSageEncoder(node_feature_dim, embedding_dim, **kwargs)
    elif encoder_type == 'gin':
        return GINEncoder(node_feature_dim, embedding_dim, **kwargs)
    elif encoder_type == 's2v':
        return S2VEncoder(node_feature_dim, embedding_dim, **kwargs)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}. "
                        f"Supported types: 'graphsage', 'gin', 's2v'")