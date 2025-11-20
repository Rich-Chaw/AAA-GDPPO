"""
Unit tests for graph encoder implementations.
"""

import unittest
import torch
import networkx as nx
import numpy as np
from src.models.graph_encoder import (
    GraphEncoder,
    GraphSageEncoder,
    GINEncoder,
    S2VEncoder,
    GraphBatchProcessor,
    create_graph_encoder
)


class TestGraphBatchProcessor(unittest.TestCase):
    """Test graph batch processing utilities."""
    
    def setUp(self):
        """Set up test graphs."""
        self.processor = GraphBatchProcessor()
        
        # Create test graphs
        self.graph1 = nx.erdos_renyi_graph(10, 0.3, seed=42)
        self.graph2 = nx.barabasi_albert_graph(15, 2, seed=42)
        self.graphs = [self.graph1, self.graph2]
    
    def test_networkx_to_pyg_conversion(self):
        """Test conversion from NetworkX to PyTorch Geometric format."""
        batch = self.processor.networkx_to_pyg(self.graphs)
        
        # Check batch properties
        self.assertEqual(batch.num_graphs, 2)
        self.assertEqual(batch.x.shape[1], 5)  # 5 default features
        self.assertTrue(batch.edge_index.shape[0] == 2)
    
    def test_default_node_features(self):
        """Test extraction of default node features."""
        features = self.processor.extract_default_node_features(self.graph1)
        
        # Check feature dimensions
        self.assertEqual(features.shape[0], len(self.graph1.nodes()))
        self.assertEqual(features.shape[1], 5)  # 5 features
        
        # Check feature ranges
        self.assertTrue(torch.all(features >= 0))
    
    def test_graph_features(self):
        """Test extraction of graph-level features."""
        features = self.processor.extract_graph_features(self.graphs)
        
        # Check dimensions
        self.assertEqual(features.shape[0], 2)  # 2 graphs
        self.assertEqual(features.shape[1], 7)  # 7 graph features


class TestGraphSageEncoder(unittest.TestCase):
    """Test GraphSage encoder implementation."""
    
    def setUp(self):
        """Set up test parameters."""
        self.node_feature_dim = 5
        self.embedding_dim = 32
        self.num_layers = 3
        
        # Create test graphs
        self.graphs = [
            nx.erdos_renyi_graph(10, 0.3, seed=42),
            nx.barabasi_albert_graph(15, 2, seed=42)
        ]
    
    def test_encoder_initialization(self):
        """Test GraphSage encoder initialization."""
        encoder = GraphSageEncoder(
            node_feature_dim=self.node_feature_dim,
            embedding_dim=self.embedding_dim,
            num_layers=self.num_layers
        )
        
        self.assertEqual(encoder.node_feature_dim, self.node_feature_dim)
        self.assertEqual(encoder.embedding_dim, self.embedding_dim)
        self.assertEqual(encoder.num_layers, self.num_layers)
        self.assertEqual(len(encoder.sage_layers), self.num_layers)
    
    def test_forward_pass(self):
        """Test forward pass through GraphSage encoder."""
        encoder = GraphSageEncoder(
            node_feature_dim=self.node_feature_dim,
            embedding_dim=self.embedding_dim,
            num_layers=self.num_layers
        )
        
        # Test forward pass
        node_embeddings, graph_embeddings = encoder(self.graphs)
        
        # Check output dimensions
        total_nodes = sum(len(g.nodes()) for g in self.graphs)
        self.assertEqual(node_embeddings.shape[0], total_nodes)
        self.assertEqual(node_embeddings.shape[1], self.embedding_dim)
        self.assertEqual(graph_embeddings.shape[0], len(self.graphs))
        self.assertEqual(graph_embeddings.shape[1], self.embedding_dim)


class TestGINEncoder(unittest.TestCase):
    """Test GIN encoder implementation."""
    
    def setUp(self):
        """Set up test parameters."""
        self.node_feature_dim = 5
        self.embedding_dim = 32
        self.num_layers = 3
        
        # Create test graphs
        self.graphs = [
            nx.erdos_renyi_graph(8, 0.4, seed=42),
            nx.barabasi_albert_graph(12, 3, seed=42)
        ]
    
    def test_encoder_initialization(self):
        """Test GIN encoder initialization."""
        encoder = GINEncoder(
            node_feature_dim=self.node_feature_dim,
            embedding_dim=self.embedding_dim,
            num_layers=self.num_layers,
            train_eps=True
        )
        
        self.assertEqual(encoder.node_feature_dim, self.node_feature_dim)
        self.assertEqual(encoder.embedding_dim, self.embedding_dim)
        self.assertEqual(len(encoder.gin_layers), self.num_layers)
    
    def test_forward_pass(self):
        """Test forward pass through GIN encoder."""
        encoder = GINEncoder(
            node_feature_dim=self.node_feature_dim,
            embedding_dim=self.embedding_dim,
            num_layers=self.num_layers
        )
        
        # Test forward pass
        node_embeddings, graph_embeddings = encoder(self.graphs)
        
        # Check output dimensions
        total_nodes = sum(len(g.nodes()) for g in self.graphs)
        self.assertEqual(node_embeddings.shape[0], total_nodes)
        self.assertEqual(node_embeddings.shape[1], self.embedding_dim)
        self.assertEqual(graph_embeddings.shape[0], len(self.graphs))
        self.assertEqual(graph_embeddings.shape[1], self.embedding_dim)
    
    def test_layer_representations(self):
        """Test getting layer-wise representations."""
        encoder = GINEncoder(
            node_feature_dim=self.node_feature_dim,
            embedding_dim=self.embedding_dim,
            num_layers=self.num_layers
        )
        
        layer_reprs = encoder.get_layer_representations(self.graphs)
        
        # Check number of layers
        self.assertEqual(len(layer_reprs), self.num_layers + 1)  # +1 for input


class TestS2VEncoder(unittest.TestCase):
    """Test Structure2Vec encoder implementation."""
    
    def setUp(self):
        """Set up test parameters."""
        self.node_feature_dim = 5
        self.embedding_dim = 32
        self.num_layers = 2  # Fewer layers for S2V
        
        # Create smaller test graphs for S2V
        self.graphs = [
            nx.erdos_renyi_graph(6, 0.5, seed=42),
            nx.barabasi_albert_graph(8, 2, seed=42)
        ]
    
    def test_encoder_initialization(self):
        """Test S2V encoder initialization."""
        encoder = S2VEncoder(
            node_feature_dim=self.node_feature_dim,
            embedding_dim=self.embedding_dim,
            num_layers=self.num_layers,
            max_iterations=3
        )
        
        self.assertEqual(encoder.node_feature_dim, self.node_feature_dim)
        self.assertEqual(encoder.embedding_dim, self.embedding_dim)
        self.assertEqual(encoder.max_iterations, 3)
        self.assertEqual(len(encoder.s2v_layers), self.num_layers)
    
    def test_forward_pass(self):
        """Test forward pass through S2V encoder."""
        encoder = S2VEncoder(
            node_feature_dim=self.node_feature_dim,
            embedding_dim=self.embedding_dim,
            num_layers=self.num_layers,
            max_iterations=3
        )
        
        # Test forward pass
        node_embeddings, graph_embeddings = encoder(self.graphs)
        
        # Check output dimensions
        total_nodes = sum(len(g.nodes()) for g in self.graphs)
        self.assertEqual(node_embeddings.shape[0], total_nodes)
        self.assertEqual(node_embeddings.shape[1], self.embedding_dim)
        self.assertEqual(graph_embeddings.shape[0], len(self.graphs))
        self.assertEqual(graph_embeddings.shape[1], self.embedding_dim)
    
    def test_convergence_info(self):
        """Test convergence information tracking."""
        encoder = S2VEncoder(
            node_feature_dim=self.node_feature_dim,
            embedding_dim=self.embedding_dim,
            num_layers=self.num_layers,
            max_iterations=5
        )
        
        convergence_info = encoder.get_convergence_info(self.graphs)
        
        # Check convergence info structure
        self.assertIn('iterations_per_layer', convergence_info)
        self.assertEqual(len(convergence_info['iterations_per_layer']), self.num_layers)


class TestEncoderFactory(unittest.TestCase):
    """Test encoder factory function."""
    
    def test_create_graphsage_encoder(self):
        """Test creating GraphSage encoder via factory."""
        encoder = create_graph_encoder(
            'graphsage', 
            node_feature_dim=5, 
            embedding_dim=32
        )
        self.assertIsInstance(encoder, GraphSageEncoder)
    
    def test_create_gin_encoder(self):
        """Test creating GIN encoder via factory."""
        encoder = create_graph_encoder(
            'gin', 
            node_feature_dim=5, 
            embedding_dim=32
        )
        self.assertIsInstance(encoder, GINEncoder)
    
    def test_create_s2v_encoder(self):
        """Test creating S2V encoder via factory."""
        encoder = create_graph_encoder(
            's2v', 
            node_feature_dim=5, 
            embedding_dim=32
        )
        self.assertIsInstance(encoder, S2VEncoder)
    
    def test_invalid_encoder_type(self):
        """Test error handling for invalid encoder type."""
        with self.assertRaises(ValueError):
            create_graph_encoder(
                'invalid_type', 
                node_feature_dim=5, 
                embedding_dim=32
            )


if __name__ == '__main__':
    unittest.main()