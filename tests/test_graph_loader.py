"""
Tests for graph loading utilities.
"""

import json
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from src.evaluation.graph_loader import GraphLoader, GraphPreprocessor


class TestGraphLoader(unittest.TestCase):
    """Test GraphLoader functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.loader = GraphLoader(min_nodes=1, max_nodes=10000)  # Allow small test graphs
        self.temp_dir = Path(tempfile.mkdtemp())
    
    def tearDown(self):
        """Clean up test fixtures."""
        # Clean up temporary files
        for file in self.temp_dir.glob('*'):
            file.unlink()
        self.temp_dir.rmdir()
    
    def create_test_edgelist(self, filename: str, edges: list, delimiter: str = ' '):
        """Create a test edge list file."""
        file_path = self.temp_dir / filename
        with open(file_path, 'w') as f:
            for edge in edges:
                if len(edge) == 2:
                    f.write(f"{edge[0]}{delimiter}{edge[1]}\n")
                else:  # With weight
                    f.write(f"{edge[0]}{delimiter}{edge[1]}{delimiter}{edge[2]}\n")
        return file_path
    
    def create_test_gml(self, filename: str):
        """Create a test GML file."""
        file_path = self.temp_dir / filename
        graph = nx.karate_club_graph()
        nx.write_gml(graph, file_path)
        return file_path
    
    def create_test_json(self, filename: str, format_type: str = 'd3'):
        """Create a test JSON file."""
        file_path = self.temp_dir / filename
        
        if format_type == 'd3':
            data = {
                "nodes": [{"id": 0}, {"id": 1}, {"id": 2}],
                "links": [{"source": 0, "target": 1}, {"source": 1, "target": 2}]
            }
        elif format_type == 'adjacency_list':
            data = {
                "0": [1, 2],
                "1": [0, 2],
                "2": [0, 1]
            }
        
        with open(file_path, 'w') as f:
            json.dump(data, f)
        return file_path
    
    def test_load_edgelist_space_delimited(self):
        """Test loading space-delimited edge list."""
        edges = [(0, 1), (1, 2), (2, 3), (0, 3)]
        file_path = self.create_test_edgelist('test.txt', edges)
        
        graph, metadata = self.loader.load_graph(file_path)
        
        self.assertEqual(graph.number_of_nodes(), 4)
        self.assertEqual(graph.number_of_edges(), 4)
        self.assertEqual(metadata['loader'], 'edgelist')
        self.assertTrue(nx.is_connected(graph))
    
    def test_load_edgelist_tab_delimited(self):
        """Test loading tab-delimited edge list."""
        edges = [(0, 1), (1, 2), (2, 0)]
        file_path = self.create_test_edgelist('test.tsv', edges, delimiter='\t')
        
        graph, metadata = self.loader.load_graph(file_path)
        
        self.assertEqual(graph.number_of_nodes(), 3)
        self.assertEqual(graph.number_of_edges(), 3)
        self.assertEqual(metadata['delimiter'], '\t')
    
    def test_load_edgelist_with_weights(self):
        """Test loading edge list with weights."""
        edges = [(0, 1, 0.5), (1, 2, 1.0), (2, 0, 0.8)]
        file_path = self.create_test_edgelist('weighted.txt', edges)
        
        graph, metadata = self.loader.load_graph(file_path)
        
        self.assertEqual(graph.number_of_nodes(), 3)
        self.assertEqual(graph.number_of_edges(), 3)
        self.assertTrue(graph.has_edge(0, 1))
        self.assertEqual(graph[0][1].get('weight', None), 0.5)
    
    def test_load_gml(self):
        """Test loading GML format."""
        file_path = self.create_test_gml('karate.gml')
        
        graph, metadata = self.loader.load_graph(file_path)
        
        self.assertEqual(graph.number_of_nodes(), 34)  # Karate club graph
        self.assertEqual(metadata['loader'], 'gml')
        self.assertTrue(nx.is_connected(graph))
    
    def test_load_json_d3_format(self):
        """Test loading D3.js JSON format."""
        file_path = self.create_test_json('d3_graph.json', 'd3')
        
        graph, metadata = self.loader.load_graph(file_path)
        
        self.assertEqual(graph.number_of_nodes(), 3)
        self.assertEqual(graph.number_of_edges(), 2)
        self.assertEqual(metadata['json_format'], 'd3')
    
    def test_load_json_adjacency_list(self):
        """Test loading JSON adjacency list format."""
        file_path = self.create_test_json('adj_list.json', 'adjacency_list')
        
        graph, metadata = self.loader.load_graph(file_path)
        
        # The adjacency list creates edges in both directions, so we get 6 nodes total
        # (each edge creates nodes for both source and target)
        self.assertEqual(graph.number_of_nodes(), 3)
        self.assertEqual(graph.number_of_edges(), 3)
    
    def test_validation_small_graph(self):
        """Test validation of small graphs."""
        loader = GraphLoader(min_nodes=5)
        edges = [(0, 1), (1, 2)]
        file_path = self.create_test_edgelist('small.txt', edges)
        
        with self.assertRaises(ValueError):
            loader.load_graph(file_path)
    
    def test_validation_large_graph(self):
        """Test validation of large graphs."""
        loader = GraphLoader(max_nodes=5)
        # Create a graph with 10 nodes
        edges = [(i, i+1) for i in range(9)]
        file_path = self.create_test_edgelist('large.txt', edges)
        
        with self.assertRaises(ValueError):
            loader.load_graph(file_path)
    
    def test_preprocessing_disconnected_graph(self):
        """Test preprocessing of disconnected graphs."""
        # Create disconnected graph: two components
        edges = [(0, 1), (1, 2), (3, 4), (4, 5), (5, 6)]  # Component 1: 3 nodes, Component 2: 4 nodes
        file_path = self.create_test_edgelist('disconnected.txt', edges)
        
        graph, metadata = self.loader.load_graph(file_path)
        
        # Should extract largest connected component (4 nodes)
        self.assertEqual(graph.number_of_nodes(), 4)
        self.assertTrue(nx.is_connected(graph))
        self.assertIn('extracted_largest_cc_4_nodes', metadata['preprocessing']['operations_performed'])
    
    def test_preprocessing_self_loops(self):
        """Test preprocessing of graphs with self-loops."""
        edges = [(0, 1), (1, 2), (2, 2), (0, 0)]  # Self-loops on nodes 0 and 2
        file_path = self.create_test_edgelist('self_loops.txt', edges)
        
        graph, metadata = self.loader.load_graph(file_path)
        
        # Self-loops should be removed
        self.assertFalse(any(nx.selfloop_edges(graph)))
        self.assertIn('removed_2_self_loops', metadata['preprocessing']['operations_performed'])
    
    def test_preprocessing_node_relabeling(self):
        """Test node relabeling to consecutive integers."""
        edges = [(10, 20), (20, 30), (30, 10)]
        file_path = self.create_test_edgelist('non_consecutive.txt', edges)
        
        graph, metadata = self.loader.load_graph(file_path)
        
        # Nodes should be relabeled to 0, 1, 2
        expected_nodes = list(range(3))
        self.assertEqual(sorted(graph.nodes()), expected_nodes)
        self.assertIn('relabeled_nodes_consecutive', metadata['preprocessing']['operations_performed'])
    
    def test_load_multiple_graphs(self):
        """Test loading multiple graphs."""
        # Create multiple test files
        file1 = self.create_test_edgelist('graph1.txt', [(0, 1), (1, 2)])
        file2 = self.create_test_edgelist('graph2.txt', [(0, 1), (1, 2), (2, 0)])
        
        results = self.loader.load_multiple_graphs([file1, file2])
        
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][0].number_of_nodes(), 3)
        self.assertEqual(results[1][0].number_of_nodes(), 3)
    
    def test_unsupported_format(self):
        """Test handling of unsupported file formats."""
        file_path = self.temp_dir / 'test.xyz'
        file_path.write_text("0 1\n1 2\n")
        
        with self.assertRaises(ValueError):
            self.loader.load_graph(file_path)
    
    def test_nonexistent_file(self):
        """Test handling of nonexistent files."""
        with self.assertRaises(FileNotFoundError):
            self.loader.load_graph('nonexistent.txt')


class TestGraphPreprocessor(unittest.TestCase):
    """Test GraphPreprocessor functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.preprocessor = GraphPreprocessor()
    
    def test_extract_node_features(self):
        """Test node feature extraction."""
        # Create a simple graph
        graph = nx.Graph()
        graph.add_edges_from([(0, 1), (1, 2), (2, 0), (1, 3)])
        
        features = self.preprocessor.extract_node_features(graph)
        
        # Should have features for all nodes
        self.assertEqual(features.shape[0], 4)  # 4 nodes
        self.assertEqual(features.shape[1], 5)  # 5 features (degree, betweenness, closeness, eigenvector, clustering)
        
        # Check that features are reasonable
        self.assertTrue(torch.all(features >= 0))  # All features should be non-negative
        self.assertTrue(torch.all(torch.isfinite(features)))  # No NaN or inf values
    
    def test_extract_node_features_empty_graph(self):
        """Test node feature extraction on empty graph."""
        graph = nx.Graph()
        
        features = self.preprocessor.extract_node_features(graph)
        
        self.assertEqual(features.shape, (0, 0))
    
    def test_extract_graph_features(self):
        """Test graph-level feature extraction."""
        # Create a simple graph
        graph = nx.Graph()
        graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
        
        features = self.preprocessor.extract_graph_features(graph)
        
        # Should have 6 features
        self.assertEqual(features.shape[0], 6)
        
        # Check specific features
        self.assertEqual(features[0].item(), 3)  # num_nodes
        self.assertEqual(features[1].item(), 3)  # num_edges
        self.assertAlmostEqual(features[2].item(), 1.0, places=5)  # density (complete triangle)
        self.assertEqual(features[5].item(), 1.0)  # is_connected
    
    def test_extract_graph_features_empty_graph(self):
        """Test graph feature extraction on empty graph."""
        graph = nx.Graph()
        
        features = self.preprocessor.extract_graph_features(graph)
        
        self.assertEqual(features.shape[0], 6)
        self.assertEqual(features[0].item(), 0)  # num_nodes
        self.assertEqual(features[1].item(), 0)  # num_edges
    
    def test_validate_for_model_valid_graph(self):
        """Test model validation on valid graph."""
        # Create a properly formatted graph
        graph = nx.Graph()
        graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
        
        validation = self.preprocessor.validate_for_model(graph)
        
        self.assertTrue(validation['is_valid'])
        self.assertEqual(len(validation['errors']), 0)
        self.assertTrue(validation['requirements_met']['consecutive_node_labeling'])
        self.assertTrue(validation['requirements_met']['is_connected'])
        self.assertTrue(validation['requirements_met']['no_self_loops'])
        self.assertTrue(validation['requirements_met']['is_simple_undirected'])
    
    def test_validate_for_model_invalid_labeling(self):
        """Test model validation on graph with invalid node labeling."""
        # Create graph with non-consecutive node labels
        graph = nx.Graph()
        graph.add_edges_from([(1, 2), (2, 3), (3, 1)])
        
        validation = self.preprocessor.validate_for_model(graph)
        
        self.assertFalse(validation['is_valid'])
        self.assertIn("consecutive integers", validation['errors'][0])
        self.assertFalse(validation['requirements_met']['consecutive_node_labeling'])
    
    def test_validate_for_model_self_loops(self):
        """Test model validation on graph with self-loops."""
        # Create graph with self-loops
        graph = nx.Graph()
        graph.add_edges_from([(0, 1), (1, 2), (2, 2)])  # Self-loop on node 2
        
        validation = self.preprocessor.validate_for_model(graph)
        
        self.assertFalse(validation['is_valid'])
        self.assertIn("self-loops", validation['errors'][0])
        self.assertFalse(validation['requirements_met']['no_self_loops'])
    
    def test_validate_for_model_disconnected_graph(self):
        """Test model validation on disconnected graph."""
        # Create disconnected graph
        graph = nx.Graph()
        graph.add_edges_from([(0, 1), (2, 3)])  # Two separate components
        
        validation = self.preprocessor.validate_for_model(graph)
        
        # Should still be valid (disconnected is just a warning)
        self.assertTrue(validation['is_valid'])
        self.assertFalse(validation['requirements_met']['is_connected'])
        self.assertIn("not connected", validation['warnings'][0])


if __name__ == '__main__':
    unittest.main()