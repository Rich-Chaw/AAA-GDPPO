"""
Tests for graph generation utilities.
"""

import unittest
import networkx as nx
import numpy as np
from src.utils.graph_generator import (
    GraphGenerator,
    GraphGenerationConfig,
    GraphMetrics,
    GraphValidator,
    BarabasiAlbertGenerator,
    ErdosRenyiGenerator,
    PowerLawGenerator,
    SmallWorldGenerator
)


class TestGraphMetrics(unittest.TestCase):
    """Test GraphMetrics calculation."""
    
    def test_metrics_from_connected_graph(self):
        """Test metrics calculation for connected graph."""
        # Create a simple connected graph
        graph = nx.cycle_graph(5)
        graph.add_edge(0, 2)  # Add extra edge
        
        metrics = GraphMetrics.from_graph(graph)
        
        self.assertEqual(metrics.num_nodes, 5)
        self.assertEqual(metrics.num_edges, 6)
        self.assertEqual(metrics.num_components, 1)
        self.assertEqual(metrics.largest_component_size, 5)
        self.assertTrue(metrics.is_connected)
        self.assertAlmostEqual(metrics.average_degree, 2.4)
        self.assertGreater(metrics.clustering_coefficient, 0)
        self.assertIsNotNone(metrics.diameter)
    
    def test_metrics_from_disconnected_graph(self):
        """Test metrics calculation for disconnected graph."""
        # Create disconnected graph
        graph = nx.Graph()
        graph.add_edges_from([(0, 1), (0, 2), (3, 4)])
        
        metrics = GraphMetrics.from_graph(graph)
        
        self.assertEqual(metrics.num_nodes, 5)
        self.assertEqual(metrics.num_edges, 3)
        self.assertEqual(metrics.num_components, 2)
        self.assertEqual(metrics.largest_component_size, 3)
        self.assertFalse(metrics.is_connected)
        self.assertIsNone(metrics.diameter)


class TestGraphValidator(unittest.TestCase):
    """Test GraphValidator functionality."""
    
    def setUp(self):
        self.config = GraphGenerationConfig(
            min_nodes=10,
            max_nodes=50,
            min_edges=5,
            max_edges=100,
            max_components=1
        )
        self.validator = GraphValidator(self.config)
    
    def test_valid_graph(self):
        """Test validation of valid graph."""
        graph = nx.cycle_graph(20)
        is_valid, errors = self.validator.validate(graph)
        
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)
    
    def test_too_few_nodes(self):
        """Test validation fails for too few nodes."""
        graph = nx.cycle_graph(5)
        is_valid, errors = self.validator.validate(graph)
        
        self.assertFalse(is_valid)
        self.assertTrue(any("Too few nodes" in error for error in errors))
    
    def test_disconnected_graph(self):
        """Test validation fails for disconnected graph."""
        graph = nx.Graph()
        graph.add_edges_from([(0, 1), (2, 3), (4, 5)])
        is_valid, errors = self.validator.validate(graph)
        
        self.assertFalse(is_valid)
        self.assertTrue(any("components" in error for error in errors))
    
    def test_repair_graph(self):
        """Test graph repair functionality."""
        # Create graph with issues
        graph = nx.Graph()
        graph.add_edges_from([(0, 1), (0, 0), (2, 3)])  # Self-loop and disconnected
        graph.add_node(4)  # Isolated node
        
        repaired = self.validator.repair_graph(graph)
        
        # Check repairs
        self.assertEqual(nx.number_of_selfloops(repaired), 0)
        self.assertEqual(len(list(nx.isolates(repaired))), 0)
        self.assertEqual(list(repaired.nodes()), list(range(repaired.number_of_nodes())))


class TestSpecificGenerators(unittest.TestCase):
    """Test individual graph generators."""
    
    def setUp(self):
        self.config = GraphGenerationConfig()
    
    def test_barabasi_albert_generator(self):
        """Test Barabási-Albert generator."""
        generator = BarabasiAlbertGenerator()
        
        # Test parameter sampling
        params = generator.sample_parameters(50, self.config)
        self.assertIn('m', params)
        self.assertGreaterEqual(params['m'], self.config.ba_m_min)
        self.assertLessEqual(params['m'], self.config.ba_m_max)
        
        # Test graph generation
        graph = generator.generate(30, m=3)
        self.assertEqual(graph.number_of_nodes(), 30)
        self.assertTrue(nx.is_connected(graph))
        self.assertGreaterEqual(graph.number_of_edges(), 29)  # At least n-1 edges
    
    def test_erdos_renyi_generator(self):
        """Test Erdős-Rényi generator."""
        generator = ErdosRenyiGenerator()
        
        # Test parameter sampling
        params = generator.sample_parameters(50, self.config)
        self.assertIn('p', params)
        self.assertGreaterEqual(params['p'], self.config.er_p_min)
        self.assertLessEqual(params['p'], self.config.er_p_max)
        
        # Test graph generation
        graph = generator.generate(30, p=0.1)
        self.assertEqual(graph.number_of_nodes(), 30)
        self.assertTrue(nx.is_connected(graph))
    
    def test_power_law_generator(self):
        """Test Power-Law generator."""
        generator = PowerLawGenerator()
        
        # Test parameter sampling
        params = generator.sample_parameters(50, self.config)
        self.assertIn('gamma', params)
        self.assertGreaterEqual(params['gamma'], self.config.pl_gamma_min)
        self.assertLessEqual(params['gamma'], self.config.pl_gamma_max)
        
        # Test graph generation
        graph = generator.generate(30, gamma=2.5)
        self.assertEqual(graph.number_of_nodes(), 30)
        self.assertTrue(nx.is_connected(graph))
    
    def test_small_world_generator(self):
        """Test Small-World generator."""
        generator = SmallWorldGenerator()
        
        # Test parameter sampling
        params = generator.sample_parameters(50, self.config)
        self.assertIn('k', params)
        self.assertIn('p', params)
        self.assertGreaterEqual(params['k'], self.config.sw_k_min)
        self.assertGreaterEqual(params['p'], self.config.sw_p_min)
        
        # Test graph generation
        graph = generator.generate(30, k=6, p=0.2)
        self.assertEqual(graph.number_of_nodes(), 30)
        self.assertTrue(nx.is_connected(graph))


class TestGraphGenerator(unittest.TestCase):
    """Test main GraphGenerator class."""
    
    def setUp(self):
        self.config = GraphGenerationConfig(min_nodes=20, max_nodes=40)
        self.generator = GraphGenerator(self.config, seed=42)
    
    def test_single_graph_generation(self):
        """Test single graph generation."""
        graph, metrics = self.generator.generate_single(graph_type='barabasi_albert', num_nodes=25)
        
        self.assertEqual(graph.number_of_nodes(), 25)
        self.assertTrue(nx.is_connected(graph))
        self.assertEqual(metrics.num_nodes, 25)
        self.assertTrue(metrics.is_connected)
    
    def test_random_graph_type_selection(self):
        """Test random graph type selection."""
        graph, metrics = self.generator.generate_single()
        
        self.assertGreaterEqual(graph.number_of_nodes(), self.config.min_nodes)
        self.assertLessEqual(graph.number_of_nodes(), self.config.max_nodes)
        self.assertTrue(nx.is_connected(graph))
    
    def test_batch_generation(self):
        """Test batch graph generation."""
        batch_size = 5
        graphs = self.generator.generate_batch(batch_size)
        
        self.assertEqual(len(graphs), batch_size)
        
        for graph, metrics in graphs:
            self.assertGreaterEqual(graph.number_of_nodes(), self.config.min_nodes)
            self.assertLessEqual(graph.number_of_nodes(), self.config.max_nodes)
            self.assertTrue(nx.is_connected(graph))
            self.assertEqual(metrics.num_nodes, graph.number_of_nodes())
    
    def test_batch_with_specific_types(self):
        """Test batch generation with specific graph types."""
        graphs = self.generator.generate_batch(3, graph_types=['barabasi_albert', 'erdos_renyi'])
        
        self.assertEqual(len(graphs), 3)
        for graph, metrics in graphs:
            self.assertTrue(nx.is_connected(graph))
    
    def test_batch_with_node_range(self):
        """Test batch generation with specific node range."""
        node_range = (15, 25)
        graphs = self.generator.generate_batch(3, node_range=node_range)
        
        for graph, metrics in graphs:
            self.assertGreaterEqual(graph.number_of_nodes(), node_range[0])
            self.assertLessEqual(graph.number_of_nodes(), node_range[1])
    
    def test_statistics_calculation(self):
        """Test statistics calculation for graph batch."""
        graphs = self.generator.generate_batch(10)
        stats = self.generator.get_statistics(graphs)
        
        self.assertIn('count', stats)
        self.assertIn('nodes', stats)
        self.assertIn('edges', stats)
        self.assertIn('density', stats)
        self.assertIn('clustering', stats)
        self.assertIn('connected_fraction', stats)
        
        self.assertEqual(stats['count'], 10)
        self.assertEqual(stats['connected_fraction'], 1.0)  # All should be connected
    
    def test_reproducibility_with_seed(self):
        """Test reproducible generation with seed."""
        ba_gen1 = BarabasiAlbertGenerator()
        ba_gen2 = BarabasiAlbertGenerator()
        
        # Test with fixed parameters to ensure reproducibility
        ba_graph1 = ba_gen1.generate(100, m=3, seed=123)
        ba_graph2 = ba_gen2.generate(100, m=3, seed=123)
        
        # Graphs should have same structure (same edges)
        self.assertEqual(ba_graph1.number_of_nodes(), ba_graph2.number_of_nodes())
        self.assertEqual(ba_graph1.number_of_edges(), ba_graph2.number_of_edges())
        # Convert to edge sets for exact comparison
        edges1 = set(ba_graph1.edges())
        edges2 = set(ba_graph2.edges())
        self.assertEqual(edges1, edges2)

        # for ba graph, graph with sanme m should have same number of nodes
        ba_graph3 = ba_gen2.generate(100, m=3, seed=321)
        self.assertEqual(ba_graph2.number_of_edges(), ba_graph3.number_of_edges())
        # however, their edges are different
        edges2 = set(ba_graph2.edges())
        edges3 = set(ba_graph3.edges())
        self.assertNotEqual(edges2, edges3)
        
        # Test with Erdős-Rényi which has more randomness
        er_gen = ErdosRenyiGenerator()
        er_graph1 = er_gen.generate(30, p=0.1, seed=123)
        er_graph2 = er_gen.generate(30, p=0.1, seed=123)
        self.assertEqual(er_graph1.number_of_edges(), er_graph2.number_of_edges())


        # Test the general GraphGenerator
        generator1 = GraphGenerator(seed=111)
        generator2 = GraphGenerator(seed=222)
        graph1,_ = generator1.generate_single("barabasi_albert",num_nodes=100,m=3)
        graph2,_ = generator1.generate_single("barabasi_albert",num_nodes=100,m=3)
        graph3,_ = generator2.generate_single("barabasi_albert",num_nodes=100,m=3)
        edges1 = set(graph1.edges())
        edges2 = set(graph2.edges())
        edges3 = set(graph3.edges())
        self.assertEqual(edges1, edges2)
        self.assertNotEqual(edges2, edges3)


class TestGraphGenerationConfig(unittest.TestCase):
    """Test GraphGenerationConfig functionality."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = GraphGenerationConfig()
        
        self.assertEqual(config.min_nodes, 30)
        self.assertEqual(config.max_nodes, 120)
        self.assertIsNotNone(config.graph_type_weights)
        self.assertEqual(len(config.graph_type_weights), 4)
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = GraphGenerationConfig(
            min_nodes=50,
            max_nodes=200,
            graph_type_weights={'barabasi_albert': 1.0}
        )
        
        self.assertEqual(config.min_nodes, 50)
        self.assertEqual(config.max_nodes, 200)
        self.assertEqual(len(config.graph_type_weights), 1)


if __name__ == '__main__':
    unittest.main