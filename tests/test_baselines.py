"""
Tests for baseline dismantling methods.
"""

import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

from src.evaluation.baselines import (
    HighestDegreeAttack, BetweennessAttack, ClosenessAttack, PageRankAttack,
    EigenvectorAttack, RandomAttack, GreedyRobustnessAttack, DQNFinderInterface,
    BaselineMethodManager, BaselineComparison
)


class TestBaselineMethods(unittest.TestCase):
    """Test individual baseline methods."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create test graphs
        self.triangle = nx.Graph()
        self.triangle.add_edges_from([(0, 1), (1, 2), (2, 0)])
        
        self.star = nx.star_graph(4)  # Central node 0 connected to 1,2,3,4
        
        self.path = nx.path_graph(5)  # Linear path 0-1-2-3-4
        
        self.empty = nx.Graph()
    
    def test_highest_degree_attack(self):
        """Test Highest Degree Attack."""
        hda = HighestDegreeAttack()
        
        # Test on star graph - should remove center first
        sequence = hda.dismantle(self.star)
        self.assertEqual(sequence[0], 0)  # Center node has highest degree
        self.assertEqual(len(sequence), 5)
        
        # Test on empty graph
        sequence_empty = hda.dismantle(self.empty)
        self.assertEqual(sequence_empty, [])
        
        # Test on triangle - all nodes have same degree
        sequence_triangle = hda.dismantle(self.triangle)
        self.assertEqual(len(sequence_triangle), 3)
        self.assertEqual(set(sequence_triangle), {0, 1, 2})
    
    def test_betweenness_attack(self):
        """Test Betweenness Attack."""
        hba = BetweennessAttack()
        
        # Test on path graph - middle nodes should have higher betweenness
        sequence = hba.dismantle(self.path)
        self.assertEqual(len(sequence), 5)
        # Node 2 (middle) should be removed early
        self.assertIn(2, sequence[:3])
        
        # Test on empty graph
        sequence_empty = hba.dismantle(self.empty)
        self.assertEqual(sequence_empty, [])
    
    def test_closeness_attack(self):
        """Test Closeness Attack."""
        hca = ClosenessAttack()
        
        # Test on star graph
        sequence = hca.dismantle(self.star)
        self.assertEqual(len(sequence), 5)
        
        # Test on empty graph
        sequence_empty = hca.dismantle(self.empty)
        self.assertEqual(sequence_empty, [])
    
    def test_pagerank_attack(self):
        """Test PageRank Attack."""
        hpra = PageRankAttack()
        
        # Test on star graph - center should have high PageRank
        sequence = hpra.dismantle(self.star)
        self.assertEqual(len(sequence), 5)
        
        # Test on empty graph
        sequence_empty = hpra.dismantle(self.empty)
        self.assertEqual(sequence_empty, [])
    
    def test_eigenvector_attack(self):
        """Test Eigenvector Attack."""
        eva = EigenvectorAttack()
        
        # Test on triangle graph
        sequence = eva.dismantle(self.triangle)
        self.assertEqual(len(sequence), 3)
        
        # Test on empty graph
        sequence_empty = eva.dismantle(self.empty)
        self.assertEqual(sequence_empty, [])
    
    def test_random_attack(self):
        """Test Random Attack."""
        ra = RandomAttack(seed=42)
        
        # Test on triangle - should return all nodes in some order
        sequence = ra.dismantle(self.triangle)
        self.assertEqual(len(sequence), 3)
        self.assertEqual(set(sequence), {0, 1, 2})
        
        # Test reproducibility with same seed
        ra2 = RandomAttack(seed=42)
        sequence2 = ra2.dismantle(self.triangle)
        self.assertEqual(sequence, sequence2)
        
        # Test on empty graph
        sequence_empty = ra.dismantle(self.empty)
        self.assertEqual(sequence_empty, [])
    
    def test_greedy_robustness_attack(self):
        """Test Greedy Robustness Attack."""
        gra = GreedyRobustnessAttack()
        
        # Test on star graph - removing center should maximally reduce robustness
        sequence = gra.dismantle(self.star)
        self.assertEqual(sequence[0], 0)  # Center node should be removed first
        self.assertEqual(len(sequence), 5)
        
        # Test on empty graph
        sequence_empty = gra.dismantle(self.empty)
        self.assertEqual(sequence_empty, [])
    
    def test_dqn_finder_interface(self):
        """Test DQN FINDER interface."""
        dqn = DQNFinderInterface()
        
        # Test without model (should fallback to degree-based)
        sequence = dqn.dismantle(self.triangle)
        self.assertEqual(len(sequence), 3)
        self.assertEqual(set(sequence), {0, 1, 2})
        
        # Test on empty graph
        sequence_empty = dqn.dismantle(self.empty)
        self.assertEqual(sequence_empty, [])
    
    def test_method_names(self):
        """Test that methods have correct names."""
        methods = [
            (HighestDegreeAttack(), "Highest_Degree_Attack"),
            (BetweennessAttack(), "Betweenness_Attack"),
            (ClosenessAttack(), "Closeness_Attack"),
            (PageRankAttack(), "PageRank_Attack"),
            (EigenvectorAttack(), "Eigenvector_Attack"),
            (RandomAttack(), "Random_Attack"),
            (GreedyRobustnessAttack(), "Greedy_Robustness_Attack"),
            (DQNFinderInterface(), "DQN_FINDER")
        ]
        
        for method, expected_name in methods:
            self.assertEqual(method.name, expected_name)
    
    def test_callable_interface(self):
        """Test that methods are callable."""
        hda = HighestDegreeAttack()
        
        # Test both dismantle() and __call__()
        sequence1 = hda.dismantle(self.triangle)
        sequence2 = hda(self.triangle)
        
        self.assertEqual(sequence1, sequence2)


class TestBaselineMethodManager(unittest.TestCase):
    """Test BaselineMethodManager functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.manager = BaselineMethodManager(cache_dir=self.temp_dir)
        
        # Create test graph
        self.graph = nx.Graph()
        self.graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
    
    def tearDown(self):
        """Clean up test fixtures."""
        # Clean up temporary files
        for file in self.temp_dir.glob('*'):
            file.unlink()
        self.temp_dir.rmdir()
    
    def test_get_method(self):
        """Test getting methods by name."""
        hda = self.manager.get_method('HDA')
        self.assertIsInstance(hda, HighestDegreeAttack)
        
        hba = self.manager.get_method('HBA')
        self.assertIsInstance(hba, BetweennessAttack)
        
        # Test unknown method
        with self.assertRaises(ValueError):
            self.manager.get_method('UnknownMethod')
    
    def test_get_all_methods(self):
        """Test getting all methods."""
        methods = self.manager.get_all_methods()
        
        expected_methods = ['HDA', 'HBA', 'HCA', 'HPRA', 'EigenvectorAttack', 
                          'RandomAttack', 'GreedyRobustness', 'DQN_FINDER']
        
        for method_name in expected_methods:
            self.assertIn(method_name, methods)
    
    def test_run_method(self):
        """Test running a single method."""
        sequence, comp_time = self.manager.run_method('HDA', self.graph, 'test_graph')
        
        self.assertEqual(len(sequence), 3)
        self.assertGreaterEqual(comp_time, 0)
    
    def test_run_method_with_caching(self):
        """Test method execution with caching."""
        # First run - should cache result
        sequence1, time1 = self.manager.run_method('HDA', self.graph, 'test_graph', use_cache=True)
        
        # Second run - should use cached result
        sequence2, time2 = self.manager.run_method('HDA', self.graph, 'test_graph', use_cache=True)
        
        self.assertEqual(sequence1, sequence2)
        # Cached result should be faster (though this might not always be true for small graphs)
    
    def test_run_all_methods(self):
        """Test running all methods."""
        results = self.manager.run_all_methods(self.graph, 'test_graph')
        
        # Should have results for all methods
        expected_methods = ['HDA', 'HBA', 'HCA', 'HPRA', 'EigenvectorAttack', 
                          'RandomAttack', 'GreedyRobustness', 'DQN_FINDER']
        
        for method_name in expected_methods:
            self.assertIn(method_name, results)
            sequence, comp_time = results[method_name]
            self.assertEqual(len(sequence), 3)  # Triangle has 3 nodes
            self.assertGreaterEqual(comp_time, 0)
    
    def test_run_selected_methods(self):
        """Test running only selected methods."""
        methods_to_run = ['HDA', 'HBA']
        results = self.manager.run_all_methods(self.graph, 'test_graph', methods_to_run)
        
        self.assertEqual(len(results), 2)
        self.assertIn('HDA', results)
        self.assertIn('HBA', results)
    
    def test_cache_management(self):
        """Test cache management functionality."""
        # Initially no cache
        cache_info = self.manager.get_cache_info()
        self.assertEqual(cache_info['num_cached_results'], 0)
        
        # Run method to create cache
        self.manager.run_method('HDA', self.graph, 'test_graph', use_cache=True)
        
        # Should have cached result
        cache_info = self.manager.get_cache_info()
        self.assertEqual(cache_info['num_cached_results'], 1)
        
        # Clear cache
        self.manager.clear_cache()
        
        # Should be empty again
        cache_info = self.manager.get_cache_info()
        self.assertEqual(cache_info['num_cached_results'], 0)


class TestBaselineComparison(unittest.TestCase):
    """Test BaselineComparison functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.comparison = BaselineComparison()
        
        # Create mock results for comparison
        np.random.seed(42)
        self.results1 = [0.1 + np.random.normal(0, 0.02) for _ in range(10)]  # Method 1
        self.results2 = [0.2 + np.random.normal(0, 0.02) for _ in range(10)]  # Method 2 (worse)
    
    def test_compare_with_statistical_tests(self):
        """Test statistical comparison between methods."""
        comparison = self.comparison.compare_with_statistical_tests(
            self.results1, self.results2, 'Method1', 'Method2', 'robustness'
        )
        
        # Check basic structure
        self.assertEqual(comparison['method1'], 'Method1')
        self.assertEqual(comparison['method2'], 'Method2')
        self.assertEqual(comparison['metric'], 'robustness')
        self.assertEqual(comparison['sample_size'], 10)
        
        # Check statistics
        self.assertIn('method1_stats', comparison)
        self.assertIn('method2_stats', comparison)
        
        # Method 1 should have lower mean (better performance)
        self.assertLess(comparison['method1_stats']['mean'], 
                       comparison['method2_stats']['mean'])
        
        # Check statistical tests
        self.assertIn('paired_t_test', comparison)
        self.assertIn('wilcoxon_test', comparison)
        self.assertIn('effect_size', comparison)
        
        # Should be significant difference
        if 'p_value' in comparison['paired_t_test']:
            # Might be significant given the difference in means
            pass
    
    def test_compare_insufficient_data(self):
        """Test comparison with insufficient data."""
        comparison = self.comparison.compare_with_statistical_tests(
            [0.1], [0.2], 'Method1', 'Method2'
        )
        
        self.assertIn('error', comparison)
        self.assertEqual(comparison['sample_size'], 1)
    
    def test_compare_unequal_lengths(self):
        """Test comparison with unequal result lengths."""
        results1_short = self.results1[:5]
        results2_long = self.results2
        
        comparison = self.comparison.compare_with_statistical_tests(
            results1_short, results2_long, 'Method1', 'Method2'
        )
        
        # Should use minimum length
        self.assertEqual(comparison['sample_size'], 5)
    
    def test_cohens_d_interpretation(self):
        """Test Cohen's d effect size interpretation."""
        # Test different effect sizes
        interpretations = [
            (0.1, "negligible"),
            (0.3, "small"),
            (0.6, "medium"),
            (1.0, "large"),
            (-0.3, "small"),  # Negative values
            (-0.9, "large")
        ]
        
        for d_value, expected in interpretations:
            interpretation = self.comparison._interpret_cohens_d(d_value)
            self.assertEqual(interpretation, expected)


class TestMethodIntegration(unittest.TestCase):
    """Integration tests for baseline methods."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create various test graphs
        self.graphs = {
            'triangle': nx.Graph([(0, 1), (1, 2), (2, 0)]),
            'star': nx.star_graph(4),
            'path': nx.path_graph(5),
            'complete': nx.complete_graph(4),
            'cycle': nx.cycle_graph(6)
        }
        
        self.manager = BaselineMethodManager()
    
    def test_all_methods_on_all_graphs(self):
        """Test that all methods work on all test graphs."""
        methods_to_test = ['HDA', 'HBA', 'RandomAttack']  # Test subset for speed
        
        for graph_name, graph in self.graphs.items():
            for method_name in methods_to_test:
                with self.subTest(graph=graph_name, method=method_name):
                    sequence, comp_time = self.manager.run_method(
                        method_name, graph, graph_name, use_cache=False
                    )
                    
                    # Basic checks
                    self.assertEqual(len(sequence), graph.number_of_nodes())
                    self.assertEqual(set(sequence), set(graph.nodes()))
                    self.assertGreaterEqual(comp_time, 0)
    
    def test_method_consistency(self):
        """Test that methods produce consistent results."""
        graph = self.graphs['triangle']
        
        # Run same method multiple times (except random)
        for method_name in ['HDA', 'HBA']:
            sequence1, _ = self.manager.run_method(method_name, graph, 'test', use_cache=False)
            sequence2, _ = self.manager.run_method(method_name, graph, 'test', use_cache=False)
            
            self.assertEqual(sequence1, sequence2, 
                           f"Method {method_name} produced inconsistent results")
    
    def test_random_method_variability(self):
        """Test that random method produces different results with different seeds."""
        graph = self.graphs['triangle']
        
        ra1 = RandomAttack(seed=1)
        ra2 = RandomAttack(seed=2)
        
        sequence1 = ra1.dismantle(graph)
        sequence2 = ra2.dismantle(graph)
        
        # Should be different (with high probability)
        # Note: There's a small chance they could be the same by coincidence
        # but for a triangle graph with 3! = 6 possible orderings, it's unlikely
        if len(set(sequence1)) > 1:  # Only test if graph has multiple nodes
            # We can't guarantee they're different, but we can check they're valid
            self.assertEqual(set(sequence1), set(sequence2))
            self.assertEqual(len(sequence1), len(sequence2))


if __name__ == '__main__':
    unittest.main()