"""
Tests for the main RealNetworkEvaluator class.
"""

import json
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

from src.evaluation.evaluator import RealNetworkEvaluator


class TestRealNetworkEvaluator(unittest.TestCase):
    """Test RealNetworkEvaluator functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.evaluator = RealNetworkEvaluator(
            cache_dir=self.temp_dir / 'cache',
            output_dir=self.temp_dir / 'output',
            min_nodes=3,  # Allow small test graphs
            max_nodes=1000
        )
        
        # Create test graph files
        self.test_graphs = {}
        self.test_graph_paths = []
        
        # Triangle graph
        triangle = nx.Graph([(0, 1), (1, 2), (2, 0)])
        triangle_path = self.temp_dir / 'triangle.txt'
        nx.write_edgelist(triangle, triangle_path, data=False)
        self.test_graphs['triangle'] = triangle
        self.test_graph_paths.append(triangle_path)
        
        # Star graph
        star = nx.star_graph(4)
        star_path = self.temp_dir / 'star.txt'
        nx.write_edgelist(star, star_path, data=False)
        self.test_graphs['star'] = star
        self.test_graph_paths.append(star_path)
        
        # Path graph
        path = nx.path_graph(5)
        path_path = self.temp_dir / 'path.txt'
        nx.write_edgelist(path, path_path, data=False)
        self.test_graphs['path'] = path
        self.test_graph_paths.append(path_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        # Clean up temporary files
        for file in self.temp_dir.rglob('*'):
            if file.is_file():
                file.unlink()
        
        # Remove directories
        for dir_path in self.temp_dir.rglob('*'):
            if dir_path.is_dir():
                dir_path.rmdir()
        self.temp_dir.rmdir()
    
    def test_load_graphs(self):
        """Test graph loading functionality."""
        graph_names = ['triangle', 'star', 'path']
        
        loaded_graphs = self.evaluator.load_graphs(self.test_graph_paths, graph_names)
        
        self.assertEqual(len(loaded_graphs), 3)
        
        for name in graph_names:
            self.assertIn(name, loaded_graphs)
            graph, metadata = loaded_graphs[name]
            self.assertIsInstance(graph, nx.Graph)
            self.assertIsInstance(metadata, dict)
            self.assertGreater(graph.number_of_nodes(), 0)
    
    def test_evaluate_baseline_methods(self):
        """Test baseline method evaluation."""
        # Load graphs first
        self.evaluator.load_graphs(self.test_graph_paths, ['triangle', 'star', 'path'])
        
        # Evaluate subset of baseline methods for speed
        baseline_methods = ['HDA', 'RandomAttack']
        results = self.evaluator.evaluate_baseline_methods(
            baseline_methods=baseline_methods,
            use_cache=False
        )
        
        # Should have results for each method on each graph
        expected_results = len(baseline_methods) * len(self.test_graph_paths)
        self.assertEqual(len(results), expected_results)
        
        # Check result structure
        for result in results:
            self.assertIn(result.method_name, baseline_methods)
            self.assertIn(result.graph_name, ['triangle', 'star', 'path'])
            self.assertGreater(len(result.dismantling_sequence), 0)
            self.assertGreater(len(result.robustness_curve), 0)
            self.assertGreaterEqual(result.computational_time, 0)
    
    def test_evaluate_ppo_method(self):
        """Test PPO method evaluation."""
        # Load graphs first
        self.evaluator.load_graphs(self.test_graph_paths[:1], ['triangle'])
        
        # Mock PPO method
        def mock_ppo_method(graph, **kwargs):
            """Simple mock PPO method that removes nodes by degree."""
            nodes = list(graph.nodes())
            degrees = dict(graph.degree())
            return sorted(nodes, key=lambda n: degrees[n], reverse=True)
        
        results = self.evaluator.evaluate_ppo_method(
            ppo_method=mock_ppo_method,
            method_name="MockPPO",
            graphs_to_evaluate=['triangle']
        )
        
        self.assertEqual(len(results), 1)
        result = results[0]
        
        self.assertEqual(result.method_name, "MockPPO")
        self.assertEqual(result.graph_name, "triangle")
        self.assertEqual(len(result.dismantling_sequence), 3)  # Triangle has 3 nodes
    
    def test_compare_methods(self):
        """Test method comparison functionality."""
        # Load graphs and evaluate methods
        self.evaluator.load_graphs(self.test_graph_paths[:2], ['triangle', 'star'])
        
        baseline_results = self.evaluator.evaluate_baseline_methods(
            baseline_methods=['HDA', 'RandomAttack'],
            use_cache=False
        )
        
        # Compare methods
        comparison = self.evaluator.compare_methods(
            method_names=['HDA', 'RandomAttack']
        )
        
        self.assertIn('comparison_statistics', comparison)
        self.assertIn('statistical_tests', comparison)
        self.assertEqual(comparison['methods_compared'], ['HDA', 'RandomAttack'])
        
        # Check comparison statistics structure
        comp_stats = comparison['comparison_statistics']
        self.assertIn('methods', comp_stats)
        self.assertIn('metrics_comparison', comp_stats)
    
    def test_generate_visualizations(self):
        """Test visualization generation."""
        # Load graphs and evaluate methods
        self.evaluator.load_graphs(self.test_graph_paths[:1], ['triangle'])
        
        self.evaluator.evaluate_baseline_methods(
            baseline_methods=['HDA'],
            use_cache=False
        )
        
        # Generate visualizations (without saving to test faster)
        plots_info = self.evaluator.generate_visualizations(
            method_names=['HDA'],
            save_plots=False
        )
        
        # Should have generated some plots
        self.assertIn('robustness_curves', plots_info)
        self.assertIn('performance_final_robustness', plots_info)
    
    def test_export_results(self):
        """Test results export functionality."""
        # Load graphs and evaluate methods
        self.evaluator.load_graphs(self.test_graph_paths[:1], ['triangle'])
        
        self.evaluator.evaluate_baseline_methods(
            baseline_methods=['HDA'],
            use_cache=False
        )
        
        # Export results
        exported_files = self.evaluator.export_results(
            export_formats=['json', 'csv'],
            include_comparison=False  # Skip comparison for speed
        )
        
        self.assertIn('json', exported_files)
        self.assertIn('csv', exported_files)
        
        # Check that files exist and are not empty
        json_path = exported_files['json']
        csv_path = exported_files['csv']
        
        self.assertTrue(json_path.exists())
        self.assertTrue(csv_path.exists())
        self.assertGreater(json_path.stat().st_size, 0)
        self.assertGreater(csv_path.stat().st_size, 0)
        
        # Verify JSON content
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        self.assertIn('results', data)
        self.assertIn('summary', data)
        self.assertGreater(len(data['results']), 0)
    
    def test_run_complete_evaluation(self):
        """Test complete evaluation pipeline."""
        # Mock PPO method
        def mock_ppo_method(graph, **kwargs):
            """Simple mock PPO method."""
            return list(graph.nodes())
        
        # Run complete evaluation
        results = self.evaluator.run_complete_evaluation(
            graph_paths=self.test_graph_paths[:2],  # Use first 2 graphs for speed
            ppo_method=mock_ppo_method,
            baseline_methods=['HDA', 'RandomAttack'],
            graph_names=['triangle', 'star'],
            ppo_method_name="MockPPO",
            generate_plots=False,  # Skip plots for speed
            export_results=True
        )
        
        # Check result structure
        self.assertIn('summary', results)
        self.assertIn('loaded_graphs', results)
        self.assertIn('baseline_results', results)
        self.assertIn('ppo_results', results)
        self.assertIn('comparison_results', results)
        self.assertIn('exported_files', results)
        
        # Check summary
        summary = results['summary']
        self.assertEqual(summary['num_graphs_loaded'], 2)
        self.assertGreater(summary['num_baseline_results'], 0)
        self.assertGreater(summary['num_ppo_results'], 0)
        self.assertIn('MockPPO', summary['methods_evaluated'])
        self.assertIn('HDA', summary['methods_evaluated'])
    
    def test_get_evaluation_summary(self):
        """Test evaluation summary functionality."""
        # Initially no results
        summary = self.evaluator.get_evaluation_summary()
        self.assertEqual(summary['status'], 'no_results')
        
        # After loading and evaluating
        self.evaluator.load_graphs(self.test_graph_paths[:1], ['triangle'])
        self.evaluator.evaluate_baseline_methods(
            baseline_methods=['HDA'],
            use_cache=False
        )
        
        summary = self.evaluator.get_evaluation_summary()
        self.assertEqual(summary['status'], 'has_results')
        self.assertGreater(summary['num_results'], 0)
        self.assertIn('HDA', summary['methods'])
        self.assertIn('triangle', summary['graphs'])
    
    def test_clear_results(self):
        """Test clearing results."""
        # Load and evaluate
        self.evaluator.load_graphs(self.test_graph_paths[:1], ['triangle'])
        self.evaluator.evaluate_baseline_methods(
            baseline_methods=['HDA'],
            use_cache=False
        )
        
        # Should have results
        self.assertGreater(len(self.evaluator.evaluation_results), 0)
        self.assertGreater(len(self.evaluator.loaded_graphs), 0)
        
        # Clear results
        self.evaluator.clear_results()
        
        # Should be empty
        self.assertEqual(len(self.evaluator.evaluation_results), 0)
        self.assertEqual(len(self.evaluator.loaded_graphs), 0)
    
    def test_error_handling(self):
        """Test error handling in various scenarios."""
        # Test comparison without results
        with self.assertRaises(ValueError):
            self.evaluator.compare_methods()
        
        # Test visualization without results
        with self.assertRaises(ValueError):
            self.evaluator.generate_visualizations()
        
        # Test export without results
        with self.assertRaises(ValueError):
            self.evaluator.export_results()
        
        # Test evaluation on non-existent graph
        self.evaluator.load_graphs(self.test_graph_paths[:1], ['triangle'])
        
        results = self.evaluator.evaluate_baseline_methods(
            graphs_to_evaluate=['nonexistent_graph']
        )
        
        # Should return empty results for non-existent graph
        self.assertEqual(len(results), 0)
    
    def test_caching_functionality(self):
        """Test baseline method caching."""
        # Load graphs
        self.evaluator.load_graphs(self.test_graph_paths[:1], ['triangle'])
        
        # First evaluation - should cache results
        results1 = self.evaluator.evaluate_baseline_methods(
            baseline_methods=['HDA'],
            use_cache=True
        )
        
        # Check cache info
        cache_info = self.evaluator.baseline_manager.get_cache_info()
        self.assertTrue(cache_info['cache_enabled'])
        self.assertGreater(cache_info['num_cached_results'], 0)
        
        # Clear evaluation results but keep cache
        self.evaluator.evaluation_results.clear()
        
        # Second evaluation - should use cached results
        results2 = self.evaluator.evaluate_baseline_methods(
            baseline_methods=['HDA'],
            use_cache=True
        )
        
        # Results should be the same
        self.assertEqual(len(results1), len(results2))
        
        # Clear cache
        self.evaluator.clear_cache()
        
        cache_info = self.evaluator.baseline_manager.get_cache_info()
        self.assertEqual(cache_info['num_cached_results'], 0)


class TestEvaluatorIntegration(unittest.TestCase):
    """Integration tests for the evaluator with real-world scenarios."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.evaluator = RealNetworkEvaluator(
            output_dir=self.temp_dir / 'output',
            min_nodes=5,
            max_nodes=100
        )
        
        # Create a more realistic test graph (small-world network)
        self.test_graph = nx.watts_strogatz_graph(20, 4, 0.3, seed=42)
        self.graph_path = self.temp_dir / 'small_world.txt'
        nx.write_edgelist(self.test_graph, self.graph_path, data=False)
    
    def tearDown(self):
        """Clean up test fixtures."""
        # Clean up temporary files
        for file in self.temp_dir.rglob('*'):
            if file.is_file():
                file.unlink()
        
        # Remove directories
        for dir_path in self.temp_dir.rglob('*'):
            if dir_path.is_dir():
                dir_path.rmdir()
        self.temp_dir.rmdir()
    
    def test_realistic_evaluation_scenario(self):
        """Test a realistic evaluation scenario with multiple methods."""
        # Define a more sophisticated mock PPO method
        def advanced_mock_ppo(graph, **kwargs):
            """Mock PPO that combines degree and betweenness centrality."""
            current_graph = graph.copy()
            sequence = []
            
            while current_graph.number_of_nodes() > 0:
                # Calculate combined score (degree + normalized betweenness)
                degrees = dict(current_graph.degree())
                try:
                    betweenness = nx.betweenness_centrality(current_graph)
                except:
                    betweenness = {node: 0 for node in current_graph.nodes()}
                
                scores = {}
                for node in current_graph.nodes():
                    scores[node] = degrees[node] + betweenness[node] * 10
                
                # Select node with highest score
                best_node = max(scores, key=scores.get)
                sequence.append(best_node)
                current_graph.remove_node(best_node)
            
            return sequence
        
        # Run comprehensive evaluation
        results = self.evaluator.run_complete_evaluation(
            graph_paths=[self.graph_path],
            ppo_method=advanced_mock_ppo,
            baseline_methods=['HDA', 'HBA', 'RandomAttack'],
            graph_names=['small_world'],
            ppo_method_name="AdvancedPPO",
            generate_plots=True,
            export_results=True
        )
        
        # Verify comprehensive results
        summary = results['summary']
        self.assertEqual(summary['num_graphs_loaded'], 1)
        self.assertEqual(summary['num_ppo_results'], 1)
        self.assertEqual(summary['num_baseline_results'], 3)
        
        # Check that all methods were evaluated
        expected_methods = ['HDA', 'HBA', 'RandomAttack', 'AdvancedPPO']
        for method in expected_methods:
            self.assertIn(method, summary['methods_evaluated'])
        
        # Verify comparison results
        comparison = results['comparison_results']
        self.assertIn('comparison_statistics', comparison)
        self.assertIn('statistical_tests', comparison)
        
        # Verify exports
        exported_files = results['exported_files']
        self.assertIn('json', exported_files)
        self.assertIn('csv', exported_files)
        
        # Check that output files exist
        for file_path in exported_files.values():
            self.assertTrue(Path(file_path).exists())


if __name__ == '__main__':
    unittest.main()