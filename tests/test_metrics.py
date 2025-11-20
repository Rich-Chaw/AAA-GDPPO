"""
Tests for evaluation metrics and analysis tools.
"""

import json
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

from src.evaluation.metrics import (
    DismantlingResult, PerformanceMetrics, StatisticalAnalysis, 
    VisualizationTools, ResultsExporter
)


class TestDismantlingResult(unittest.TestCase):
    """Test DismantlingResult dataclass."""
    
    def test_to_dict_and_from_dict(self):
        """Test serialization and deserialization."""
        result = DismantlingResult(
            graph_name="test_graph",
            method_name="test_method",
            dismantling_sequence=[0, 1, 2],
            robustness_curve=[1.0, 0.5, 0.0],
            efficiency_metrics={"auc": 0.5},
            computational_time=1.5,
            final_robustness=0.0,
            nodes_removed=3,
            original_nodes=3,
            original_edges=3,
            metadata={"test": True}
        )
        
        # Convert to dict and back
        result_dict = result.to_dict()
        result_restored = DismantlingResult.from_dict(result_dict)
        
        self.assertEqual(result.graph_name, result_restored.graph_name)
        self.assertEqual(result.method_name, result_restored.method_name)
        self.assertEqual(result.dismantling_sequence, result_restored.dismantling_sequence)
        self.assertEqual(result.robustness_curve, result_restored.robustness_curve)


class TestPerformanceMetrics(unittest.TestCase):
    """Test PerformanceMetrics functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.metrics = PerformanceMetrics()
        
        # Create test graph (triangle)
        self.graph = nx.Graph()
        self.graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
    
    def test_calculate_robustness_curve(self):
        """Test robustness curve calculation."""
        dismantling_sequence = [0, 1, 2]
        
        robustness_curve = self.metrics.calculate_robustness_curve(
            self.graph, dismantling_sequence
        )
        
        # Should start at 1.0 (fully connected) and end at 0.0 (no nodes)
        self.assertEqual(len(robustness_curve), 4)  # Initial + 3 removals
        self.assertEqual(robustness_curve[0], 1.0)
        self.assertEqual(robustness_curve[-1], 0.0)
    
    def test_calculate_robustness_curve_empty_graph(self):
        """Test robustness curve on empty graph."""
        empty_graph = nx.Graph()
        robustness_curve = self.metrics.calculate_robustness_curve(empty_graph, [])
        
        self.assertEqual(robustness_curve, [0.0])
    
    def test_calculate_efficiency_metrics(self):
        """Test efficiency metrics calculation."""
        robustness_curve = [1.0, 0.67, 0.33, 0.0]
        dismantling_sequence = [0, 1, 2]
        
        efficiency_metrics = self.metrics.calculate_efficiency_metrics(
            robustness_curve, dismantling_sequence
        )
        
        # Check that all expected metrics are present
        expected_metrics = [
            'area_under_curve', 'fragmentation_point', 'efficiency_ratio',
            'robustness_drop_rate', 'nodes_to_fragment'
        ]
        
        for metric in expected_metrics:
            self.assertIn(metric, efficiency_metrics)
            self.assertIsInstance(efficiency_metrics[metric], (int, float))
    
    def test_evaluate_dismantling_method(self):
        """Test evaluation of a dismantling method."""
        def simple_dismantling_method(graph):
            """Simple method that removes nodes in order."""
            return list(graph.nodes())
        
        result = self.metrics.evaluate_dismantling_method(
            self.graph,
            simple_dismantling_method,
            "simple_method",
            "test_graph"
        )
        
        self.assertEqual(result.graph_name, "test_graph")
        self.assertEqual(result.method_name, "simple_method")
        self.assertEqual(len(result.dismantling_sequence), 3)
        self.assertEqual(len(result.robustness_curve), 4)
        self.assertGreaterEqual(result.computational_time, 0)  # Allow 0 for very fast operations
    
    def test_evaluate_dismantling_method_with_error(self):
        """Test evaluation when dismantling method fails."""
        def failing_method(graph):
            """Method that always fails."""
            raise ValueError("Test error")
        
        result = self.metrics.evaluate_dismantling_method(
            self.graph,
            failing_method,
            "failing_method",
            "test_graph"
        )
        
        self.assertEqual(result.dismantling_sequence, [])
        self.assertEqual(result.final_robustness, 1.0)
        self.assertIn('error', result.metadata)
    
    def test_compare_methods(self):
        """Test method comparison."""
        # Create mock results
        results = []
        for method in ['method1', 'method2']:
            for i in range(3):
                result = DismantlingResult(
                    graph_name=f"graph_{i}",
                    method_name=method,
                    dismantling_sequence=[0, 1, 2],
                    robustness_curve=[1.0, 0.5, 0.0],
                    efficiency_metrics={"area_under_curve": 0.5 + i * 0.1},
                    computational_time=1.0 + i * 0.1,
                    final_robustness=0.1 * i,
                    nodes_removed=3,
                    original_nodes=3,
                    original_edges=3,
                    metadata={}
                )
                results.append(result)
        
        comparison = self.metrics.compare_methods(results)
        
        self.assertEqual(len(comparison['methods']), 2)
        self.assertEqual(comparison['num_graphs'], 3)
        self.assertIn('metrics_comparison', comparison)
        
        # Check that statistics are calculated for each method
        for metric in ['final_robustness', 'computational_time']:
            self.assertIn(metric, comparison['metrics_comparison'])
            for method in ['method1', 'method2']:
                self.assertIn(method, comparison['metrics_comparison'][metric])
                stats = comparison['metrics_comparison'][metric][method]
                self.assertIn('mean', stats)
                self.assertIn('std', stats)
                self.assertIn('count', stats)


class TestStatisticalAnalysis(unittest.TestCase):
    """Test StatisticalAnalysis functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.analysis = StatisticalAnalysis()
        
        # Create mock results for two methods
        self.results1 = []
        self.results2 = []
        
        for i in range(10):
            # Method 1 results (slightly better performance)
            result1 = DismantlingResult(
                graph_name=f"graph_{i}",
                method_name="method1",
                dismantling_sequence=[0, 1, 2],
                robustness_curve=[1.0, 0.5, 0.0],
                efficiency_metrics={"area_under_curve": 0.4 + np.random.normal(0, 0.05)},
                computational_time=1.0 + np.random.normal(0, 0.1),
                final_robustness=0.1 + np.random.normal(0, 0.02),
                nodes_removed=3,
                original_nodes=3,
                original_edges=3,
                metadata={}
            )
            self.results1.append(result1)
            
            # Method 2 results (slightly worse performance)
            result2 = DismantlingResult(
                graph_name=f"graph_{i}",
                method_name="method2",
                dismantling_sequence=[0, 1, 2],
                robustness_curve=[1.0, 0.5, 0.0],
                efficiency_metrics={"area_under_curve": 0.6 + np.random.normal(0, 0.05)},
                computational_time=1.2 + np.random.normal(0, 0.1),
                final_robustness=0.2 + np.random.normal(0, 0.02),
                nodes_removed=3,
                original_nodes=3,
                original_edges=3,
                metadata={}
            )
            self.results2.append(result2)
    
    def test_paired_t_test(self):
        """Test paired t-test."""
        test_result = self.analysis.paired_t_test(
            self.results1, self.results2, 'final_robustness'
        )
        
        self.assertEqual(test_result['test'], 'paired_t_test')
        self.assertEqual(test_result['metric'], 'final_robustness')
        self.assertIn('statistic', test_result)
        self.assertIn('p_value', test_result)
        self.assertIn('significant', test_result)
        self.assertIn('effect_size', test_result)
        self.assertEqual(test_result['sample_size'], 10)
    
    def test_paired_t_test_insufficient_data(self):
        """Test paired t-test with insufficient data."""
        test_result = self.analysis.paired_t_test(
            self.results1[:1], self.results2[:1], 'final_robustness'
        )
        
        self.assertIn('error', test_result)
        self.assertEqual(test_result['sample_size'], 1)
    
    def test_wilcoxon_signed_rank_test(self):
        """Test Wilcoxon signed-rank test."""
        test_result = self.analysis.wilcoxon_signed_rank_test(
            self.results1, self.results2, 'final_robustness'
        )
        
        self.assertEqual(test_result['test'], 'wilcoxon_signed_rank')
        self.assertEqual(test_result['metric'], 'final_robustness')
        self.assertIn('statistic', test_result)
        self.assertIn('p_value', test_result)
        self.assertIn('significant', test_result)
        self.assertEqual(test_result['sample_size'], 10)
    
    def test_wilcoxon_insufficient_data(self):
        """Test Wilcoxon test with insufficient data."""
        test_result = self.analysis.wilcoxon_signed_rank_test(
            self.results1[:3], self.results2[:3], 'final_robustness'
        )
        
        self.assertIn('error', test_result)
        self.assertEqual(test_result['sample_size'], 3)
    
    def test_multiple_comparison_correction(self):
        """Test multiple comparison correction."""
        p_values = [0.01, 0.02, 0.03, 0.04, 0.05]
        
        # Bonferroni correction
        corrected_bonferroni = self.analysis.multiple_comparison_correction(
            p_values, 'bonferroni'
        )
        self.assertEqual(len(corrected_bonferroni), len(p_values))
        self.assertGreater(corrected_bonferroni[0], p_values[0])
        
        # Holm correction
        corrected_holm = self.analysis.multiple_comparison_correction(
            p_values, 'holm'
        )
        self.assertEqual(len(corrected_holm), len(p_values))
        
        # FDR correction
        corrected_fdr = self.analysis.multiple_comparison_correction(
            p_values, 'fdr_bh'
        )
        self.assertEqual(len(corrected_fdr), len(p_values))
    
    def test_unknown_correction_method(self):
        """Test unknown correction method."""
        with self.assertRaises(ValueError):
            self.analysis.multiple_comparison_correction([0.01, 0.02], 'unknown')


class TestVisualizationTools(unittest.TestCase):
    """Test VisualizationTools functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.viz = VisualizationTools()
        
        # Create mock results
        self.results = []
        for method in ['method1', 'method2']:
            for i in range(2):
                result = DismantlingResult(
                    graph_name=f"graph_{i}",
                    method_name=method,
                    dismantling_sequence=[0, 1, 2],
                    robustness_curve=[1.0, 0.7, 0.3, 0.0],
                    efficiency_metrics={"area_under_curve": 0.5},
                    computational_time=1.0,
                    final_robustness=0.0,
                    nodes_removed=3,
                    original_nodes=3,
                    original_edges=3,
                    metadata={}
                )
                self.results.append(result)
    
    def test_plot_robustness_curves(self):
        """Test robustness curves plotting."""
        fig = self.viz.plot_robustness_curves(self.results)
        
        self.assertIsNotNone(fig)
        # Check that the figure has the expected number of lines
        ax = fig.get_axes()[0]
        self.assertGreater(len(ax.lines), 0)
    
    def test_plot_performance_comparison(self):
        """Test performance comparison plotting."""
        fig = self.viz.plot_performance_comparison(self.results, 'final_robustness')
        
        self.assertIsNotNone(fig)
        ax = fig.get_axes()[0]
        self.assertEqual(ax.get_xlabel(), 'Method')
    
    def test_plot_dismantling_sequence_evolution(self):
        """Test dismantling sequence evolution plotting."""
        # Create a test graph
        graph = nx.Graph()
        graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
        
        fig = self.viz.plot_dismantling_sequence_evolution(graph, self.results[0])
        
        self.assertIsNotNone(fig)
        # Should have 4 subplots (2x2)
        self.assertEqual(len(fig.get_axes()), 4)


class TestResultsExporter(unittest.TestCase):
    """Test ResultsExporter functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.exporter = ResultsExporter()
        self.temp_dir = Path(tempfile.mkdtemp())
        
        # Create mock results
        self.results = []
        for i in range(3):
            result = DismantlingResult(
                graph_name=f"graph_{i}",
                method_name="test_method",
                dismantling_sequence=[0, 1, 2],
                robustness_curve=[1.0, 0.5, 0.0],
                efficiency_metrics={"area_under_curve": 0.5},
                computational_time=1.0,
                final_robustness=0.0,
                nodes_removed=3,
                original_nodes=3,
                original_edges=3,
                metadata={}
            )
            self.results.append(result)
    
    def tearDown(self):
        """Clean up test fixtures."""
        # Clean up temporary files
        for file in self.temp_dir.glob('*'):
            if file.is_file():
                file.unlink()
        self.temp_dir.rmdir()
    
    def test_export_results_to_json(self):
        """Test JSON export."""
        json_path = self.temp_dir / 'results.json'
        
        self.exporter.export_results_to_json(self.results, json_path)
        
        self.assertTrue(json_path.exists())
        
        # Load and verify content
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        self.assertEqual(len(data['results']), 3)
        self.assertEqual(data['summary']['num_results'], 3)
        self.assertIn('test_method', data['summary']['methods'])
    
    def test_export_results_to_csv(self):
        """Test CSV export."""
        csv_path = self.temp_dir / 'results.csv'
        
        self.exporter.export_results_to_csv(self.results, csv_path)
        
        self.assertTrue(csv_path.exists())
        
        # Verify file is not empty
        self.assertGreater(csv_path.stat().st_size, 0)
    
    def test_generate_performance_report(self):
        """Test performance report generation."""
        comparison_stats = {
            'methods': ['test_method'],
            'num_graphs': 3,
            'metrics_comparison': {
                'final_robustness': {
                    'test_method': {
                        'mean': 0.0,
                        'std': 0.0,
                        'min': 0.0,
                        'max': 0.0,
                        'median': 0.0,
                        'count': 3
                    }
                }
            }
        }
        
        statistical_tests = [
            {
                'test': 'paired_t_test',
                'metric': 'final_robustness',
                'statistic': 1.0,
                'p_value': 0.05,
                'significant': True,
                'effect_size': 0.5,
                'sample_size': 10
            }
        ]
        
        report_path = self.exporter.generate_performance_report(
            self.results, comparison_stats, statistical_tests, self.temp_dir
        )
        
        self.assertTrue(report_path.exists())
        self.assertEqual(report_path.name, 'performance_report.md')
        
        # Verify report content
        content = report_path.read_text()
        self.assertIn('# Network Dismantling Performance Report', content)
        self.assertIn('## Summary', content)
        self.assertIn('## Method Comparison', content)
        self.assertIn('## Statistical Tests', content)


if __name__ == '__main__':
    unittest.main()