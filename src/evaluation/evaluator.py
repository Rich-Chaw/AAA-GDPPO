"""
Real network evaluation pipeline for PPO-based network dismantling.

This module provides the main RealNetworkEvaluator class that orchestrates
the complete evaluation pipeline including graph loading, baseline comparison,
and comprehensive performance analysis.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union, Callable

import networkx as nx
import numpy as np
import pandas as pd

from .graph_loader import GraphLoader, GraphPreprocessor
from .metrics import PerformanceMetrics, StatisticalAnalysis, VisualizationTools, ResultsExporter, DismantlingResult
from .baselines import BaselineMethodManager, BaselineComparison

logger = logging.getLogger(__name__)


class RealNetworkEvaluator:
    """
    Comprehensive real network evaluation pipeline.
    
    This class orchestrates the complete evaluation process including:
    - Loading real-world networks from various formats
    - Running baseline methods and PPO models
    - Computing comprehensive performance metrics
    - Statistical analysis and comparison
    - Visualization and reporting
    """
    
    def __init__(self,
                 cache_dir: Optional[Path] = None,
                 output_dir: Optional[Path] = None,
                 min_nodes: int = 10,
                 max_nodes: int = 10000):
        """
        Initialize RealNetworkEvaluator.
        
        Args:
            cache_dir: Directory for caching baseline results
            output_dir: Directory for saving outputs
            min_nodes: Minimum number of nodes for valid graphs
            max_nodes: Maximum number of nodes for valid graphs
        """
        self.cache_dir = cache_dir
        self.output_dir = output_dir or Path("evaluation_results")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.graph_loader = GraphLoader(
            validate_on_load=True,
            preprocess_on_load=True,
            min_nodes=min_nodes,
            max_nodes=max_nodes
        )
        self.graph_preprocessor = GraphPreprocessor()
        self.performance_metrics = PerformanceMetrics()
        self.statistical_analysis = StatisticalAnalysis()
        self.visualization_tools = VisualizationTools()
        self.results_exporter = ResultsExporter()
        self.baseline_manager = BaselineMethodManager(cache_dir=cache_dir)
        self.baseline_comparison = BaselineComparison()
        
        # Storage for results
        self.evaluation_results: List[DismantlingResult] = []
        self.loaded_graphs: Dict[str, Tuple[nx.Graph, Dict[str, Any]]] = {}
    
    def load_graphs(self, 
                   graph_paths: List[Union[str, Path]],
                   graph_names: Optional[List[str]] = None) -> Dict[str, Tuple[nx.Graph, Dict[str, Any]]]:
        """
        Load multiple graphs from file paths.
        
        Args:
            graph_paths: List of paths to graph files
            graph_names: Optional list of names for the graphs
            
        Returns:
            Dictionary mapping graph names to (graph, metadata) tuples
        """
        if graph_names is None:
            graph_names = [Path(p).stem for p in graph_paths]
        
        if len(graph_names) != len(graph_paths):
            raise ValueError("Number of graph names must match number of graph paths")
        
        loaded_graphs = {}
        
        for graph_path, graph_name in zip(graph_paths, graph_names):
            try:
                logger.info(f"Loading graph {graph_name} from {graph_path}")
                graph, metadata = self.graph_loader.load_graph(graph_path)
                loaded_graphs[graph_name] = (graph, metadata)
                
            except Exception as e:
                logger.error(f"Failed to load graph {graph_name}: {e}")
        
        self.loaded_graphs.update(loaded_graphs)
        logger.info(f"Successfully loaded {len(loaded_graphs)} graphs")
        
        return loaded_graphs
    
    def evaluate_ppo_method(self,
                           ppo_method: Callable,
                           method_name: str = "PPO",
                           graphs_to_evaluate: Optional[List[str]] = None,
                           **method_kwargs) -> List[DismantlingResult]:
        """
        Evaluate PPO method on loaded graphs.
        
        Args:
            ppo_method: PPO dismantling method (callable that takes graph and returns sequence)
            method_name: Name for the PPO method
            graphs_to_evaluate: List of graph names to evaluate (None for all)
            **method_kwargs: Additional arguments for the PPO method
            
        Returns:
            List of DismantlingResult objects
        """
        if graphs_to_evaluate is None:
            graphs_to_evaluate = list(self.loaded_graphs.keys())
        
        ppo_results = []
        
        for graph_name in graphs_to_evaluate:
            if graph_name not in self.loaded_graphs:
                logger.warning(f"Graph {graph_name} not found in loaded graphs")
                continue
            
            graph, metadata = self.loaded_graphs[graph_name]
            
            logger.info(f"Evaluating {method_name} on {graph_name}")
            
            result = self.performance_metrics.evaluate_dismantling_method(
                graph=graph,
                dismantling_method=ppo_method,
                method_name=method_name,
                graph_name=graph_name,
                **method_kwargs
            )
            
            # Add graph metadata to result
            result.metadata.update({
                'graph_metadata': metadata,
                'evaluation_type': 'ppo_method'
            })
            
            ppo_results.append(result)
        
        self.evaluation_results.extend(ppo_results)
        return ppo_results
    
    def evaluate_baseline_methods(self,
                                 baseline_methods: Optional[List[str]] = None,
                                 graphs_to_evaluate: Optional[List[str]] = None,
                                 use_cache: bool = True) -> List[DismantlingResult]:
        """
        Evaluate baseline methods on loaded graphs.
        
        Args:
            baseline_methods: List of baseline method names (None for all)
            graphs_to_evaluate: List of graph names to evaluate (None for all)
            use_cache: Whether to use cached baseline results
            
        Returns:
            List of DismantlingResult objects
        """
        if graphs_to_evaluate is None:
            graphs_to_evaluate = list(self.loaded_graphs.keys())
        
        if baseline_methods is None:
            baseline_methods = list(self.baseline_manager.get_all_methods().keys())
        
        baseline_results = []
        
        for graph_name in graphs_to_evaluate:
            if graph_name not in self.loaded_graphs:
                logger.warning(f"Graph {graph_name} not found in loaded graphs")
                continue
            
            graph, metadata = self.loaded_graphs[graph_name]
            
            logger.info(f"Evaluating baseline methods on {graph_name}")
            
            # Run baseline methods
            method_results = self.baseline_manager.run_all_methods(
                graph=graph,
                graph_name=graph_name,
                methods_to_run=baseline_methods,
                use_cache=use_cache
            )
            
            # Convert to DismantlingResult objects
            for method_name, (sequence, comp_time) in method_results.items():
                # Calculate metrics
                robustness_curve = self.performance_metrics.calculate_robustness_curve(graph, sequence)
                efficiency_metrics = self.performance_metrics.calculate_efficiency_metrics(robustness_curve, sequence)
                
                result = DismantlingResult(
                    graph_name=graph_name,
                    method_name=method_name,
                    dismantling_sequence=sequence,
                    robustness_curve=robustness_curve,
                    efficiency_metrics=efficiency_metrics,
                    computational_time=comp_time,
                    final_robustness=robustness_curve[-1] if robustness_curve else 1.0,
                    nodes_removed=len(sequence),
                    original_nodes=graph.number_of_nodes(),
                    original_edges=graph.number_of_edges(),
                    metadata={
                        'graph_metadata': metadata,
                        'evaluation_type': 'baseline_method'
                    }
                )
                
                baseline_results.append(result)
        
        self.evaluation_results.extend(baseline_results)
        return baseline_results
    
    def compare_methods(self,
                       method_names: Optional[List[str]] = None,
                       metrics_to_compare: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Compare methods using comprehensive statistical analysis.
        
        Args:
            method_names: List of method names to compare (None for all)
            metrics_to_compare: List of metrics to compare
            
        Returns:
            Dictionary with comparison results
        """
        if not self.evaluation_results:
            raise ValueError("No evaluation results available for comparison")
        
        if method_names is None:
            method_names = list(set(r.method_name for r in self.evaluation_results))
        
        if metrics_to_compare is None:
            metrics_to_compare = [
                'final_robustness',
                'computational_time',
                'area_under_curve',
                'fragmentation_point',
                'efficiency_ratio'
            ]
        
        # Filter results by method names
        filtered_results = [r for r in self.evaluation_results if r.method_name in method_names]
        
        # Basic comparison statistics
        comparison_stats = self.performance_metrics.compare_methods(filtered_results)
        
        # Pairwise statistical tests
        statistical_tests = []
        
        for i, method1 in enumerate(method_names):
            for j, method2 in enumerate(method_names[i+1:], i+1):
                method1_results = [r for r in filtered_results if r.method_name == method1]
                method2_results = [r for r in filtered_results if r.method_name == method2]
                
                for metric in metrics_to_compare:
                    # Extract metric values
                    if metric in ['final_robustness', 'computational_time', 'nodes_removed']:
                        values1 = [getattr(r, metric) for r in method1_results]
                        values2 = [getattr(r, metric) for r in method2_results]
                    else:
                        values1 = [r.efficiency_metrics.get(metric, 0.0) for r in method1_results]
                        values2 = [r.efficiency_metrics.get(metric, 0.0) for r in method2_results]
                    
                    if len(values1) > 0 and len(values2) > 0:
                        # Paired t-test
                        t_test_result = self.statistical_analysis.paired_t_test(
                            method1_results, method2_results, metric
                        )
                        t_test_result.update({
                            'method1': method1,
                            'method2': method2,
                            'comparison_type': 'pairwise'
                        })
                        statistical_tests.append(t_test_result)
                        
                        # Wilcoxon test
                        wilcoxon_result = self.statistical_analysis.wilcoxon_signed_rank_test(
                            method1_results, method2_results, metric
                        )
                        wilcoxon_result.update({
                            'method1': method1,
                            'method2': method2,
                            'comparison_type': 'pairwise'
                        })
                        statistical_tests.append(wilcoxon_result)
        
        return {
            'comparison_statistics': comparison_stats,
            'statistical_tests': statistical_tests,
            'methods_compared': method_names,
            'metrics_compared': metrics_to_compare,
            'num_results': len(filtered_results)
        }
    
    def generate_visualizations(self,
                              method_names: Optional[List[str]] = None,
                              save_plots: bool = True) -> Dict[str, Any]:
        """
        Generate comprehensive visualizations of evaluation results.
        
        Args:
            method_names: List of method names to visualize (None for all)
            save_plots: Whether to save plots to files
            
        Returns:
            Dictionary with plot information
        """
        if not self.evaluation_results:
            raise ValueError("No evaluation results available for visualization")
        
        if method_names is None:
            method_names = list(set(r.method_name for r in self.evaluation_results))
        
        # Filter results
        filtered_results = [r for r in self.evaluation_results if r.method_name in method_names]
        
        plots_generated = {}
        
        # Robustness curves
        try:
            fig = self.visualization_tools.plot_robustness_curves(
                filtered_results,
                save_path=self.output_dir / 'robustness_curves.png' if save_plots else None,
                title="Robustness Curves Comparison"
            )
            plots_generated['robustness_curves'] = str(self.output_dir / 'robustness_curves.png') if save_plots else fig
        except Exception as e:
            logger.error(f"Failed to generate robustness curves plot: {e}")
        
        # Performance comparison plots for different metrics
        metrics_to_plot = ['final_robustness', 'computational_time', 'area_under_curve']
        
        for metric in metrics_to_plot:
            try:
                fig = self.visualization_tools.plot_performance_comparison(
                    filtered_results,
                    metric=metric,
                    save_path=self.output_dir / f'performance_comparison_{metric}.png' if save_plots else None
                )
                plots_generated[f'performance_{metric}'] = str(self.output_dir / f'performance_comparison_{metric}.png') if save_plots else fig
            except Exception as e:
                logger.error(f"Failed to generate performance comparison plot for {metric}: {e}")
        
        # Individual dismantling evolution plots (for first few results)
        evolution_plots = []
        for i, result in enumerate(filtered_results[:3]):  # Limit to first 3 for performance
            try:
                graph_name = result.graph_name
                if graph_name in self.loaded_graphs:
                    graph, _ = self.loaded_graphs[graph_name]
                    
                    fig = self.visualization_tools.plot_dismantling_sequence_evolution(
                        graph,
                        result,
                        save_path=self.output_dir / f'evolution_{result.method_name}_{graph_name}.png' if save_plots else None
                    )
                    evolution_plots.append(str(self.output_dir / f'evolution_{result.method_name}_{graph_name}.png') if save_plots else fig)
            except Exception as e:
                logger.error(f"Failed to generate evolution plot for {result.method_name} on {result.graph_name}: {e}")
        
        plots_generated['evolution_plots'] = evolution_plots
        
        return plots_generated
    
    def export_results(self,
                      export_formats: List[str] = ['json', 'csv'],
                      include_comparison: bool = True) -> Dict[str, Path]:
        """
        Export evaluation results to various formats.
        
        Args:
            export_formats: List of formats to export ('json', 'csv', 'report')
            include_comparison: Whether to include method comparison
            
        Returns:
            Dictionary mapping format names to file paths
        """
        if not self.evaluation_results:
            raise ValueError("No evaluation results available for export")
        
        exported_files = {}
        
        # Export raw results
        if 'json' in export_formats:
            json_path = self.output_dir / 'evaluation_results.json'
            self.results_exporter.export_results_to_json(self.evaluation_results, json_path)
            exported_files['json'] = json_path
        
        if 'csv' in export_formats:
            csv_path = self.output_dir / 'evaluation_results.csv'
            self.results_exporter.export_results_to_csv(self.evaluation_results, csv_path)
            exported_files['csv'] = csv_path
        
        # Generate comprehensive report
        if 'report' in export_formats or include_comparison:
            try:
                comparison_stats = self.compare_methods()
                
                report_path = self.results_exporter.generate_performance_report(
                    results=self.evaluation_results,
                    comparison_stats=comparison_stats['comparison_statistics'],
                    statistical_tests=comparison_stats['statistical_tests'],
                    output_dir=self.output_dir
                )
                exported_files['report'] = report_path
                
            except Exception as e:
                logger.error(f"Failed to generate performance report: {e}")
        
        return exported_files
    
    def run_complete_evaluation(self,
                               graph_paths: List[Union[str, Path]],
                               ppo_method: Optional[Callable] = None,
                               baseline_methods: Optional[List[str]] = None,
                               graph_names: Optional[List[str]] = None,
                               ppo_method_name: str = "PPO",
                               generate_plots: bool = True,
                               export_results: bool = True) -> Dict[str, Any]:
        """
        Run complete evaluation pipeline.
        
        Args:
            graph_paths: List of paths to graph files
            ppo_method: PPO dismantling method (optional)
            baseline_methods: List of baseline methods to evaluate
            graph_names: Optional names for graphs
            ppo_method_name: Name for PPO method
            generate_plots: Whether to generate visualizations
            export_results: Whether to export results
            
        Returns:
            Dictionary with complete evaluation results
        """
        logger.info("Starting complete evaluation pipeline")
        
        # Load graphs
        loaded_graphs = self.load_graphs(graph_paths, graph_names)
        
        if not loaded_graphs:
            raise ValueError("No graphs were successfully loaded")
        
        # Evaluate baseline methods
        logger.info("Evaluating baseline methods")
        baseline_results = self.evaluate_baseline_methods(baseline_methods)
        
        # Evaluate PPO method if provided
        ppo_results = []
        if ppo_method is not None:
            logger.info(f"Evaluating {ppo_method_name} method")
            ppo_results = self.evaluate_ppo_method(ppo_method, ppo_method_name)
        
        # Compare methods
        logger.info("Performing method comparison")
        comparison_results = self.compare_methods()
        
        # Generate visualizations
        plots_info = {}
        if generate_plots:
            logger.info("Generating visualizations")
            plots_info = self.generate_visualizations()
        
        # Export results
        exported_files = {}
        if export_results:
            logger.info("Exporting results")
            exported_files = self.export_results()
        
        # Summary
        summary = {
            'num_graphs_loaded': len(loaded_graphs),
            'num_baseline_results': len(baseline_results),
            'num_ppo_results': len(ppo_results),
            'total_results': len(self.evaluation_results),
            'methods_evaluated': list(set(r.method_name for r in self.evaluation_results)),
            'graphs_evaluated': list(set(r.graph_name for r in self.evaluation_results))
        }
        
        logger.info("Evaluation pipeline completed successfully")
        
        return {
            'summary': summary,
            'loaded_graphs': loaded_graphs,
            'baseline_results': baseline_results,
            'ppo_results': ppo_results,
            'comparison_results': comparison_results,
            'plots_info': plots_info,
            'exported_files': exported_files,
            'output_directory': str(self.output_dir)
        }
    
    def get_evaluation_summary(self) -> Dict[str, Any]:
        """Get summary of current evaluation state."""
        if not self.evaluation_results:
            return {'status': 'no_results'}
        
        return {
            'status': 'has_results',
            'num_results': len(self.evaluation_results),
            'methods': list(set(r.method_name for r in self.evaluation_results)),
            'graphs': list(set(r.graph_name for r in self.evaluation_results)),
            'loaded_graphs': list(self.loaded_graphs.keys()),
            'cache_info': self.baseline_manager.get_cache_info(),
            'output_directory': str(self.output_dir)
        }
    
    def clear_results(self):
        """Clear all evaluation results."""
        self.evaluation_results.clear()
        self.loaded_graphs.clear()
        logger.info("Cleared all evaluation results")
    
    def clear_cache(self):
        """Clear baseline method cache."""
        self.baseline_manager.clear_cache()
        logger.info("Cleared baseline method cache")