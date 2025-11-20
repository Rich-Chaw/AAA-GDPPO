"""
Comprehensive evaluation metrics and analysis tools for network dismantling.

This module provides metrics for evaluating dismantling performance including
robustness, efficiency, computational time, and statistical analysis tools.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from pathlib import Path
import json

import networkx as nx
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DismantlingResult:
    """
    Container for dismantling results and metrics.
    """
    graph_name: str
    method_name: str
    dismantling_sequence: List[int]
    robustness_curve: List[float]
    efficiency_metrics: Dict[str, float]
    computational_time: float
    final_robustness: float
    nodes_removed: int
    original_nodes: int
    original_edges: int
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'graph_name': self.graph_name,
            'method_name': self.method_name,
            'dismantling_sequence': self.dismantling_sequence,
            'robustness_curve': self.robustness_curve,
            'efficiency_metrics': self.efficiency_metrics,
            'computational_time': self.computational_time,
            'final_robustness': self.final_robustness,
            'nodes_removed': self.nodes_removed,
            'original_nodes': self.original_nodes,
            'original_edges': self.original_edges,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DismantlingResult':
        """Create from dictionary."""
        return cls(**data)


class PerformanceMetrics:
    """
    Comprehensive performance metrics calculator for network dismantling.
    """
    
    def __init__(self):
        """Initialize PerformanceMetrics."""
        pass
    
    def calculate_robustness_curve(self, 
                                 graph: nx.Graph, 
                                 dismantling_sequence: List[int]) -> List[float]:
        """
        Calculate robustness curve during dismantling process.
        
        Args:
            graph: Original graph
            dismantling_sequence: Sequence of nodes to remove
            
        Returns:
            List of robustness values (largest connected component size / original size)
        """
        if graph.number_of_nodes() == 0:
            return [0.0]
        
        current_graph = graph.copy()
        original_size = graph.number_of_nodes()
        robustness_curve = []
        
        # Initial robustness
        if nx.is_connected(current_graph):
            initial_robustness = 1.0
        else:
            largest_cc = max(nx.connected_components(current_graph), key=len)
            initial_robustness = len(largest_cc) / original_size
        
        robustness_curve.append(initial_robustness)
        
        # Calculate robustness after each node removal
        for node in dismantling_sequence:
            if node in current_graph:
                current_graph.remove_node(node)
                
                if current_graph.number_of_nodes() == 0:
                    robustness = 0.0
                else:
                    # Find largest connected component
                    if nx.is_connected(current_graph):
                        robustness = current_graph.number_of_nodes() / original_size
                    else:
                        components = list(nx.connected_components(current_graph))
                        if components:
                            largest_cc = max(components, key=len)
                            robustness = len(largest_cc) / original_size
                        else:
                            robustness = 0.0
                
                robustness_curve.append(robustness)
        
        return robustness_curve
    
    def calculate_efficiency_metrics(self, 
                                   robustness_curve: List[float],
                                   dismantling_sequence: List[int]) -> Dict[str, float]:
        """
        Calculate efficiency metrics from robustness curve.
        
        Args:
            robustness_curve: Robustness values over time
            dismantling_sequence: Sequence of removed nodes
            
        Returns:
            Dictionary of efficiency metrics
        """
        if not robustness_curve or not dismantling_sequence:
            return {
                'area_under_curve': 0.0,
                'fragmentation_point': 0.0,
                'efficiency_ratio': 0.0,
                'robustness_drop_rate': 0.0,
                'nodes_to_fragment': len(dismantling_sequence)
            }
        
        # Area under the robustness curve (lower is better)
        area_under_curve = np.trapz(robustness_curve, dx=1.0)
        
        # Find fragmentation point (when robustness drops below 0.1)
        fragmentation_point = len(robustness_curve)
        for i, robustness in enumerate(robustness_curve):
            if robustness < 0.1:
                fragmentation_point = i
                break
        
        # Efficiency ratio (fragmentation point / total nodes removed)
        efficiency_ratio = fragmentation_point / len(dismantling_sequence) if dismantling_sequence else 0.0
        
        # Average robustness drop rate
        if len(robustness_curve) > 1:
            robustness_drops = [robustness_curve[i] - robustness_curve[i+1] 
                              for i in range(len(robustness_curve)-1)]
            robustness_drop_rate = np.mean([drop for drop in robustness_drops if drop > 0])
        else:
            robustness_drop_rate = 0.0
        
        return {
            'area_under_curve': float(area_under_curve),
            'fragmentation_point': float(fragmentation_point),
            'efficiency_ratio': float(efficiency_ratio),
            'robustness_drop_rate': float(robustness_drop_rate),
            'nodes_to_fragment': int(fragmentation_point)
        }
    
    def evaluate_dismantling_method(self,
                                  graph: nx.Graph,
                                  dismantling_method: callable,
                                  method_name: str,
                                  graph_name: str = "unknown",
                                  **method_kwargs) -> DismantlingResult:
        """
        Evaluate a dismantling method on a graph.
        
        Args:
            graph: Graph to dismantle
            dismantling_method: Function that takes graph and returns dismantling sequence
            method_name: Name of the method
            graph_name: Name of the graph
            **method_kwargs: Additional arguments for the dismantling method
            
        Returns:
            DismantlingResult with comprehensive metrics
        """
        logger.info(f"Evaluating {method_name} on {graph_name}")
        
        # Measure computational time
        start_time = time.time()
        
        try:
            dismantling_sequence = dismantling_method(graph, **method_kwargs)
        except Exception as e:
            logger.error(f"Dismantling method {method_name} failed: {e}")
            # Return empty result
            return DismantlingResult(
                graph_name=graph_name,
                method_name=method_name,
                dismantling_sequence=[],
                robustness_curve=[1.0],
                efficiency_metrics={},
                computational_time=0.0,
                final_robustness=1.0,
                nodes_removed=0,
                original_nodes=graph.number_of_nodes(),
                original_edges=graph.number_of_edges(),
                metadata={'error': str(e)}
            )
        
        computational_time = time.time() - start_time
        
        # Calculate robustness curve
        robustness_curve = self.calculate_robustness_curve(graph, dismantling_sequence)
        
        # Calculate efficiency metrics
        efficiency_metrics = self.calculate_efficiency_metrics(robustness_curve, dismantling_sequence)
        
        # Final robustness
        final_robustness = robustness_curve[-1] if robustness_curve else 1.0
        
        return DismantlingResult(
            graph_name=graph_name,
            method_name=method_name,
            dismantling_sequence=dismantling_sequence,
            robustness_curve=robustness_curve,
            efficiency_metrics=efficiency_metrics,
            computational_time=computational_time,
            final_robustness=final_robustness,
            nodes_removed=len(dismantling_sequence),
            original_nodes=graph.number_of_nodes(),
            original_edges=graph.number_of_edges(),
            metadata={}
        )
    
    def compare_methods(self, 
                       results: List[DismantlingResult]) -> Dict[str, Any]:
        """
        Compare multiple dismantling methods.
        
        Args:
            results: List of DismantlingResult objects
            
        Returns:
            Dictionary with comparison statistics
        """
        if not results:
            return {}
        
        # Group results by method
        method_results = {}
        for result in results:
            if result.method_name not in method_results:
                method_results[result.method_name] = []
            method_results[result.method_name].append(result)
        
        comparison = {
            'methods': list(method_results.keys()),
            'num_graphs': len(set(r.graph_name for r in results)),
            'metrics_comparison': {}
        }
        
        # Calculate statistics for each metric
        metrics_to_compare = [
            'final_robustness',
            'computational_time',
            'nodes_removed'
        ]
        
        efficiency_metrics_to_compare = [
            'area_under_curve',
            'fragmentation_point',
            'efficiency_ratio',
            'robustness_drop_rate'
        ]
        
        for metric in metrics_to_compare:
            comparison['metrics_comparison'][metric] = {}
            
            for method_name, method_results_list in method_results.items():
                values = [getattr(r, metric) for r in method_results_list]
                
                comparison['metrics_comparison'][metric][method_name] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'median': float(np.median(values)),
                    'count': len(values)
                }
        
        # Efficiency metrics
        for metric in efficiency_metrics_to_compare:
            comparison['metrics_comparison'][metric] = {}
            
            for method_name, method_results_list in method_results.items():
                values = [r.efficiency_metrics.get(metric, 0.0) for r in method_results_list]
                
                comparison['metrics_comparison'][metric][method_name] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'median': float(np.median(values)),
                    'count': len(values)
                }
        
        return comparison


class StatisticalAnalysis:
    """
    Statistical analysis tools for performance comparison.
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize StatisticalAnalysis.
        
        Args:
            significance_level: Significance level for statistical tests
        """
        self.significance_level = significance_level
    
    def paired_t_test(self, 
                     results1: List[DismantlingResult], 
                     results2: List[DismantlingResult],
                     metric: str = 'final_robustness') -> Dict[str, Any]:
        """
        Perform paired t-test between two methods.
        
        Args:
            results1: Results from first method
            results2: Results from second method
            metric: Metric to compare
            
        Returns:
            Dictionary with test results
        """
        # Extract values for the specified metric
        if metric in ['final_robustness', 'computational_time', 'nodes_removed']:
            values1 = [getattr(r, metric) for r in results1]
            values2 = [getattr(r, metric) for r in results2]
        else:
            # Assume it's an efficiency metric
            values1 = [r.efficiency_metrics.get(metric, 0.0) for r in results1]
            values2 = [r.efficiency_metrics.get(metric, 0.0) for r in results2]
        
        # Ensure same length
        min_length = min(len(values1), len(values2))
        values1 = values1[:min_length]
        values2 = values2[:min_length]
        
        if min_length < 2:
            return {
                'test': 'paired_t_test',
                'metric': metric,
                'error': 'Insufficient data for statistical test',
                'sample_size': min_length
            }
        
        # Perform paired t-test
        statistic, p_value = stats.ttest_rel(values1, values2)
        
        # Effect size (Cohen's d for paired samples)
        differences = np.array(values1) - np.array(values2)
        effect_size = np.mean(differences) / np.std(differences) if np.std(differences) > 0 else 0.0
        
        return {
            'test': 'paired_t_test',
            'metric': metric,
            'statistic': float(statistic),
            'p_value': float(p_value),
            'significant': p_value < self.significance_level,
            'effect_size': float(effect_size),
            'sample_size': min_length,
            'mean_difference': float(np.mean(differences)),
            'std_difference': float(np.std(differences))
        }
    
    def wilcoxon_signed_rank_test(self,
                                results1: List[DismantlingResult],
                                results2: List[DismantlingResult],
                                metric: str = 'final_robustness') -> Dict[str, Any]:
        """
        Perform Wilcoxon signed-rank test (non-parametric alternative to paired t-test).
        
        Args:
            results1: Results from first method
            results2: Results from second method
            metric: Metric to compare
            
        Returns:
            Dictionary with test results
        """
        # Extract values for the specified metric
        if metric in ['final_robustness', 'computational_time', 'nodes_removed']:
            values1 = [getattr(r, metric) for r in results1]
            values2 = [getattr(r, metric) for r in results2]
        else:
            # Assume it's an efficiency metric
            values1 = [r.efficiency_metrics.get(metric, 0.0) for r in results1]
            values2 = [r.efficiency_metrics.get(metric, 0.0) for r in results2]
        
        # Ensure same length
        min_length = min(len(values1), len(values2))
        values1 = values1[:min_length]
        values2 = values2[:min_length]
        
        if min_length < 6:  # Wilcoxon requires at least 6 pairs
            return {
                'test': 'wilcoxon_signed_rank',
                'metric': metric,
                'error': 'Insufficient data for Wilcoxon test (need at least 6 pairs)',
                'sample_size': min_length
            }
        
        # Perform Wilcoxon signed-rank test
        statistic, p_value = stats.wilcoxon(values1, values2)
        
        return {
            'test': 'wilcoxon_signed_rank',
            'metric': metric,
            'statistic': float(statistic),
            'p_value': float(p_value),
            'significant': p_value < self.significance_level,
            'sample_size': min_length
        }
    
    def multiple_comparison_correction(self, 
                                    p_values: List[float], 
                                    method: str = 'bonferroni') -> List[float]:
        """
        Apply multiple comparison correction to p-values.
        
        Args:
            p_values: List of p-values
            method: Correction method ('bonferroni', 'holm', 'fdr_bh')
            
        Returns:
            List of corrected p-values
        """
        p_values = np.array(p_values)
        
        if method == 'bonferroni':
            return (p_values * len(p_values)).tolist()
        elif method == 'holm':
            # Holm-Bonferroni method
            sorted_indices = np.argsort(p_values)
            corrected = np.zeros_like(p_values)
            
            for i, idx in enumerate(sorted_indices):
                corrected[idx] = p_values[idx] * (len(p_values) - i)
            
            return corrected.tolist()
        elif method == 'fdr_bh':
            # Benjamini-Hochberg FDR correction
            sorted_indices = np.argsort(p_values)
            corrected = np.zeros_like(p_values)
            
            for i, idx in enumerate(sorted_indices):
                corrected[idx] = p_values[idx] * len(p_values) / (i + 1)
            
            return corrected.tolist()
        else:
            raise ValueError(f"Unknown correction method: {method}")


class VisualizationTools:
    """
    Visualization tools for dismantling results and analysis.
    """
    
    def __init__(self, style: str = 'seaborn', figsize: Tuple[int, int] = (10, 6)):
        """
        Initialize VisualizationTools.
        
        Args:
            style: Matplotlib style
            figsize: Default figure size
        """
        plt.style.use(style)
        self.figsize = figsize
    
    def plot_robustness_curves(self, 
                             results: List[DismantlingResult],
                             save_path: Optional[Path] = None,
                             title: str = "Robustness Curves") -> plt.Figure:
        """
        Plot robustness curves for multiple methods.
        
        Args:
            results: List of DismantlingResult objects
            save_path: Optional path to save the plot
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Group results by method
        method_results = {}
        for result in results:
            if result.method_name not in method_results:
                method_results[result.method_name] = []
            method_results[result.method_name].append(result)
        
        # Plot curves for each method
        for method_name, method_results_list in method_results.items():
            for i, result in enumerate(method_results_list):
                curve = result.robustness_curve
                x = list(range(len(curve)))
                
                if i == 0:  # Only label first curve for each method
                    ax.plot(x, curve, label=method_name, alpha=0.7)
                else:
                    ax.plot(x, curve, alpha=0.3, color=ax.lines[-1].get_color())
        
        ax.set_xlabel('Nodes Removed')
        ax.set_ylabel('Robustness (LCC Size / Original Size)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_performance_comparison(self,
                                  results: List[DismantlingResult],
                                  metric: str = 'final_robustness',
                                  save_path: Optional[Path] = None) -> plt.Figure:
        """
        Plot performance comparison across methods.
        
        Args:
            results: List of DismantlingResult objects
            metric: Metric to compare
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure
        """
        # Prepare data
        method_names = []
        values = []
        
        method_results = {}
        for result in results:
            if result.method_name not in method_results:
                method_results[result.method_name] = []
            method_results[result.method_name].append(result)
        
        for method_name, method_results_list in method_results.items():
            if metric in ['final_robustness', 'computational_time', 'nodes_removed']:
                method_values = [getattr(r, metric) for r in method_results_list]
            else:
                method_values = [r.efficiency_metrics.get(metric, 0.0) for r in method_results_list]
            
            method_names.extend([method_name] * len(method_values))
            values.extend(method_values)
        
        # Create DataFrame for seaborn
        df = pd.DataFrame({
            'Method': method_names,
            'Value': values
        })
        
        # Create plot
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Box plot
        sns.boxplot(data=df, x='Method', y='Value', ax=ax)
        
        # Add individual points
        sns.stripplot(data=df, x='Method', y='Value', ax=ax, 
                     color='black', alpha=0.5, size=3)
        
        ax.set_title(f'Performance Comparison: {metric}')
        ax.set_ylabel(metric.replace('_', ' ').title())
        plt.xticks(rotation=45)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_dismantling_sequence_evolution(self,
                                          graph: nx.Graph,
                                          result: DismantlingResult,
                                          save_path: Optional[Path] = None) -> plt.Figure:
        """
        Plot the evolution of network structure during dismantling.
        
        Args:
            graph: Original graph
            result: DismantlingResult object
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure
        """
        # Calculate network properties over time
        current_graph = graph.copy()
        properties = {
            'nodes': [current_graph.number_of_nodes()],
            'edges': [current_graph.number_of_edges()],
            'components': [nx.number_connected_components(current_graph)],
            'largest_cc': []
        }
        
        # Initial largest CC
        if nx.is_connected(current_graph):
            properties['largest_cc'].append(current_graph.number_of_nodes())
        else:
            largest_cc = max(nx.connected_components(current_graph), key=len)
            properties['largest_cc'].append(len(largest_cc))
        
        # Track changes during dismantling
        for node in result.dismantling_sequence:
            if node in current_graph:
                current_graph.remove_node(node)
                
                properties['nodes'].append(current_graph.number_of_nodes())
                properties['edges'].append(current_graph.number_of_edges())
                properties['components'].append(nx.number_connected_components(current_graph))
                
                if current_graph.number_of_nodes() > 0:
                    if nx.is_connected(current_graph):
                        properties['largest_cc'].append(current_graph.number_of_nodes())
                    else:
                        components = list(nx.connected_components(current_graph))
                        if components:
                            largest_cc = max(components, key=len)
                            properties['largest_cc'].append(len(largest_cc))
                        else:
                            properties['largest_cc'].append(0)
                else:
                    properties['largest_cc'].append(0)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f'Network Evolution: {result.method_name} on {result.graph_name}')
        
        x = list(range(len(properties['nodes'])))
        
        # Nodes and edges
        axes[0, 0].plot(x, properties['nodes'], label='Nodes', marker='o', markersize=3)
        axes[0, 0].plot(x, properties['edges'], label='Edges', marker='s', markersize=3)
        axes[0, 0].set_xlabel('Dismantling Step')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_title('Nodes and Edges')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Components
        axes[0, 1].plot(x, properties['components'], marker='o', markersize=3, color='red')
        axes[0, 1].set_xlabel('Dismantling Step')
        axes[0, 1].set_ylabel('Number of Components')
        axes[0, 1].set_title('Connected Components')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Largest connected component
        axes[1, 0].plot(x, properties['largest_cc'], marker='o', markersize=3, color='green')
        axes[1, 0].set_xlabel('Dismantling Step')
        axes[1, 0].set_ylabel('Largest CC Size')
        axes[1, 0].set_title('Largest Connected Component')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Robustness curve
        axes[1, 1].plot(x, result.robustness_curve, marker='o', markersize=3, color='purple')
        axes[1, 1].set_xlabel('Dismantling Step')
        axes[1, 1].set_ylabel('Robustness')
        axes[1, 1].set_title('Robustness Curve')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


class ResultsExporter:
    """
    Export and reporting tools for dismantling results.
    """
    
    def __init__(self):
        """Initialize ResultsExporter."""
        pass
    
    def export_results_to_json(self, 
                              results: List[DismantlingResult], 
                              file_path: Path) -> None:
        """
        Export results to JSON file.
        
        Args:
            results: List of DismantlingResult objects
            file_path: Path to save JSON file
        """
        data = {
            'results': [result.to_dict() for result in results],
            'summary': {
                'num_results': len(results),
                'methods': list(set(r.method_name for r in results)),
                'graphs': list(set(r.graph_name for r in results))
            }
        }
        
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Exported {len(results)} results to {file_path}")
    
    def export_results_to_csv(self, 
                             results: List[DismantlingResult], 
                             file_path: Path) -> None:
        """
        Export results to CSV file.
        
        Args:
            results: List of DismantlingResult objects
            file_path: Path to save CSV file
        """
        # Prepare data for DataFrame
        data = []
        for result in results:
            row = {
                'graph_name': result.graph_name,
                'method_name': result.method_name,
                'final_robustness': result.final_robustness,
                'computational_time': result.computational_time,
                'nodes_removed': result.nodes_removed,
                'original_nodes': result.original_nodes,
                'original_edges': result.original_edges
            }
            
            # Add efficiency metrics
            row.update(result.efficiency_metrics)
            
            data.append(row)
        
        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False)
        
        logger.info(f"Exported {len(results)} results to {file_path}")
    
    def generate_performance_report(self, 
                                  results: List[DismantlingResult],
                                  comparison_stats: Dict[str, Any],
                                  statistical_tests: List[Dict[str, Any]],
                                  output_dir: Path) -> Path:
        """
        Generate comprehensive performance report.
        
        Args:
            results: List of DismantlingResult objects
            comparison_stats: Comparison statistics
            statistical_tests: Statistical test results
            output_dir: Directory to save report
            
        Returns:
            Path to generated report
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / 'performance_report.md'
        
        with open(report_path, 'w') as f:
            f.write("# Network Dismantling Performance Report\n\n")
            
            # Summary
            f.write("## Summary\n\n")
            f.write(f"- **Number of results**: {len(results)}\n")
            f.write(f"- **Methods evaluated**: {', '.join(set(r.method_name for r in results))}\n")
            f.write(f"- **Graphs tested**: {len(set(r.graph_name for r in results))}\n\n")
            
            # Method comparison
            if comparison_stats:
                f.write("## Method Comparison\n\n")
                
                for metric, method_stats in comparison_stats.get('metrics_comparison', {}).items():
                    f.write(f"### {metric.replace('_', ' ').title()}\n\n")
                    f.write("| Method | Mean | Std | Min | Max | Median |\n")
                    f.write("|--------|------|-----|-----|-----|--------|\n")
                    
                    for method, stats in method_stats.items():
                        f.write(f"| {method} | {stats['mean']:.4f} | {stats['std']:.4f} | "
                               f"{stats['min']:.4f} | {stats['max']:.4f} | {stats['median']:.4f} |\n")
                    f.write("\n")
            
            # Statistical tests
            if statistical_tests:
                f.write("## Statistical Tests\n\n")
                
                for test in statistical_tests:
                    f.write(f"### {test.get('test', 'Unknown Test')}\n\n")
                    f.write(f"- **Metric**: {test.get('metric', 'Unknown')}\n")
                    f.write(f"- **Statistic**: {test.get('statistic', 'N/A'):.4f}\n")
                    f.write(f"- **P-value**: {test.get('p_value', 'N/A'):.6f}\n")
                    f.write(f"- **Significant**: {test.get('significant', False)}\n")
                    
                    if 'effect_size' in test:
                        f.write(f"- **Effect size**: {test['effect_size']:.4f}\n")
                    
                    f.write(f"- **Sample size**: {test.get('sample_size', 'N/A')}\n\n")
            
            # Individual results
            f.write("## Individual Results\n\n")
            f.write("| Graph | Method | Final Robustness | Time (s) | Nodes Removed |\n")
            f.write("|-------|--------|------------------|----------|---------------|\n")
            
            for result in results:
                f.write(f"| {result.graph_name} | {result.method_name} | "
                       f"{result.final_robustness:.4f} | {result.computational_time:.4f} | "
                       f"{result.nodes_removed} |\n")
        
        logger.info(f"Generated performance report at {report_path}")
        return report_path