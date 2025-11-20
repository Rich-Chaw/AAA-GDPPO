"""
Baseline method implementations for network dismantling comparison.

This module provides implementations of heuristic baseline methods and
interfaces for comparing with existing methods like DQN-based FINDER.
"""

import logging
import pickle
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union, Callable

import networkx as nx
import numpy as np
import torch

logger = logging.getLogger(__name__)


class BaselineDismantlingMethod(ABC):
    """
    Abstract base class for dismantling methods.
    """
    
    def __init__(self, name: str):
        """
        Initialize baseline method.
        
        Args:
            name: Name of the method
        """
        self.name = name
    
    @abstractmethod
    def dismantle(self, graph: nx.Graph, **kwargs) -> List[int]:
        """
        Dismantle the graph and return sequence of nodes to remove.
        
        Args:
            graph: Graph to dismantle
            **kwargs: Additional method-specific parameters
            
        Returns:
            List of node indices in removal order
        """
        pass
    
    def __call__(self, graph: nx.Graph, **kwargs) -> List[int]:
        """Make the method callable."""
        return self.dismantle(graph, **kwargs)


class HighestDegreeAttack(BaselineDismantlingMethod):
    """
    Highest Degree Attack (HDA) - removes nodes with highest degree first.
    """
    
    def __init__(self):
        """Initialize HDA method."""
        super().__init__("Highest_Degree_Attack")
    
    def dismantle(self, graph: nx.Graph, **kwargs) -> List[int]:
        """
        Dismantle graph by removing highest degree nodes first.
        
        Args:
            graph: Graph to dismantle
            **kwargs: Additional parameters (unused)
            
        Returns:
            List of nodes in removal order
        """
        if graph.number_of_nodes() == 0:
            return []
        
        current_graph = graph.copy()
        dismantling_sequence = []
        
        while current_graph.number_of_nodes() > 0:
            # Calculate degrees
            degrees = dict(current_graph.degree())
            
            if not degrees:
                break
            
            # Find node with highest degree
            max_degree_node = max(degrees, key=degrees.get)
            
            # Remove node
            dismantling_sequence.append(max_degree_node)
            current_graph.remove_node(max_degree_node)
        
        return dismantling_sequence


class BetweennessAttack(BaselineDismantlingMethod):
    """
    Betweenness Centrality Attack (HBA) - removes nodes with highest betweenness centrality first.
    """
    
    def __init__(self):
        """Initialize HBA method."""
        super().__init__("Betweenness_Attack")
    
    def dismantle(self, graph: nx.Graph, **kwargs) -> List[int]:
        """
        Dismantle graph by removing highest betweenness centrality nodes first.
        
        Args:
            graph: Graph to dismantle
            **kwargs: Additional parameters (unused)
            
        Returns:
            List of nodes in removal order
        """
        if graph.number_of_nodes() == 0:
            return []
        
        current_graph = graph.copy()
        dismantling_sequence = []
        
        while current_graph.number_of_nodes() > 0:
            try:
                # Calculate betweenness centrality
                betweenness = nx.betweenness_centrality(current_graph)
                
                if not betweenness:
                    break
                
                # Find node with highest betweenness centrality
                max_betweenness_node = max(betweenness, key=betweenness.get)
                
                # Remove node
                dismantling_sequence.append(max_betweenness_node)
                current_graph.remove_node(max_betweenness_node)
                
            except Exception as e:
                logger.warning(f"Betweenness calculation failed: {e}")
                # Fallback to degree-based selection
                degrees = dict(current_graph.degree())
                if degrees:
                    max_degree_node = max(degrees, key=degrees.get)
                    dismantling_sequence.append(max_degree_node)
                    current_graph.remove_node(max_degree_node)
                else:
                    break
        
        return dismantling_sequence


class ClosenessAttack(BaselineDismantlingMethod):
    """
    Closeness Centrality Attack (HCA) - removes nodes with highest closeness centrality first.
    """
    
    def __init__(self):
        """Initialize HCA method."""
        super().__init__("Closeness_Attack")
    
    def dismantle(self, graph: nx.Graph, **kwargs) -> List[int]:
        """
        Dismantle graph by removing highest closeness centrality nodes first.
        
        Args:
            graph: Graph to dismantle
            **kwargs: Additional parameters (unused)
            
        Returns:
            List of nodes in removal order
        """
        if graph.number_of_nodes() == 0:
            return []
        
        current_graph = graph.copy()
        dismantling_sequence = []
        
        while current_graph.number_of_nodes() > 0:
            try:
                # Calculate closeness centrality
                closeness = nx.closeness_centrality(current_graph)
                
                if not closeness:
                    break
                
                # Find node with highest closeness centrality
                max_closeness_node = max(closeness, key=closeness.get)
                
                # Remove node
                dismantling_sequence.append(max_closeness_node)
                current_graph.remove_node(max_closeness_node)
                
            except Exception as e:
                logger.warning(f"Closeness calculation failed: {e}")
                # Fallback to degree-based selection
                degrees = dict(current_graph.degree())
                if degrees:
                    max_degree_node = max(degrees, key=degrees.get)
                    dismantling_sequence.append(max_degree_node)
                    current_graph.remove_node(max_degree_node)
                else:
                    break
        
        return dismantling_sequence


class PageRankAttack(BaselineDismantlingMethod):
    """
    PageRank Attack (HPRA) - removes nodes with highest PageRank values first.
    """
    
    def __init__(self, alpha: float = 0.85, max_iter: int = 100):
        """
        Initialize HPRA method.
        
        Args:
            alpha: Damping parameter for PageRank
            max_iter: Maximum iterations for PageRank computation
        """
        super().__init__("PageRank_Attack")
        self.alpha = alpha
        self.max_iter = max_iter
    
    def dismantle(self, graph: nx.Graph, **kwargs) -> List[int]:
        """
        Dismantle graph by removing highest PageRank nodes first.
        
        Args:
            graph: Graph to dismantle
            **kwargs: Additional parameters (unused)
            
        Returns:
            List of nodes in removal order
        """
        if graph.number_of_nodes() == 0:
            return []
        
        current_graph = graph.copy()
        dismantling_sequence = []
        
        while current_graph.number_of_nodes() > 0:
            try:
                # Calculate PageRank
                pagerank = nx.pagerank(current_graph, alpha=self.alpha, max_iter=self.max_iter)
                
                if not pagerank:
                    break
                
                # Find node with highest PageRank
                max_pagerank_node = max(pagerank, key=pagerank.get)
                
                # Remove node
                dismantling_sequence.append(max_pagerank_node)
                current_graph.remove_node(max_pagerank_node)
                
            except Exception as e:
                logger.warning(f"PageRank calculation failed: {e}")
                # Fallback to degree-based selection
                degrees = dict(current_graph.degree())
                if degrees:
                    max_degree_node = max(degrees, key=degrees.get)
                    dismantling_sequence.append(max_degree_node)
                    current_graph.remove_node(max_degree_node)
                else:
                    break
        
        return dismantling_sequence


class EigenvectorAttack(BaselineDismantlingMethod):
    """
    Eigenvector Centrality Attack - removes nodes with highest eigenvector centrality first.
    """
    
    def __init__(self, max_iter: int = 100):
        """
        Initialize Eigenvector Attack method.
        
        Args:
            max_iter: Maximum iterations for eigenvector centrality computation
        """
        super().__init__("Eigenvector_Attack")
        self.max_iter = max_iter
    
    def dismantle(self, graph: nx.Graph, **kwargs) -> List[int]:
        """
        Dismantle graph by removing highest eigenvector centrality nodes first.
        
        Args:
            graph: Graph to dismantle
            **kwargs: Additional parameters (unused)
            
        Returns:
            List of nodes in removal order
        """
        if graph.number_of_nodes() == 0:
            return []
        
        current_graph = graph.copy()
        dismantling_sequence = []
        
        while current_graph.number_of_nodes() > 0:
            try:
                # Calculate eigenvector centrality
                eigenvector = nx.eigenvector_centrality(current_graph, max_iter=self.max_iter)
                
                if not eigenvector:
                    break
                
                # Find node with highest eigenvector centrality
                max_eigenvector_node = max(eigenvector, key=eigenvector.get)
                
                # Remove node
                dismantling_sequence.append(max_eigenvector_node)
                current_graph.remove_node(max_eigenvector_node)
                
            except Exception as e:
                logger.warning(f"Eigenvector centrality calculation failed: {e}")
                # Fallback to degree-based selection
                degrees = dict(current_graph.degree())
                if degrees:
                    max_degree_node = max(degrees, key=degrees.get)
                    dismantling_sequence.append(max_degree_node)
                    current_graph.remove_node(max_degree_node)
                else:
                    break
        
        return dismantling_sequence


class RandomAttack(BaselineDismantlingMethod):
    """
    Random Attack - removes nodes randomly.
    """
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize Random Attack method.
        
        Args:
            seed: Random seed for reproducibility
        """
        super().__init__("Random_Attack")
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)
    
    def dismantle(self, graph: nx.Graph, **kwargs) -> List[int]:
        """
        Dismantle graph by removing nodes randomly.
        
        Args:
            graph: Graph to dismantle
            **kwargs: Additional parameters (unused)
            
        Returns:
            List of nodes in removal order
        """
        if graph.number_of_nodes() == 0:
            return []
        
        nodes = list(graph.nodes())
        np.random.shuffle(nodes)
        return nodes


class GreedyRobustnessAttack(BaselineDismantlingMethod):
    """
    Greedy Robustness Attack - at each step, removes the node that maximally reduces robustness.
    """
    
    def __init__(self):
        """Initialize Greedy Robustness Attack method."""
        super().__init__("Greedy_Robustness_Attack")
    
    def dismantle(self, graph: nx.Graph, **kwargs) -> List[int]:
        """
        Dismantle graph by greedily selecting nodes that maximally reduce robustness.
        
        Args:
            graph: Graph to dismantle
            **kwargs: Additional parameters (unused)
            
        Returns:
            List of nodes in removal order
        """
        if graph.number_of_nodes() == 0:
            return []
        
        current_graph = graph.copy()
        dismantling_sequence = []
        
        while current_graph.number_of_nodes() > 0:
            best_node = None
            best_robustness_reduction = -1
            
            # Current robustness
            if nx.is_connected(current_graph):
                current_robustness = current_graph.number_of_nodes()
            else:
                components = list(nx.connected_components(current_graph))
                current_robustness = len(max(components, key=len)) if components else 0
            
            # Try removing each node and see which gives best robustness reduction
            for node in list(current_graph.nodes()):
                temp_graph = current_graph.copy()
                temp_graph.remove_node(node)
                
                if temp_graph.number_of_nodes() == 0:
                    new_robustness = 0
                elif nx.is_connected(temp_graph):
                    new_robustness = temp_graph.number_of_nodes()
                else:
                    components = list(nx.connected_components(temp_graph))
                    new_robustness = len(max(components, key=len)) if components else 0
                
                robustness_reduction = current_robustness - new_robustness
                
                if robustness_reduction > best_robustness_reduction:
                    best_robustness_reduction = robustness_reduction
                    best_node = node
            
            if best_node is not None:
                dismantling_sequence.append(best_node)
                current_graph.remove_node(best_node)
            else:
                # Fallback: remove any remaining node
                remaining_nodes = list(current_graph.nodes())
                if remaining_nodes:
                    dismantling_sequence.append(remaining_nodes[0])
                    current_graph.remove_node(remaining_nodes[0])
                else:
                    break
        
        return dismantling_sequence


class DQNFinderInterface(BaselineDismantlingMethod):
    """
    Interface for comparing with existing DQN-based FINDER method.
    
    This class provides a wrapper to integrate existing DQN implementations
    for comparison purposes.
    """
    
    def __init__(self, 
                 model_path: Optional[Path] = None,
                 device: str = 'cpu'):
        """
        Initialize DQN FINDER interface.
        
        Args:
            model_path: Path to trained DQN model
            device: Device to run model on
        """
        super().__init__("DQN_FINDER")
        self.model_path = model_path
        self.device = device
        self.model = None
        
        if model_path and model_path.exists():
            self._load_model()
    
    def _load_model(self):
        """Load the DQN model."""
        try:
            # This would load the actual DQN model
            # Implementation depends on the specific DQN framework used
            logger.info(f"Loading DQN model from {self.model_path}")
            # self.model = torch.load(self.model_path, map_location=self.device)
            # For now, we'll use a placeholder
            self.model = "placeholder_dqn_model"
        except Exception as e:
            logger.error(f"Failed to load DQN model: {e}")
            self.model = None
    
    def dismantle(self, graph: nx.Graph, **kwargs) -> List[int]:
        """
        Dismantle graph using DQN-based FINDER method.
        
        Args:
            graph: Graph to dismantle
            **kwargs: Additional parameters
            
        Returns:
            List of nodes in removal order
        """
        if graph.number_of_nodes() == 0:
            return []
        
        if self.model is None:
            logger.warning("DQN model not loaded, falling back to degree-based attack")
            # Fallback to highest degree attack
            hda = HighestDegreeAttack()
            return hda.dismantle(graph)
        
        # This would implement the actual DQN inference
        # For now, we'll simulate with a degree-based approach
        logger.info("Running DQN-based dismantling (simulated)")
        
        current_graph = graph.copy()
        dismantling_sequence = []
        
        while current_graph.number_of_nodes() > 0:
            # Simulate DQN decision making
            # In reality, this would:
            # 1. Convert graph to model input format
            # 2. Run model inference
            # 3. Select action based on Q-values
            
            # For simulation, use degree with some randomness
            degrees = dict(current_graph.degree())
            if not degrees:
                break
            
            # Get top 3 highest degree nodes and randomly select one
            top_nodes = sorted(degrees.keys(), key=degrees.get, reverse=True)[:3]
            selected_node = np.random.choice(top_nodes)
            
            dismantling_sequence.append(selected_node)
            current_graph.remove_node(selected_node)
        
        return dismantling_sequence


class BaselineMethodManager:
    """
    Manager for baseline dismantling methods with caching and comparison utilities.
    """
    
    def __init__(self, cache_dir: Optional[Path] = None):
        """
        Initialize BaselineMethodManager.
        
        Args:
            cache_dir: Directory to cache baseline results
        """
        self.cache_dir = cache_dir
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize all baseline methods
        self.methods = {
            'HDA': HighestDegreeAttack(),
            'HBA': BetweennessAttack(),
            'HCA': ClosenessAttack(),
            'HPRA': PageRankAttack(),
            'EigenvectorAttack': EigenvectorAttack(),
            'RandomAttack': RandomAttack(seed=42),
            'GreedyRobustness': GreedyRobustnessAttack(),
            'DQN_FINDER': DQNFinderInterface()
        }
    
    def get_method(self, method_name: str) -> BaselineDismantlingMethod:
        """
        Get a baseline method by name.
        
        Args:
            method_name: Name of the method
            
        Returns:
            Baseline method instance
            
        Raises:
            ValueError: If method name is not recognized
        """
        if method_name not in self.methods:
            available_methods = list(self.methods.keys())
            raise ValueError(f"Unknown method '{method_name}'. Available methods: {available_methods}")
        
        return self.methods[method_name]
    
    def get_all_methods(self) -> Dict[str, BaselineDismantlingMethod]:
        """Get all available baseline methods."""
        return self.methods.copy()
    
    def run_method(self, 
                   method_name: str, 
                   graph: nx.Graph, 
                   graph_name: str = "unknown",
                   use_cache: bool = True,
                   **method_kwargs) -> Tuple[List[int], float]:
        """
        Run a baseline method on a graph with optional caching.
        
        Args:
            method_name: Name of the method to run
            graph: Graph to dismantle
            graph_name: Name of the graph (for caching)
            use_cache: Whether to use cached results
            **method_kwargs: Additional arguments for the method
            
        Returns:
            Tuple of (dismantling_sequence, computational_time)
        """
        # Check cache first
        if use_cache and self.cache_dir:
            cache_key = f"{method_name}_{graph_name}_{hash(str(sorted(graph.edges())))}"
            cache_file = self.cache_dir / f"{cache_key}.pkl"
            
            if cache_file.exists():
                try:
                    with open(cache_file, 'rb') as f:
                        cached_result = pickle.load(f)
                    logger.info(f"Loaded cached result for {method_name} on {graph_name}")
                    return cached_result['sequence'], cached_result['time']
                except Exception as e:
                    logger.warning(f"Failed to load cached result: {e}")
        
        # Run method
        method = self.get_method(method_name)
        
        start_time = time.time()
        dismantling_sequence = method.dismantle(graph, **method_kwargs)
        computational_time = time.time() - start_time
        
        # Cache result
        if use_cache and self.cache_dir:
            try:
                cache_result = {
                    'sequence': dismantling_sequence,
                    'time': computational_time,
                    'method': method_name,
                    'graph': graph_name
                }
                
                with open(cache_file, 'wb') as f:
                    pickle.dump(cache_result, f)
                
                logger.info(f"Cached result for {method_name} on {graph_name}")
            except Exception as e:
                logger.warning(f"Failed to cache result: {e}")
        
        return dismantling_sequence, computational_time
    
    def run_all_methods(self, 
                       graph: nx.Graph, 
                       graph_name: str = "unknown",
                       methods_to_run: Optional[List[str]] = None,
                       use_cache: bool = True) -> Dict[str, Tuple[List[int], float]]:
        """
        Run all baseline methods on a graph.
        
        Args:
            graph: Graph to dismantle
            graph_name: Name of the graph
            methods_to_run: List of method names to run (None for all)
            use_cache: Whether to use cached results
            
        Returns:
            Dictionary mapping method names to (sequence, time) tuples
        """
        if methods_to_run is None:
            methods_to_run = list(self.methods.keys())
        
        results = {}
        
        for method_name in methods_to_run:
            try:
                logger.info(f"Running {method_name} on {graph_name}")
                sequence, comp_time = self.run_method(
                    method_name, graph, graph_name, use_cache
                )
                results[method_name] = (sequence, comp_time)
                
            except Exception as e:
                logger.error(f"Failed to run {method_name} on {graph_name}: {e}")
                results[method_name] = ([], 0.0)
        
        return results
    
    def clear_cache(self):
        """Clear all cached results."""
        if self.cache_dir and self.cache_dir.exists():
            for cache_file in self.cache_dir.glob("*.pkl"):
                cache_file.unlink()
            logger.info("Cleared baseline method cache")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about cached results."""
        if not self.cache_dir or not self.cache_dir.exists():
            return {'cache_enabled': False}
        
        cache_files = list(self.cache_dir.glob("*.pkl"))
        
        return {
            'cache_enabled': True,
            'cache_dir': str(self.cache_dir),
            'num_cached_results': len(cache_files),
            'cache_size_mb': sum(f.stat().st_size for f in cache_files) / (1024 * 1024)
        }


class BaselineComparison:
    """
    Utilities for comparing baseline methods with statistical significance testing.
    """
    
    def __init__(self):
        """Initialize BaselineComparison."""
        pass
    
    def compare_with_statistical_tests(self,
                                     results1: List[float],
                                     results2: List[float],
                                     method1_name: str,
                                     method2_name: str,
                                     metric_name: str = "performance") -> Dict[str, Any]:
        """
        Compare two methods with statistical significance testing.
        
        Args:
            results1: Results from first method
            results2: Results from second method
            method1_name: Name of first method
            method2_name: Name of second method
            metric_name: Name of the metric being compared
            
        Returns:
            Dictionary with comparison results
        """
        from scipy import stats
        
        if len(results1) != len(results2):
            min_len = min(len(results1), len(results2))
            results1 = results1[:min_len]
            results2 = results2[:min_len]
        
        if len(results1) < 2:
            return {
                'error': 'Insufficient data for statistical comparison',
                'sample_size': len(results1)
            }
        
        # Descriptive statistics
        comparison = {
            'method1': method1_name,
            'method2': method2_name,
            'metric': metric_name,
            'sample_size': len(results1),
            'method1_stats': {
                'mean': float(np.mean(results1)),
                'std': float(np.std(results1)),
                'median': float(np.median(results1)),
                'min': float(np.min(results1)),
                'max': float(np.max(results1))
            },
            'method2_stats': {
                'mean': float(np.mean(results2)),
                'std': float(np.std(results2)),
                'median': float(np.median(results2)),
                'min': float(np.min(results2)),
                'max': float(np.max(results2))
            }
        }
        
        # Statistical tests
        try:
            # Paired t-test
            t_stat, t_pval = stats.ttest_rel(results1, results2)
            comparison['paired_t_test'] = {
                'statistic': float(t_stat),
                'p_value': float(t_pval),
                'significant_005': t_pval < 0.05,
                'significant_001': t_pval < 0.01
            }
        except Exception as e:
            comparison['paired_t_test'] = {'error': str(e)}
        
        try:
            # Wilcoxon signed-rank test
            if len(results1) >= 6:  # Minimum for Wilcoxon
                w_stat, w_pval = stats.wilcoxon(results1, results2)
                comparison['wilcoxon_test'] = {
                    'statistic': float(w_stat),
                    'p_value': float(w_pval),
                    'significant_005': w_pval < 0.05,
                    'significant_001': w_pval < 0.01
                }
            else:
                comparison['wilcoxon_test'] = {'error': 'Insufficient data (need >= 6 pairs)'}
        except Exception as e:
            comparison['wilcoxon_test'] = {'error': str(e)}
        
        # Effect size (Cohen's d)
        try:
            pooled_std = np.sqrt(((len(results1) - 1) * np.var(results1) + 
                                (len(results2) - 1) * np.var(results2)) / 
                               (len(results1) + len(results2) - 2))
            
            if pooled_std > 0:
                cohens_d = (np.mean(results1) - np.mean(results2)) / pooled_std
                comparison['effect_size'] = {
                    'cohens_d': float(cohens_d),
                    'interpretation': self._interpret_cohens_d(cohens_d)
                }
            else:
                comparison['effect_size'] = {'error': 'Zero pooled standard deviation'}
        except Exception as e:
            comparison['effect_size'] = {'error': str(e)}
        
        return comparison
    
    def _interpret_cohens_d(self, d: float) -> str:
        """Interpret Cohen's d effect size."""
        abs_d = abs(d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"