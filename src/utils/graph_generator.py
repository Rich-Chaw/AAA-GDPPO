"""
Graph generation utilities for synthetic training data.

This module provides the GraphGenerator class for creating diverse synthetic graphs
for training the PPO network dismantling model.
"""

import random
import numpy as np
import networkx as nx
from typing import List, Dict, Any, Tuple, Optional, Union
from abc import ABC, abstractmethod
import logging

from .graph_types import (
    GraphGenerationConfig,
    GraphMetrics,
    DifficultyMetrics,
    PerformanceRecord,
    CurriculumManager,
    AdaptiveManager,
    ValidationGraphSet
)

logger = logging.getLogger(__name__)


class BaseGraphGenerator(ABC):
    """Abstract base class for specific graph generators."""
    
    @abstractmethod
    def generate(self, n: int, **kwargs) -> nx.Graph:
        """Generate a graph with n nodes and additional parameters."""
        pass
    
    @abstractmethod
    def sample_parameters(self, n: int, config: GraphGenerationConfig) -> Dict[str, Any]:
        """Sample parameters for graph generation based on configuration."""
        pass


class BarabasiAlbertGenerator(BaseGraphGenerator):
    """Generator for Barabási-Albert preferential attachment graphs."""
    
    def generate(self, n: int, m: int = 3, seed: Optional[int] = None) -> nx.Graph:
        """Generate BA graph with n nodes and m edges per new node."""
        if m >= n:
            m = max(1, n - 1)
        
        graph = nx.barabasi_albert_graph(n, m, seed=seed)
        return self._ensure_connected(graph)
    
    def sample_parameters(self, n: int, config: GraphGenerationConfig) -> Dict[str, Any]:
        """Sample m parameter for BA graph."""
        m = random.randint(config.ba_m_min, min(config.ba_m_max, n - 1))
        return {'m': m}
    
    def _ensure_connected(self, graph: nx.Graph) -> nx.Graph:
        """Ensure graph is connected by adding edges if necessary."""
        if nx.is_connected(graph):
            return graph
        
        # Connect components by adding edges between them
        components = list(nx.connected_components(graph))
        # Sort components by their smallest node to ensure deterministic order
        components = sorted(components, key=lambda comp: min(comp))
        
        for i in range(len(components) - 1):
            # Use deterministic selection instead of random for reproducibility
            node1 = min(components[i])
            node2 = min(components[i + 1])
            graph.add_edge(node1, node2)
        
        return graph


class ErdosRenyiGenerator(BaseGraphGenerator):
    """Generator for Erdős-Rényi random graphs."""
    
    def generate(self, n: int, p: float = 0.1, seed: Optional[int] = None) -> nx.Graph:
        """Generate ER graph with n nodes and edge probability p."""
        graph = nx.erdos_renyi_graph(n, p, seed=seed)
        return self._ensure_connected(graph)
    
    def sample_parameters(self, n: int, config: GraphGenerationConfig) -> Dict[str, Any]:
        """Sample p parameter for ER graph."""
        p = random.uniform(config.er_p_min, config.er_p_max)
        return {'p': p}
    
    def _ensure_connected(self, graph: nx.Graph) -> nx.Graph:
        """Ensure graph is connected by adding edges if necessary."""
        if nx.is_connected(graph):
            return graph
        
        # Connect components by adding edges between them
        components = list(nx.connected_components(graph))
        # Sort components by their smallest node to ensure deterministic order
        components = sorted(components, key=lambda comp: min(comp))
        
        for i in range(len(components) - 1):
            # Use deterministic selection instead of random for reproducibility
            node1 = min(components[i])
            node2 = min(components[i + 1])
            graph.add_edge(node1, node2)
        
        return graph


class PowerLawGenerator(BaseGraphGenerator):
    """Generator for power-law degree sequence graphs."""
    
    def generate(self, n: int, gamma: float = 2.5, seed: Optional[int] = None) -> nx.Graph:
        """Generate power-law graph with n nodes and exponent gamma."""
        # Set seed for numpy random functions if provided
        if seed is not None:
            np.random.seed(seed)
        
        # Generate power-law degree sequence
        degrees = self._generate_power_law_degrees(n, gamma)
        
        # Ensure degree sequence is graphical
        degrees = self._make_graphical(degrees)
        
        # Generate graph from degree sequence
        try:
            graph = nx.configuration_model(degrees, seed=seed)
            # Remove self-loops and multi-edges
            graph = nx.Graph(graph)
            graph.remove_edges_from(nx.selfloop_edges(graph))
        except nx.NetworkXError:
            # Fallback to BA graph if configuration model fails
            m = max(2, sum(degrees) // (2 * n))
            graph = nx.barabasi_albert_graph(n, m, seed=seed)
        
        return self._ensure_connected(graph)
    
    def sample_parameters(self, n: int, config: GraphGenerationConfig) -> Dict[str, Any]:
        """Sample gamma parameter for power-law graph."""
        gamma = random.uniform(config.pl_gamma_min, config.pl_gamma_max)
        return {'gamma': gamma}
    
    def _generate_power_law_degrees(self, n: int, gamma: float) -> List[int]:
        """Generate power-law degree sequence."""
        degrees = []
        for i in range(1, n + 1):
            degree = int(np.random.pareto(gamma - 1) * 2) + 1
            degrees.append(min(degree, n - 1))
        return degrees
    
    def _make_graphical(self, degrees: List[int]) -> List[int]:
        """Ensure degree sequence is graphical (Erdős-Gallai theorem)."""
        degrees = sorted(degrees, reverse=True)
        n = len(degrees)
        
        # Make sum even
        if sum(degrees) % 2 == 1:
            degrees[-1] += 1
        
        # Apply Erdős-Gallai conditions
        for k in range(n):
            left_sum = sum(degrees[:k+1])
            right_sum = k * (k + 1) + sum(min(degrees[i], k + 1) for i in range(k + 1, n))
            
            if left_sum > right_sum:
                # Reduce degrees to satisfy condition
                excess = left_sum - right_sum
                for i in range(k + 1):
                    if excess <= 0:
                        break
                    reduction = min(degrees[i] - 1, excess)
                    degrees[i] -= reduction
                    excess -= reduction
        
        return [max(1, d) for d in degrees]  # Ensure minimum degree of 1
    
    def _ensure_connected(self, graph: nx.Graph) -> nx.Graph:
        """Ensure graph is connected by adding edges if necessary."""
        if nx.is_connected(graph):
            return graph
        
        # Connect components by adding edges between them
        components = list(nx.connected_components(graph))
        # Sort components by their smallest node to ensure deterministic order
        components = sorted(components, key=lambda comp: min(comp))
        
        for i in range(len(components) - 1):
            # Use deterministic selection instead of random for reproducibility
            node1 = min(components[i])
            node2 = min(components[i + 1])
            graph.add_edge(node1, node2)
        
        return graph


class SmallWorldGenerator(BaseGraphGenerator):
    """Generator for small-world (Watts-Strogatz) graphs."""
    
    def generate(self, n: int, k: int = 6, p: float = 0.2, seed: Optional[int] = None) -> nx.Graph:
        """Generate small-world graph with n nodes, k neighbors, and rewiring probability p."""
        if k >= n:
            k = max(2, n - 1)
        if k % 2 == 1:
            k -= 1  # k must be even for watts_strogatz_graph
        
        graph = nx.watts_strogatz_graph(n, k, p, seed=seed)
        return graph  # Small-world graphs are always connected
    
    def sample_parameters(self, n: int, config: GraphGenerationConfig) -> Dict[str, Any]:
        """Sample k and p parameters for small-world graph."""
        k = random.randint(config.sw_k_min, min(config.sw_k_max, n - 1))
        if k % 2 == 1:
            k -= 1  # Ensure k is even
        k = max(2, k)
        
        p = random.uniform(config.sw_p_min, config.sw_p_max)
        return {'k': k, 'p': p}


class GraphValidator:
    """Validator for checking graph quality and constraints."""
    
    def __init__(self, config: GraphGenerationConfig):
        self.config = config
    
    def validate(self, graph: nx.Graph) -> Tuple[bool, List[str]]:
        """
        Validate graph against quality constraints.
        
        Returns:
            (is_valid, error_messages)
        """
        errors = []
        
        # Check basic constraints
        num_nodes = graph.number_of_nodes()
        num_edges = graph.number_of_edges()
        
        if num_nodes < self.config.min_nodes:
            errors.append(f"Too few nodes: {num_nodes} < {self.config.min_nodes}")
        
        if num_nodes > self.config.max_nodes:
            errors.append(f"Too many nodes: {num_nodes} > {self.config.max_nodes}")
        
        if num_edges < self.config.min_edges:
            errors.append(f"Too few edges: {num_edges} < {self.config.min_edges}")
        
        if num_edges > self.config.max_edges:
            errors.append(f"Too many edges: {num_edges} > {self.config.max_edges}")
        
        # Check connectivity
        num_components = nx.number_connected_components(graph)
        if num_components < self.config.min_components:
            errors.append(f"Too few components: {num_components} < {self.config.min_components}")
        
        if num_components > self.config.max_components:
            errors.append(f"Too many components: {num_components} > {self.config.max_components}")
        
        # Check for self-loops and multi-edges
        if nx.number_of_selfloops(graph) > 0:
            errors.append("Graph contains self-loops")
        
        # Check for isolated nodes
        isolated_nodes = list(nx.isolates(graph))
        if isolated_nodes:
            errors.append(f"Graph contains {len(isolated_nodes)} isolated nodes")
        
        return len(errors) == 0, errors
    
    def repair_graph(self, graph: nx.Graph) -> nx.Graph:
        """Attempt to repair common graph issues."""
        # Remove self-loops
        graph.remove_edges_from(nx.selfloop_edges(graph))
        
        # Remove isolated nodes
        isolated_nodes = list(nx.isolates(graph))
        graph.remove_nodes_from(isolated_nodes)
        
        # Relabel nodes to be consecutive starting from 0
        graph = nx.convert_node_labels_to_integers(graph, first_label=0)
        
        return graph


class GraphGenerator:
    """
    Main graph generator class supporting multiple graph types and batch generation.
    """
    
    def __init__(self, config: Optional[GraphGenerationConfig] = None, seed: Optional[int] = None):
        """
        Initialize graph generator.
        
        Args:
            config: Configuration for graph generation parameters
            seed: Random seed for reproducible generation
        """
        self.config = config or GraphGenerationConfig()
        self.validator = GraphValidator(self.config)
        
        # Initialize specific generators
        self.generators = {
            'barabasi_albert': BarabasiAlbertGenerator(),
            'erdos_renyi': ErdosRenyiGenerator(),
            'power_law': PowerLawGenerator(),
            'small_world': SmallWorldGenerator()
        }
        
        # Initialize curriculum and adaptive managers
        self.curriculum_manager = CurriculumManager(self.config)
        self.adaptive_manager = AdaptiveManager(self.config)
        
        # Initialize validation set if needed
        self.validation_set: Optional[ValidationGraphSet] = None
        
        # Set random seed
        if seed is not None:
            self.set_seed(seed)
        
        logger.info(f"Initialized GraphGenerator with config: {self.config}")
    
    def set_seed(self, seed: int):
        """Set random seed for reproducible generation."""
        self._current_seed = seed
        random.seed(seed)
        np.random.seed(seed)
        logger.info(f"Set random seed to {seed}")
    
    def generate_single(self, 
                       graph_type: Optional[str] = None, 
                       num_nodes: Optional[int] = None,
                       **kwargs) -> Tuple[nx.Graph, GraphMetrics]:
        """
        Generate a single graph.
        
        Args:
            graph_type: Type of graph to generate ('barabasi_albert', 'erdos_renyi', 
                       'power_law', 'small_world'). If None, randomly selected.
            num_nodes: Number of nodes. If None, randomly sampled from config range.
            **kwargs: Additional parameters for specific generators
        
        Returns:
            (graph, metrics): Generated graph and its metrics
        """
        # Select graph type
        if graph_type is None:
            graph_type = self._sample_graph_type()
        
        if graph_type not in self.generators:
            raise ValueError(f"Unknown graph type: {graph_type}")
        
        # Sample number of nodes
        if num_nodes is None:
            num_nodes = random.randint(self.config.min_nodes, self.config.max_nodes)
        
        # Get generator and sample parameters
        generator = self.generators[graph_type]
        params = generator.sample_parameters(num_nodes, self.config)
        params.update(kwargs)  # Override with user-provided parameters
        
        # Generate graph
        max_attempts = 5
        for attempt in range(max_attempts):
            try:
                # Pass seed if available
                if hasattr(self, '_current_seed') and self._current_seed is not None:
                    params['seed'] = self._current_seed
                
                graph = generator.generate(num_nodes, **params)
                
                # Validate and repair if necessary
                is_valid, errors = self.validator.validate(graph)
                if not is_valid:
                    logger.warning(f"Generated graph failed validation (attempt {attempt + 1}): {errors}")
                    graph = self.validator.repair_graph(graph)
                    is_valid, errors = self.validator.validate(graph)
                
                if is_valid:
                    metrics = GraphMetrics.from_graph(graph)
                    logger.debug(f"Generated {graph_type} graph: {metrics.num_nodes} nodes, "
                               f"{metrics.num_edges} edges, connected={metrics.is_connected}")
                    return graph, metrics
                
            except Exception as e:
                logger.warning(f"Graph generation failed (attempt {attempt + 1}): {e}")
        
        # Fallback to simple connected graph
        logger.warning(f"Failed to generate valid {graph_type} graph, using fallback")
        return self._generate_fallback_graph(num_nodes)
    
    def generate_batch(self, 
                      batch_size: int,
                      graph_types: Optional[List[str]] = None,
                      node_range: Optional[Tuple[int, int]] = None) -> List[Tuple[nx.Graph, GraphMetrics]]:
        """
        Generate a batch of graphs.
        
        Args:
            batch_size: Number of graphs to generate
            graph_types: List of graph types to sample from. If None, uses all types.
            node_range: (min_nodes, max_nodes) range. If None, uses config range.
        
        Returns:
            List of (graph, metrics) tuples
        """
        if node_range is not None:
            original_min, original_max = self.config.min_nodes, self.config.max_nodes
            self.config.min_nodes, self.config.max_nodes = node_range
        
        try:
            graphs = []
            for i in range(batch_size):
                graph_type = None
                if graph_types is not None:
                    graph_type = random.choice(graph_types)
                
                graph, metrics = self.generate_single(graph_type=graph_type)
                graphs.append((graph, metrics))
            
            logger.info(f"Generated batch of {batch_size} graphs")
            return graphs
        
        finally:
            if node_range is not None:
                self.config.min_nodes, self.config.max_nodes = original_min, original_max
    
    def _sample_graph_type(self) -> str:
        """Sample graph type based on configured weights."""
        types = list(self.config.graph_type_weights.keys())
        weights = list(self.config.graph_type_weights.values())
        return random.choices(types, weights=weights)[0]
    
    def _generate_fallback_graph(self, num_nodes: int) -> Tuple[nx.Graph, GraphMetrics]:
        """Generate a simple connected graph as fallback."""
        # Create a cycle graph and add some random edges
        graph = nx.cycle_graph(num_nodes)
        
        # Add some random edges to make it more interesting
        num_extra_edges = random.randint(0, num_nodes // 2)
        for _ in range(num_extra_edges):
            u, v = random.sample(range(num_nodes), 2)
            graph.add_edge(u, v)
        
        metrics = GraphMetrics.from_graph(graph)
        logger.info(f"Generated fallback graph: {metrics.num_nodes} nodes, {metrics.num_edges} edges")
        return graph, metrics
    
    def get_statistics(self, graphs: List[Tuple[nx.Graph, GraphMetrics]]) -> Dict[str, Any]:
        """Calculate statistics for a batch of generated graphs."""
        if not graphs:
            return {}
        
        metrics_list = [metrics for _, metrics in graphs]
        
        stats = {
            'count': len(graphs),
            'nodes': {
                'mean': np.mean([m.num_nodes for m in metrics_list]),
                'std': np.std([m.num_nodes for m in metrics_list]),
                'min': min(m.num_nodes for m in metrics_list),
                'max': max(m.num_nodes for m in metrics_list)
            },
            'edges': {
                'mean': np.mean([m.num_edges for m in metrics_list]),
                'std': np.std([m.num_edges for m in metrics_list]),
                'min': min(m.num_edges for m in metrics_list),
                'max': max(m.num_edges for m in metrics_list)
            },
            'density': {
                'mean': np.mean([m.density for m in metrics_list]),
                'std': np.std([m.density for m in metrics_list]),
                'min': min(m.density for m in metrics_list),
                'max': max(m.density for m in metrics_list)
            },
            'clustering': {
                'mean': np.mean([m.clustering_coefficient for m in metrics_list]),
                'std': np.std([m.clustering_coefficient for m in metrics_list]),
                'min': min(m.clustering_coefficient for m in metrics_list),
                'max': max(m.clustering_coefficient for m in metrics_list)
            },
            'connected_fraction': sum(1 for m in metrics_list if m.is_connected) / len(metrics_list)
        }
        
        return stats
    
    def generate_with_curriculum(self, 
                                batch_size: int,
                                **kwargs) -> List[Tuple[nx.Graph, GraphMetrics, DifficultyMetrics]]:
        """
        Generate graphs using curriculum learning.
        
        Args:
            batch_size: Number of graphs to generate
            **kwargs: Additional parameters for generation
        
        Returns:
            List of (graph, metrics, difficulty) tuples
        """
        # Get current curriculum difficulty range
        min_nodes, max_nodes = self.curriculum_manager.get_current_difficulty_range()
        
        # Generate graphs within curriculum range
        graphs = []
        for _ in range(batch_size):
            num_nodes = random.randint(min_nodes, max_nodes)
            graph, metrics = self.generate_single(num_nodes=num_nodes, **kwargs)
            difficulty = DifficultyMetrics.from_graph(graph)
            graphs.append((graph, metrics, difficulty))
        
        return graphs
    
    def generate_with_adaptation(self, 
                                batch_size: int,
                                **kwargs) -> List[Tuple[nx.Graph, GraphMetrics, DifficultyMetrics]]:
        """
        Generate graphs using adaptive difficulty adjustment.
        
        Args:
            batch_size: Number of graphs to generate
            **kwargs: Additional parameters for generation
        
        Returns:
            List of (graph, metrics, difficulty) tuples
        """
        difficulty_bias = self.adaptive_manager.get_difficulty_adjustment()
        
        graphs = []
        for _ in range(batch_size):
            # Adjust node range based on difficulty bias
            base_min, base_max = self.config.min_nodes, self.config.max_nodes
            range_size = base_max - base_min
            
            if difficulty_bias < 0:  # Easier graphs
                adjusted_min = base_min
                adjusted_max = base_min + int(range_size * (1 + difficulty_bias))
            else:  # Harder graphs
                adjusted_min = base_min + int(range_size * difficulty_bias)
                adjusted_max = base_max
            
            # Ensure valid range
            adjusted_min = max(adjusted_min, 10)
            adjusted_max = max(adjusted_max, adjusted_min + 10)
            
            num_nodes = random.randint(adjusted_min, adjusted_max)
            graph, metrics = self.generate_single(num_nodes=num_nodes, **kwargs)
            difficulty = DifficultyMetrics.from_graph(graph)
            graphs.append((graph, metrics, difficulty))
        
        return graphs
    
    def advance_curriculum(self):
        """Advance curriculum to next difficulty level."""
        self.curriculum_manager.advance_curriculum()
    
    def record_performance(self, 
                          graph_id: str, 
                          difficulty: float, 
                          success: bool, 
                          reward: float, 
                          steps_taken: int):
        """Record model performance for adaptive generation."""
        self.adaptive_manager.record_performance(
            graph_id, difficulty, success, reward, steps_taken
        )
    
    def get_validation_set(self, num_graphs: int = 100) -> ValidationGraphSet:
        """Get or create validation graph set."""
        if self.validation_set is None or len(self.validation_set.graphs) != num_graphs:
            self.validation_set = ValidationGraphSet(self, num_graphs)
        return self.validation_set
    
    def get_curriculum_progress(self) -> float:
        """Get current curriculum progress."""
        return self.curriculum_manager.get_curriculum_progress()
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get adaptive generation performance statistics."""
        return self.adaptive_manager.get_performance_stats()
    
    def get_difficulty_range(self) -> Tuple[int, int]:
        """Get current difficulty range based on curriculum and adaptation."""
        if self.config.curriculum_enabled:
            return self.curriculum_manager.get_current_difficulty_range()
        else:
            return self.config.min_nodes, self.config.max_nodes
