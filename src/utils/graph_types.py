"""
Data types and utility classes for graph generation.

This module contains dataclasses and utility classes used by the graph generator.
"""

import time
import numpy as np
import networkx as nx
from typing import List, Dict, Any, Tuple, Optional, Deque
from dataclasses import dataclass
from collections import deque
import logging

logger = logging.getLogger(__name__)


@dataclass
class GraphGenerationConfig:
    """Configuration for graph generation parameters."""
    
    # Graph size parameters
    min_nodes: int = 30
    max_nodes: int = 120
    
    # Barabási-Albert parameters
    ba_m_min: int = 2
    ba_m_max: int = 5
    
    # Erdős-Rényi parameters
    er_p_min: float = 0.05
    er_p_max: float = 0.15
    
    # Power-Law parameters
    pl_gamma_min: float = 2.1
    pl_gamma_max: float = 3.5
    
    # Small-World parameters
    sw_k_min: int = 4
    sw_k_max: int = 10
    sw_p_min: float = 0.1
    sw_p_max: float = 0.3
    
    # Generation weights for different graph types
    graph_type_weights: Dict[str, float] = None
    
    # Quality validation parameters
    min_edges: int = 10
    max_edges: int = 10000
    min_components: int = 1
    max_components: int = 1  # Only connected graphs
    
    # Curriculum learning parameters
    curriculum_enabled: bool = False
    curriculum_start_nodes: int = 20
    curriculum_end_nodes: int = 200
    curriculum_steps: int = 10
    curriculum_difficulty_increase: float = 0.1
    
    # Adaptive generation parameters
    adaptive_enabled: bool = False
    performance_window: int = 100  # Number of episodes to consider for adaptation
    difficulty_adjustment_rate: float = 0.05
    min_success_rate: float = 0.3
    max_success_rate: float = 0.8
    
    def __post_init__(self):
        if self.graph_type_weights is None:
            self.graph_type_weights = {
                'barabasi_albert': 0.3,
                'erdos_renyi': 0.3,
                'power_law': 0.2,
                'small_world': 0.2
            }


@dataclass
class GraphMetrics:
    """Metrics for evaluating generated graph quality."""
    
    num_nodes: int
    num_edges: int
    num_components: int
    largest_component_size: int
    average_degree: float
    clustering_coefficient: float
    density: float
    is_connected: bool
    diameter: Optional[int] = None
    
    @classmethod
    def from_graph(cls, graph: nx.Graph) -> 'GraphMetrics':
        """Calculate metrics from a NetworkX graph."""
        num_nodes = graph.number_of_nodes()
        num_edges = graph.number_of_edges()
        
        # Component analysis
        components = list(nx.connected_components(graph))
        num_components = len(components)
        largest_component_size = len(max(components, key=len)) if components else 0
        is_connected = num_components == 1
        
        # Basic metrics
        average_degree = 2 * num_edges / num_nodes if num_nodes > 0 else 0
        clustering_coefficient = nx.average_clustering(graph)
        density = nx.density(graph)
        
        # Diameter (only for connected graphs)
        diameter = None
        if is_connected and num_nodes > 1:
            try:
                diameter = nx.diameter(graph)
            except nx.NetworkXError:
                diameter = None
        
        return cls(
            num_nodes=num_nodes,
            num_edges=num_edges,
            num_components=num_components,
            largest_component_size=largest_component_size,
            average_degree=average_degree,
            clustering_coefficient=clustering_coefficient,
            density=density,
            is_connected=is_connected,
            diameter=diameter
        )


@dataclass
class DifficultyMetrics:
    """Metrics for assessing graph difficulty for network dismantling."""
    
    robustness: float  # Resistance to random node removal
    structural_complexity: float  # Based on clustering, diameter, etc.
    size_complexity: float  # Based on number of nodes and edges
    overall_difficulty: float  # Combined difficulty score
    
    @classmethod
    def from_graph(cls, graph: nx.Graph) -> 'DifficultyMetrics':
        """Calculate difficulty metrics from a NetworkX graph."""
        num_nodes = graph.number_of_nodes()
        num_edges = graph.number_of_edges()
        
        if num_nodes == 0:
            return cls(0.0, 0.0, 0.0, 0.0)
        
        # Robustness: measure resistance to random removal
        # Higher connectivity and redundancy = higher robustness
        density = nx.density(graph)
        avg_clustering = nx.average_clustering(graph)
        
        # Calculate robustness based on connectivity
        robustness = (density + avg_clustering) / 2.0
        
        # Structural complexity: based on graph properties
        try:
            diameter = nx.diameter(graph) if nx.is_connected(graph) else 0
            avg_path_length = nx.average_shortest_path_length(graph) if nx.is_connected(graph) else 0
        except:
            diameter = 0
            avg_path_length = 0
        
        # Normalize structural metrics
        structural_complexity = (avg_clustering + min(diameter / num_nodes, 1.0)) / 2.0
        
        # Size complexity: larger graphs are generally harder
        size_complexity = min(num_nodes / 200.0, 1.0)  # Normalize to [0, 1]
        
        # Overall difficulty: weighted combination
        overall_difficulty = (
            0.4 * robustness + 
            0.3 * structural_complexity + 
            0.3 * size_complexity
        )
        
        return cls(
            robustness=robustness,
            structural_complexity=structural_complexity,
            size_complexity=size_complexity,
            overall_difficulty=overall_difficulty
        )


@dataclass
class PerformanceRecord:
    """Record of model performance on a specific graph."""
    
    graph_id: str
    difficulty: float
    success: bool  # Whether the task was completed successfully
    reward: float  # Final reward achieved
    steps_taken: int  # Number of steps to complete
    timestamp: Optional[float] = None  # When this performance was recorded
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()


class CurriculumManager:
    """Manages curriculum learning for progressive difficulty increase."""
    
    def __init__(self, config: GraphGenerationConfig):
        self.config = config
        self.current_step = 0
        self.total_steps = config.curriculum_steps
        self.start_nodes = config.curriculum_start_nodes
        self.end_nodes = config.curriculum_end_nodes
        
    def get_current_difficulty_range(self) -> Tuple[int, int]:
        """Get current node range based on curriculum progress."""
        if not self.config.curriculum_enabled:
            return self.config.min_nodes, self.config.max_nodes
        
        # Linear progression from start to end nodes
        progress = min(self.current_step / self.total_steps, 1.0)
        
        current_min = int(self.start_nodes + progress * (self.config.min_nodes - self.start_nodes))
        current_max = int(self.start_nodes + progress * (self.end_nodes - self.start_nodes))
        
        # Ensure reasonable range
        current_min = max(current_min, 10)
        current_max = max(current_max, current_min + 10)
        
        return current_min, current_max
    
    def advance_curriculum(self):
        """Advance to next curriculum step."""
        if self.config.curriculum_enabled and self.current_step < self.total_steps:
            self.current_step += 1
            logger.info(f"Advanced curriculum to step {self.current_step}/{self.total_steps}")
    
    def get_curriculum_progress(self) -> float:
        """Get current curriculum progress as fraction [0, 1]."""
        if not self.config.curriculum_enabled:
            return 1.0
        return min(self.current_step / self.total_steps, 1.0)


class AdaptiveManager:
    """Manages adaptive graph generation based on model performance."""
    
    def __init__(self, config: GraphGenerationConfig):
        self.config = config
        self.performance_history: Deque[PerformanceRecord] = deque(maxlen=config.performance_window)
        self.current_difficulty_bias = 0.0  # Bias towards easier (-1) or harder (+1) graphs
        
    def record_performance(self, 
                          graph_id: str, 
                          difficulty: float, 
                          success: bool, 
                          reward: float, 
                          steps_taken: int):
        """Record model performance on a graph."""
        record = PerformanceRecord(
            graph_id=graph_id,
            difficulty=difficulty,
            success=success,
            reward=reward,
            steps_taken=steps_taken
        )
        self.performance_history.append(record)
        
        # Update difficulty bias based on recent performance
        self._update_difficulty_bias()
    
    def _update_difficulty_bias(self):
        """Update difficulty bias based on recent performance."""
        if not self.config.adaptive_enabled or len(self.performance_history) < 10:
            return
        
        # Calculate recent success rate
        recent_records = list(self.performance_history)[-50:]  # Last 50 episodes
        success_rate = sum(1 for r in recent_records if r.success) / len(recent_records)
        
        # Adjust difficulty bias
        if success_rate < self.config.min_success_rate:
            # Too hard, bias towards easier graphs
            self.current_difficulty_bias -= self.config.difficulty_adjustment_rate
        elif success_rate > self.config.max_success_rate:
            # Too easy, bias towards harder graphs
            self.current_difficulty_bias += self.config.difficulty_adjustment_rate
        
        # Clamp bias to reasonable range
        self.current_difficulty_bias = np.clip(self.current_difficulty_bias, -1.0, 1.0)
        
        logger.debug(f"Updated difficulty bias to {self.current_difficulty_bias:.3f} "
                    f"(success rate: {success_rate:.3f})")
    
    def get_difficulty_adjustment(self) -> float:
        """Get current difficulty adjustment factor."""
        return self.current_difficulty_bias
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get statistics about recent performance."""
        if not self.performance_history:
            return {}
        
        records = list(self.performance_history)
        return {
            'success_rate': sum(1 for r in records if r.success) / len(records),
            'avg_reward': np.mean([r.reward for r in records]),
            'avg_steps': np.mean([r.steps_taken for r in records]),
            'avg_difficulty': np.mean([r.difficulty for r in records]),
            'difficulty_bias': self.current_difficulty_bias
        }


class ValidationGraphSet:
    """Manages a fixed set of validation graphs for consistent evaluation."""
    
    def __init__(self, 
                 generator: 'GraphGenerator', 
                 num_graphs: int = 100, 
                 seed: int = 42):
        """
        Initialize validation graph set.
        
        Args:
            generator: Graph generator to use
            num_graphs: Number of validation graphs to generate
            seed: Seed for reproducible validation set
        """
        self.generator = generator
        self.num_graphs = num_graphs
        self.seed = seed
        self.graphs: List[Tuple[nx.Graph, GraphMetrics, DifficultyMetrics]] = []
        self._generate_validation_set()
    
    def _generate_validation_set(self):
        """Generate fixed validation graph set."""
        # Save current generator state
        original_seed = getattr(self.generator, '_current_seed', None)
        
        # Set validation seed
        self.generator.set_seed(self.seed)
        
        try:
            logger.info(f"Generating validation set of {self.num_graphs} graphs...")
            
            # Generate diverse validation graphs
            graphs_per_type = self.num_graphs // 4
            graph_types = ['barabasi_albert', 'erdos_renyi', 'power_law', 'small_world']
            
            for graph_type in graph_types:
                for i in range(graphs_per_type):
                    # Use different node sizes for diversity
                    node_size = 30 + (i * 90 // graphs_per_type)  # Range from 30 to 120
                    
                    graph, metrics = self.generator.generate_single(
                        graph_type=graph_type, 
                        num_nodes=node_size
                    )
                    
                    difficulty = DifficultyMetrics.from_graph(graph)
                    self.graphs.append((graph, metrics, difficulty))
            
            # Fill remaining slots with random graphs
            remaining = self.num_graphs - len(self.graphs)
            for _ in range(remaining):
                graph, metrics = self.generator.generate_single()
                difficulty = DifficultyMetrics.from_graph(graph)
                self.graphs.append((graph, metrics, difficulty))
            
            logger.info(f"Generated {len(self.graphs)} validation graphs")
            
        finally:
            # Restore original generator state
            if original_seed is not None:
                self.generator.set_seed(original_seed)
    
    def get_graphs(self) -> List[Tuple[nx.Graph, GraphMetrics, DifficultyMetrics]]:
        """Get all validation graphs."""
        return self.graphs.copy()
    
    def get_graphs_by_difficulty(self, 
                                min_difficulty: float = 0.0, 
                                max_difficulty: float = 1.0) -> List[Tuple[nx.Graph, GraphMetrics, DifficultyMetrics]]:
        """Get validation graphs within specified difficulty range."""
        return [
            (graph, metrics, difficulty) 
            for graph, metrics, difficulty in self.graphs
            if min_difficulty <= difficulty.overall_difficulty <= max_difficulty
        ]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the validation set."""
        if not self.graphs:
            return {}
        
        difficulties = [d.overall_difficulty for _, _, d in self.graphs]
        node_counts = [m.num_nodes for _, m, _ in self.graphs]
        
        return {
            'count': len(self.graphs),
            'difficulty': {
                'mean': np.mean(difficulties),
                'std': np.std(difficulties),
                'min': min(difficulties),
                'max': max(difficulties)
            },
            'nodes': {
                'mean': np.mean(node_counts),
                'std': np.std(node_counts),
                'min': min(node_counts),
                'max': max(node_counts)
            }
        }