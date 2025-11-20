"""
Evaluation components for PPO-based network dismantling.

This module contains:
- Real network evaluation pipeline
- Baseline method implementations
- Performance metrics and statistical analysis
- Comparison and reporting tools
"""

from .evaluator import RealNetworkEvaluator
from .graph_loader import GraphLoader, GraphPreprocessor
from .metrics import (
    PerformanceMetrics, StatisticalAnalysis, VisualizationTools, 
    ResultsExporter, DismantlingResult
)
from .baselines import (
    BaselineMethodManager, BaselineComparison,
    HighestDegreeAttack, BetweennessAttack, ClosenessAttack, 
    PageRankAttack, EigenvectorAttack, RandomAttack, 
    GreedyRobustnessAttack, DQNFinderInterface
)

__all__ = [
    'RealNetworkEvaluator',
    'GraphLoader', 'GraphPreprocessor',
    'PerformanceMetrics', 'StatisticalAnalysis', 'VisualizationTools', 
    'ResultsExporter', 'DismantlingResult',
    'BaselineMethodManager', 'BaselineComparison',
    'HighestDegreeAttack', 'BetweennessAttack', 'ClosenessAttack', 
    'PageRankAttack', 'EigenvectorAttack', 'RandomAttack', 
    'GreedyRobustnessAttack', 'DQNFinderInterface'
]