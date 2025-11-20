"""
Tests for curriculum learning and adaptive generation functionality.
"""

import unittest
import networkx as nx
import numpy as np
from src.utils.graph_generator import (
    GraphGenerator,
    GraphGenerationConfig,
    DifficultyMetrics,
    CurriculumManager,
    AdaptiveManager,
    ValidationGraphSet,
    PerformanceRecord
)


class TestDifficultyMetrics(unittest.TestCase):
    """Test DifficultyMetrics calculation."""
    
    def test_difficulty_from_simple_graph(self):
        """Test difficulty calculation for simple graph."""
        # Create a simple path graph (low difficulty)
        graph = nx.path_graph(10)
        difficulty = DifficultyMetrics.from_graph(graph)
        
        self.assertGreaterEqual(difficulty.robustness, 0.0)
        self.assertLessEqual(difficulty.robustness, 1.0)
        self.assertGreaterEqual(difficulty.overall_difficulty, 0.0)
        self.assertLessEqual(difficulty.overall_difficulty, 1.0)
    
    def test_difficulty_from_dense_graph(self):
        """Test difficulty calculation for dense graph."""
        # Create a complete graph (high difficulty)
        graph = nx.complete_graph(10)
        difficulty = DifficultyMetrics.from_graph(graph)
        
        # Complete graph should have high robustness
        self.assertGreater(difficulty.robustness, 0.5)
        self.assertGreater(difficulty.overall_difficulty, 0.3)
    
    def test_difficulty_from_empty_graph(self):
        """Test difficulty calculation for empty graph."""
        graph = nx.Graph()
        difficulty = DifficultyMetrics.from_graph(graph)
        
        self.assertEqual(difficulty.robustness, 0.0)
        self.assertEqual(difficulty.overall_difficulty, 0.0)


class TestCurriculumManager(unittest.TestCase):
    """Test CurriculumManager functionality."""
    
    def setUp(self):
        self.config = GraphGenerationConfig(
            curriculum_enabled=True,
            curriculum_start_nodes=20,
            curriculum_end_nodes=100,
            curriculum_steps=5,
            min_nodes=30,
            max_nodes=120
        )
        self.manager = CurriculumManager(self.config)
    
    def test_initial_difficulty_range(self):
        """Test initial curriculum difficulty range."""
        min_nodes, max_nodes = self.manager.get_current_difficulty_range()
        
        # Should start with small graphs
        self.assertEqual(min_nodes, 20)
        self.assertLessEqual(max_nodes, 30)
    
    def test_curriculum_progression(self):
        """Test curriculum progression through steps."""
        initial_min, initial_max = self.manager.get_current_difficulty_range()
        
        # Advance curriculum
        self.manager.advance_curriculum()
        new_min, new_max = self.manager.get_current_difficulty_range()
        
        # Should progress towards larger graphs
        self.assertGreaterEqual(new_max, initial_max)
    
    def test_curriculum_progress_tracking(self):
        """Test curriculum progress tracking."""
        self.assertEqual(self.manager.get_curriculum_progress(), 0.0)
        
        # Advance halfway
        for _ in range(self.config.curriculum_steps // 2):
            self.manager.advance_curriculum()
        
        progress = self.manager.get_curriculum_progress()
        self.assertGreater(progress, 0.0)
        self.assertLess(progress, 1.0)
        
        # Complete curriculum
        for _ in range(self.config.curriculum_steps):
            self.manager.advance_curriculum()
        
        self.assertEqual(self.manager.get_curriculum_progress(), 1.0)
    
    def test_disabled_curriculum(self):
        """Test behavior when curriculum is disabled."""
        config = GraphGenerationConfig(curriculum_enabled=False)
        manager = CurriculumManager(config)
        
        min_nodes, max_nodes = manager.get_current_difficulty_range()
        self.assertEqual(min_nodes, config.min_nodes)
        self.assertEqual(max_nodes, config.max_nodes)


class TestAdaptiveManager(unittest.TestCase):
    """Test AdaptiveManager functionality."""
    
    def setUp(self):
        self.config = GraphGenerationConfig(
            adaptive_enabled=True,
            performance_window=10,
            min_success_rate=0.3,
            max_success_rate=0.8,
            difficulty_adjustment_rate=0.1
        )
        self.manager = AdaptiveManager(self.config)
    
    def test_performance_recording(self):
        """Test performance recording."""
        self.manager.record_performance("graph_1", 0.5, True, 1.0, 10)
        
        stats = self.manager.get_performance_stats()
        self.assertIn('success_rate', stats)
        self.assertEqual(stats['success_rate'], 1.0)
    
    def test_difficulty_adjustment_easy(self):
        """Test difficulty adjustment when performance is too good."""
        # Record many successful episodes
        for i in range(20):
            self.manager.record_performance(f"graph_{i}", 0.5, True, 1.0, 10)
        
        # Should bias towards harder graphs
        adjustment = self.manager.get_difficulty_adjustment()
        self.assertGreater(adjustment, 0.0)
    
    def test_difficulty_adjustment_hard(self):
        """Test difficulty adjustment when performance is too poor."""
        # Record many failed episodes
        for i in range(20):
            self.manager.record_performance(f"graph_{i}", 0.5, False, 0.0, 50)
        
        # Should bias towards easier graphs
        adjustment = self.manager.get_difficulty_adjustment()
        self.assertLess(adjustment, 0.0)
    
    def test_disabled_adaptive(self):
        """Test behavior when adaptive generation is disabled."""
        config = GraphGenerationConfig(adaptive_enabled=False)
        manager = AdaptiveManager(config)
        
        # Record performance
        manager.record_performance("graph_1", 0.5, False, 0.0, 50)
        
        # Should not adjust difficulty
        self.assertEqual(manager.get_difficulty_adjustment(), 0.0)


class TestValidationGraphSet(unittest.TestCase):
    """Test ValidationGraphSet functionality."""
    
    def setUp(self):
        config = GraphGenerationConfig(min_nodes=20, max_nodes=40)
        self.generator = GraphGenerator(config, seed=42)
    
    def test_validation_set_creation(self):
        """Test validation set creation."""
        validation_set = ValidationGraphSet(self.generator, num_graphs=20, seed=123)
        
        graphs = validation_set.get_graphs()
        self.assertEqual(len(graphs), 20)
        
        # Check that all graphs have difficulty metrics
        for graph, metrics, difficulty in graphs:
            self.assertIsInstance(graph, nx.Graph)
            self.assertIsNotNone(difficulty)
            self.assertGreaterEqual(difficulty.overall_difficulty, 0.0)
    
    def test_validation_set_reproducibility(self):
        """Test validation set reproducibility."""
        set1 = ValidationGraphSet(self.generator, num_graphs=10, seed=456)
        set2 = ValidationGraphSet(self.generator, num_graphs=10, seed=456)
        
        graphs1 = set1.get_graphs()
        graphs2 = set2.get_graphs()
        
        # Should have same number of graphs
        self.assertEqual(len(graphs1), len(graphs2))
        
        # Should have same graph sizes (due to same seed)
        sizes1 = [g.number_of_nodes() for g, _, _ in graphs1]
        sizes2 = [g.number_of_nodes() for g, _, _ in graphs2]
        self.assertEqual(sizes1, sizes2)
    
    def test_validation_set_difficulty_filtering(self):
        """Test filtering validation graphs by difficulty."""
        validation_set = ValidationGraphSet(self.generator, num_graphs=20, seed=789)
        
        # Get graphs in middle difficulty range
        filtered_graphs = validation_set.get_graphs_by_difficulty(0.3, 0.7)
        
        # Check that all returned graphs are in the specified range
        for graph, metrics, difficulty in filtered_graphs:
            self.assertGreaterEqual(difficulty.overall_difficulty, 0.3)
            self.assertLessEqual(difficulty.overall_difficulty, 0.7)
    
    def test_validation_set_statistics(self):
        """Test validation set statistics."""
        validation_set = ValidationGraphSet(self.generator, num_graphs=15, seed=101)
        
        stats = validation_set.get_statistics()
        
        self.assertIn('count', stats)
        self.assertIn('difficulty', stats)
        self.assertIn('nodes', stats)
        self.assertEqual(stats['count'], 15)


class TestGraphGeneratorEnhanced(unittest.TestCase):
    """Test enhanced GraphGenerator with curriculum and adaptive features."""
    
    def setUp(self):
        self.config = GraphGenerationConfig(
            min_nodes=20,
            max_nodes=60,
            curriculum_enabled=True,
            curriculum_start_nodes=15,
            curriculum_end_nodes=80,
            curriculum_steps=5,
            adaptive_enabled=True
        )
        self.generator = GraphGenerator(self.config, seed=42)
    
    def test_curriculum_generation(self):
        """Test curriculum-based graph generation."""
        graphs = self.generator.generate_with_curriculum(5)
        
        self.assertEqual(len(graphs), 5)
        
        # Check that all graphs have difficulty metrics
        for graph, metrics, difficulty in graphs:
            self.assertIsInstance(graph, nx.Graph)
            self.assertIsNotNone(difficulty)
    
    def test_adaptive_generation(self):
        """Test adaptive graph generation."""
        # Record some performance first
        self.generator.record_performance("test_1", 0.5, True, 1.0, 10)
        
        graphs = self.generator.generate_with_adaptation(3)
        
        self.assertEqual(len(graphs), 3)
        
        # Check that all graphs have difficulty metrics
        for graph, metrics, difficulty in graphs:
            self.assertIsInstance(graph, nx.Graph)
            self.assertIsNotNone(difficulty)
    
    def test_curriculum_advancement(self):
        """Test curriculum advancement."""
        initial_progress = self.generator.get_curriculum_progress()
        self.assertEqual(initial_progress, 0.0)
        
        self.generator.advance_curriculum()
        new_progress = self.generator.get_curriculum_progress()
        self.assertGreater(new_progress, initial_progress)
    
    def test_performance_recording(self):
        """Test performance recording and statistics."""
        # Record some performance
        self.generator.record_performance("test_1", 0.5, True, 1.0, 10)
        self.generator.record_performance("test_2", 0.6, False, 0.2, 25)
        
        stats = self.generator.get_performance_stats()
        
        self.assertIn('success_rate', stats)
        self.assertIn('avg_reward', stats)
        self.assertIn('difficulty_bias', stats)
    
    def test_validation_set_integration(self):
        """Test validation set integration."""
        validation_set = self.generator.get_validation_set(num_graphs=10)
        
        graphs = validation_set.get_graphs()
        self.assertEqual(len(graphs), 10)
        
        # Test getting same validation set
        validation_set2 = self.generator.get_validation_set(num_graphs=10)
        self.assertIs(validation_set, validation_set2)  # Should be same object
    
    def test_difficulty_range_tracking(self):
        """Test difficulty range tracking."""
        min_nodes, max_nodes = self.generator.get_difficulty_range()
        
        # Should be within curriculum range initially
        self.assertGreaterEqual(min_nodes, 10)
        self.assertLessEqual(max_nodes, 100)


if __name__ == '__main__':
    unittest.main()