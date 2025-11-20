#!/usr/bin/env python3
"""
Demonstration of curriculum learning and adaptive generation features.

This script shows how to use the enhanced GraphGenerator with curriculum learning
and adaptive difficulty adjustment for training PPO network dismantling models.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.utils.graph_generator import GraphGenerator, GraphGenerationConfig

# Try to import matplotlib, but continue without it if not available
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def demonstrate_curriculum_learning():
    """Demonstrate curriculum learning progression."""
    print("=== Curriculum Learning Demonstration ===")
    
    # Configure curriculum learning
    config = GraphGenerationConfig(
        min_nodes=30,
        max_nodes=120,
        curriculum_enabled=True,
        curriculum_start_nodes=20,
        curriculum_end_nodes=100,
        curriculum_steps=10
    )
    
    generator = GraphGenerator(config, seed=42)
    
    # Track curriculum progression
    curriculum_data = []
    
    for step in range(12):  # Go beyond curriculum steps to show completion
        # Get current difficulty range
        min_nodes, max_nodes = generator.get_difficulty_range()
        progress = generator.get_curriculum_progress()
        
        # Generate some graphs at current difficulty
        graphs = generator.generate_with_curriculum(5)
        avg_nodes = np.mean([metrics.num_nodes for _, metrics, _ in graphs])
        avg_difficulty = np.mean([difficulty.overall_difficulty for _, _, difficulty in graphs])
        
        curriculum_data.append({
            'step': step,
            'progress': progress,
            'min_nodes': min_nodes,
            'max_nodes': max_nodes,
            'avg_nodes': avg_nodes,
            'avg_difficulty': avg_difficulty
        })
        
        print(f"Step {step:2d}: Progress={progress:.2f}, "
              f"Range=[{min_nodes:3d}, {max_nodes:3d}], "
              f"Avg Nodes={avg_nodes:.1f}, "
              f"Avg Difficulty={avg_difficulty:.3f}")
        
        # Advance curriculum
        generator.advance_curriculum()
    
    return curriculum_data


def demonstrate_adaptive_generation():
    """Demonstrate adaptive difficulty adjustment."""
    print("\n=== Adaptive Generation Demonstration ===")
    
    # Configure adaptive generation
    config = GraphGenerationConfig(
        min_nodes=30,
        max_nodes=100,
        adaptive_enabled=True,
        performance_window=20,
        min_success_rate=0.3,
        max_success_rate=0.7,
        difficulty_adjustment_rate=0.1
    )
    
    generator = GraphGenerator(config, seed=123)
    
    # Simulate training episodes with varying performance
    adaptive_data = []
    
    # Phase 1: Poor performance (should make graphs easier)
    print("\nPhase 1: Simulating poor performance...")
    for episode in range(25):
        # Generate graphs
        graphs = generator.generate_with_adaptation(3)
        avg_difficulty = np.mean([d.overall_difficulty for _, _, d in graphs])
        
        # Simulate poor performance
        success = np.random.random() < 0.2  # 20% success rate
        reward = np.random.uniform(0.1, 0.3) if success else np.random.uniform(0.0, 0.1)
        steps = np.random.randint(40, 60) if not success else np.random.randint(15, 25)
        
        # Record performance
        generator.record_performance(f"episode_{episode}", avg_difficulty, success, reward, steps)
        
        # Get stats
        stats = generator.get_performance_stats()
        
        if episode % 5 == 0:
            adaptive_data.append({
                'episode': episode,
                'phase': 'poor',
                'success_rate': stats.get('success_rate', 0),
                'difficulty_bias': stats.get('difficulty_bias', 0),
                'avg_difficulty': avg_difficulty
            })
            
            print(f"Episode {episode:2d}: Success Rate={stats.get('success_rate', 0):.2f}, "
                  f"Difficulty Bias={stats.get('difficulty_bias', 0):.3f}, "
                  f"Avg Difficulty={avg_difficulty:.3f}")
    
    # Phase 2: Good performance (should make graphs harder)
    print("\nPhase 2: Simulating good performance...")
    for episode in range(25, 50):
        # Generate graphs
        graphs = generator.generate_with_adaptation(3)
        avg_difficulty = np.mean([d.overall_difficulty for _, _, d in graphs])
        
        # Simulate good performance
        success = np.random.random() < 0.9  # 90% success rate
        reward = np.random.uniform(0.7, 1.0) if success else np.random.uniform(0.3, 0.5)
        steps = np.random.randint(10, 20) if success else np.random.randint(25, 35)
        
        # Record performance
        generator.record_performance(f"episode_{episode}", avg_difficulty, success, reward, steps)
        
        # Get stats
        stats = generator.get_performance_stats()
        
        if episode % 5 == 0:
            adaptive_data.append({
                'episode': episode,
                'phase': 'good',
                'success_rate': stats.get('success_rate', 0),
                'difficulty_bias': stats.get('difficulty_bias', 0),
                'avg_difficulty': avg_difficulty
            })
            
            print(f"Episode {episode:2d}: Success Rate={stats.get('success_rate', 0):.2f}, "
                  f"Difficulty Bias={stats.get('difficulty_bias', 0):.3f}, "
                  f"Avg Difficulty={avg_difficulty:.3f}")
    
    return adaptive_data


def demonstrate_validation_set():
    """Demonstrate validation graph set functionality."""
    print("\n=== Validation Set Demonstration ===")
    
    config = GraphGenerationConfig(min_nodes=20, max_nodes=80)
    generator = GraphGenerator(config, seed=456)
    
    # Create validation set
    validation_set = generator.get_validation_set(num_graphs=50)
    
    # Get statistics
    stats = validation_set.get_statistics()
    print(f"Validation set created with {stats['count']} graphs")
    print(f"Node count: mean={stats['nodes']['mean']:.1f}, "
          f"std={stats['nodes']['std']:.1f}, "
          f"range=[{stats['nodes']['min']}, {stats['nodes']['max']}]")
    print(f"Difficulty: mean={stats['difficulty']['mean']:.3f}, "
          f"std={stats['difficulty']['std']:.3f}, "
          f"range=[{stats['difficulty']['min']:.3f}, {stats['difficulty']['max']:.3f}]")
    
    # Test difficulty filtering
    easy_graphs = validation_set.get_graphs_by_difficulty(0.0, 0.3)
    medium_graphs = validation_set.get_graphs_by_difficulty(0.3, 0.7)
    hard_graphs = validation_set.get_graphs_by_difficulty(0.7, 1.0)
    
    print(f"\nDifficulty distribution:")
    print(f"Easy graphs (0.0-0.3): {len(easy_graphs)}")
    print(f"Medium graphs (0.3-0.7): {len(medium_graphs)}")
    print(f"Hard graphs (0.7-1.0): {len(hard_graphs)}")
    
    # Test reproducibility
    validation_set2 = generator.get_validation_set(num_graphs=50)
    print(f"\nReproducibility test: Same object? {validation_set is validation_set2}")


def plot_results(curriculum_data, adaptive_data):
    """Plot curriculum and adaptive generation results."""
    if not HAS_MATPLOTLIB:
        print("\nMatplotlib not available, skipping plots")
        return
        
    try:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        
        # Plot curriculum progression
        steps = [d['step'] for d in curriculum_data]
        progress = [d['progress'] for d in curriculum_data]
        avg_nodes = [d['avg_nodes'] for d in curriculum_data]
        avg_difficulty = [d['avg_difficulty'] for d in curriculum_data]
        
        ax1.plot(steps, progress, 'b-o', label='Curriculum Progress')
        ax1.set_xlabel('Training Step')
        ax1.set_ylabel('Curriculum Progress')
        ax1.set_title('Curriculum Learning Progress')
        ax1.grid(True)
        ax1.legend()
        
        ax2.plot(steps, avg_nodes, 'g-s', label='Average Nodes')
        ax2_twin = ax2.twinx()
        ax2_twin.plot(steps, avg_difficulty, 'r-^', label='Average Difficulty', color='red')
        ax2.set_xlabel('Training Step')
        ax2.set_ylabel('Average Nodes', color='green')
        ax2_twin.set_ylabel('Average Difficulty', color='red')
        ax2.set_title('Graph Size and Difficulty Progression')
        ax2.grid(True)
        
        # Plot adaptive generation
        episodes = [d['episode'] for d in adaptive_data]
        success_rates = [d['success_rate'] for d in adaptive_data]
        difficulty_bias = [d['difficulty_bias'] for d in adaptive_data]
        
        ax3.plot(episodes, success_rates, 'b-o', label='Success Rate')
        ax3.axhline(y=0.3, color='r', linestyle='--', alpha=0.7, label='Min Success Rate')
        ax3.axhline(y=0.7, color='r', linestyle='--', alpha=0.7, label='Max Success Rate')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Success Rate')
        ax3.set_title('Adaptive Generation: Success Rate')
        ax3.grid(True)
        ax3.legend()
        
        ax4.plot(episodes, difficulty_bias, 'g-s', label='Difficulty Bias')
        ax4.axhline(y=0, color='k', linestyle='-', alpha=0.5)
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Difficulty Bias')
        ax4.set_title('Adaptive Generation: Difficulty Adjustment')
        ax4.grid(True)
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig('curriculum_adaptive_demo.png', dpi=150, bbox_inches='tight')
        print(f"\nPlot saved as 'curriculum_adaptive_demo.png'")
        
    except ImportError:
        print("\nMatplotlib not available, skipping plots")


def main():
    """Run all demonstrations."""
    print("PPO Network Dismantling: Curriculum Learning and Adaptive Generation Demo")
    print("=" * 70)
    
    # Run demonstrations
    curriculum_data = demonstrate_curriculum_learning()
    adaptive_data = demonstrate_adaptive_generation()
    demonstrate_validation_set()
    
    # Plot results if matplotlib is available
    plot_results(curriculum_data, adaptive_data)
    
    print("\n" + "=" * 70)
    print("Demo completed successfully!")
    print("\nKey features demonstrated:")
    print("✓ Curriculum learning with progressive difficulty increase")
    print("✓ Adaptive generation based on performance feedback")
    print("✓ Graph difficulty assessment and metrics")
    print("✓ Validation set creation and management")
    print("✓ Performance tracking and statistics")


if __name__ == "__main__":
    main()