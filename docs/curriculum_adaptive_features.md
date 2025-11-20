# Curriculum Learning and Adaptive Generation Features

This document describes the curriculum learning and adaptive generation features implemented for the PPO Network Dismantling system.

## Overview

The enhanced GraphGenerator now supports:

1. **Curriculum Learning**: Progressive difficulty increase during training
2. **Adaptive Generation**: Dynamic difficulty adjustment based on model performance
3. **Graph Difficulty Assessment**: Comprehensive metrics for evaluating graph complexity
4. **Validation Graph Sets**: Fixed sets of graphs for consistent evaluation

## Key Components

### 1. CurriculumManager

Manages progressive difficulty increase during training:

```python
config = GraphGenerationConfig(
    curriculum_enabled=True,
    curriculum_start_nodes=20,
    curriculum_end_nodes=100,
    curriculum_steps=10
)

generator = GraphGenerator(config)
graphs = generator.generate_with_curriculum(batch_size=5)
generator.advance_curriculum()  # Move to next difficulty level
```

**Features:**
- Linear progression from small to large graphs
- Configurable start/end sizes and number of steps
- Progress tracking (0.0 to 1.0)
- Automatic range adjustment

### 2. AdaptiveManager

Adjusts difficulty based on model performance:

```python
config = GraphGenerationConfig(
    adaptive_enabled=True,
    performance_window=100,
    min_success_rate=0.3,
    max_success_rate=0.8,
    difficulty_adjustment_rate=0.05
)

generator = GraphGenerator(config)

# Record performance
generator.record_performance(
    graph_id="episode_1",
    difficulty=0.5,
    success=True,
    reward=0.8,
    steps_taken=15
)

# Generate adapted graphs
graphs = generator.generate_with_adaptation(batch_size=3)
```

**Features:**
- Performance-based difficulty adjustment
- Configurable success rate targets
- Sliding window performance tracking
- Automatic bias towards easier/harder graphs

### 3. DifficultyMetrics

Comprehensive graph difficulty assessment:

```python
difficulty = DifficultyMetrics.from_graph(graph)
print(f"Robustness: {difficulty.robustness:.3f}")
print(f"Structural Complexity: {difficulty.structural_complexity:.3f}")
print(f"Size Complexity: {difficulty.size_complexity:.3f}")
print(f"Overall Difficulty: {difficulty.overall_difficulty:.3f}")
```

**Metrics:**
- **Robustness**: Resistance to node removal (based on connectivity)
- **Structural Complexity**: Graph topology complexity (clustering, diameter)
- **Size Complexity**: Normalized graph size factor
- **Overall Difficulty**: Weighted combination of all factors

### 4. ValidationGraphSet

Fixed validation sets for consistent evaluation:

```python
validation_set = generator.get_validation_set(num_graphs=100)

# Get all validation graphs
graphs = validation_set.get_graphs()

# Filter by difficulty
easy_graphs = validation_set.get_graphs_by_difficulty(0.0, 0.3)
hard_graphs = validation_set.get_graphs_by_difficulty(0.7, 1.0)

# Get statistics
stats = validation_set.get_statistics()
```

**Features:**
- Reproducible validation sets (fixed seed)
- Difficulty-based filtering
- Diverse graph types and sizes
- Statistical analysis tools

## Usage Examples

### Basic Curriculum Learning

```python
from src.utils.graph_generator import GraphGenerator, GraphGenerationConfig

# Configure curriculum
config = GraphGenerationConfig(
    curriculum_enabled=True,
    curriculum_start_nodes=30,
    curriculum_end_nodes=120,
    curriculum_steps=5
)

generator = GraphGenerator(config, seed=42)

# Training loop
for epoch in range(10):
    # Generate curriculum graphs
    graphs = generator.generate_with_curriculum(batch_size=32)
    
    # Train model on graphs...
    
    # Advance curriculum periodically
    if epoch % 2 == 0:
        generator.advance_curriculum()
        progress = generator.get_curriculum_progress()
        print(f"Curriculum progress: {progress:.2f}")
```

### Adaptive Generation with Performance Feedback

```python
# Configure adaptive generation
config = GraphGenerationConfig(
    adaptive_enabled=True,
    min_success_rate=0.4,
    max_success_rate=0.7
)

generator = GraphGenerator(config, seed=123)

# Training loop with performance feedback
for episode in range(100):
    # Generate adapted graphs
    graphs = generator.generate_with_adaptation(batch_size=1)
    graph, metrics, difficulty = graphs[0]
    
    # Run episode and get results
    success, reward, steps = run_episode(graph)
    
    # Record performance for adaptation
    generator.record_performance(
        graph_id=f"episode_{episode}",
        difficulty=difficulty.overall_difficulty,
        success=success,
        reward=reward,
        steps_taken=steps
    )
    
    # Check adaptation status
    if episode % 20 == 0:
        stats = generator.get_performance_stats()
        print(f"Success rate: {stats['success_rate']:.2f}, "
              f"Difficulty bias: {stats['difficulty_bias']:.3f}")
```

### Combined Curriculum and Adaptive Learning

```python
# Enable both features
config = GraphGenerationConfig(
    curriculum_enabled=True,
    adaptive_enabled=True,
    curriculum_steps=10,
    performance_window=50
)

generator = GraphGenerator(config)

# Training with both features
for epoch in range(20):
    # Use curriculum for base difficulty progression
    if epoch < 15:
        graphs = generator.generate_with_curriculum(batch_size=16)
        if epoch % 2 == 0:
            generator.advance_curriculum()
    else:
        # Switch to adaptive generation for fine-tuning
        graphs = generator.generate_with_adaptation(batch_size=16)
    
    # Train and record performance...
```

## Configuration Options

### GraphGenerationConfig Parameters

```python
@dataclass
class GraphGenerationConfig:
    # Basic graph parameters
    min_nodes: int = 30
    max_nodes: int = 120
    
    # Curriculum learning
    curriculum_enabled: bool = False
    curriculum_start_nodes: int = 20
    curriculum_end_nodes: int = 200
    curriculum_steps: int = 10
    
    # Adaptive generation
    adaptive_enabled: bool = False
    performance_window: int = 100
    difficulty_adjustment_rate: float = 0.05
    min_success_rate: float = 0.3
    max_success_rate: float = 0.8
    
    # Graph type weights
    graph_type_weights: Dict[str, float] = {
        'barabasi_albert': 0.3,
        'erdos_renyi': 0.3,
        'power_law': 0.2,
        'small_world': 0.2
    }
```

## Testing

Comprehensive tests are available in `tests/test_curriculum_adaptive.py`:

```bash
# Run curriculum and adaptive tests
python -m pytest tests/test_curriculum_adaptive.py -v

# Run all graph generator tests
python -m pytest tests/test_graph_generator.py -v
```

## Demo

Run the demonstration script to see all features in action:

```bash
python examples/curriculum_adaptive_demo.py
```

This will:
- Demonstrate curriculum learning progression
- Show adaptive difficulty adjustment
- Create validation sets
- Generate visualization plots (if matplotlib available)

## Integration with PPO Training

These features integrate seamlessly with the PPO training pipeline:

1. **During Training**: Use `generate_with_curriculum()` or `generate_with_adaptation()`
2. **Performance Tracking**: Call `record_performance()` after each episode
3. **Validation**: Use `get_validation_set()` for consistent evaluation
4. **Monitoring**: Check `get_curriculum_progress()` and `get_performance_stats()`

The curriculum and adaptive features help ensure:
- Stable learning progression from simple to complex graphs
- Automatic difficulty adjustment based on model capability
- Consistent evaluation across training runs
- Optimal challenge level for efficient learning