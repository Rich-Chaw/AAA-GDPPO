"""
Training module for AAA-GDPPO.

This module provides comprehensive training infrastructure including:
- PPO training algorithm implementation
- Training workflow management and orchestration
- Experiment tracking and logging
- Model checkpointing and persistence
- Real-time visualization and monitoring
- Model versioning and compatibility management
"""

from .ppo_trainer import PPOTrainer, PPOConfig, ExperienceBuffer
from .training_manager import TrainingManager, TrainingConfig, create_training_manager
from .experiment_tracker import ExperimentTracker, ExperimentConfig, create_experiment_tracker
from .checkpoint_manager_enhanced import (
    EnhancedCheckpointManager, 
    CheckpointPolicy, 
    TrainingState,
    create_enhanced_checkpoint_manager
)
from .model_versioning import ModelRegistry, ModelVersion, CompatibilityChecker, create_model_registry
from .visualization import (
    RealTimeVisualizer, 
    NetworkDismantlingVisualizer, 
    TrainingDashboard,
    create_visualization_suite
)

__all__ = [
    # PPO Training
    'PPOTrainer',
    'PPOConfig', 
    'ExperienceBuffer',
    
    # Training Management
    'TrainingManager',
    'TrainingConfig',
    'create_training_manager',
    
    # Experiment Tracking
    'ExperimentTracker',
    'ExperimentConfig',
    'create_experiment_tracker',
    
    # Checkpointing
    'EnhancedCheckpointManager',
    'CheckpointPolicy',
    'TrainingState',
    'create_enhanced_checkpoint_manager',
    
    # Model Versioning
    'ModelRegistry',
    'ModelVersion',
    'CompatibilityChecker',
    'create_model_registry',
    
    # Visualization
    'RealTimeVisualizer',
    'NetworkDismantlingVisualizer',
    'TrainingDashboard',
    'create_visualization_suite'
]