"""
Example script demonstrating the complete AAA-GDPPO training pipeline.

This script shows how to use all the training components together:
- Training workflow management
- Experiment tracking and logging
- Model checkpointing and persistence
- Real-time visualization
- Model versioning

Usage:
    python examples/training_pipeline_example.py --experiment-name my_experiment
"""

import argparse
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    import torch
    import torch.nn as nn
    from training import (
        TrainingManager, TrainingConfig,
        ExperimentTracker, ExperimentConfig,
        EnhancedCheckpointManager, CheckpointPolicy,
        ModelRegistry, create_visualization_suite
    )
    from models.actor_critic import ActorCritic
    from environment.network_dismantling_env import NetworkDismantlingEnv
    from utils.graph_generator import GraphGenerator
    from utils.config_manager import ConfigManager
    from utils.logger import Logger
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure all dependencies are installed and the project structure is correct.")
    sys.exit(1)


def create_example_model(config: dict) -> ActorCritic:
    """Create an example ActorCritic model."""
    # This is a simplified example - in practice, you'd load from config
    model = ActorCritic(
        max_nodes=config.get('max_nodes', 120),
        node_feature_dim=config.get('node_feature_dim', 16),
        embedding_dim=config.get('embedding_dim', 128),
        hidden_dim=config.get('hidden_dim', 256)
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="AAA-GDPPO Training Pipeline Example")
    parser.add_argument("--experiment-name", type=str, default="example_experiment",
                       help="Name of the experiment")
    parser.add_argument("--config-dir", type=str, default="config",
                       help="Configuration directory")
    parser.add_argument("--episodes", type=int, default=1000,
                       help="Number of training episodes")
    parser.add_argument("--use-wandb", action="store_true",
                       help="Use Weights & Biases for experiment tracking")
    parser.add_argument("--visualize", action="store_true",
                       help="Enable real-time visualization")
    parser.add_argument("--resume", type=str, default=None,
                       help="Resume from checkpoint path")
    
    args = parser.parse_args()
    
    print(f"Starting AAA-GDPPO training pipeline: {args.experiment_name}")
    
    # 1. Configuration Management
    print("Setting up configuration...")
    config_manager = ConfigManager(config_dir=args.config_dir)
    
    try:
        # Load existing configs
        model_config = config_manager.load_config("model")
        training_config = config_manager.load_config("training")
        evaluation_config = config_manager.load_config("evaluation")
    except FileNotFoundError:
        # Create default configs if they don't exist
        print("Creating default configurations...")
        config_manager.create_default_configs()
        model_config = config_manager.load_config("model")
        training_config = config_manager.load_config("training")
        evaluation_config = config_manager.load_config("evaluation")
    
    # 2. Model Creation and Versioning
    print("Creating model and setting up versioning...")
    model = create_example_model(model_config)
    
    # Set up model registry
    model_registry = ModelRegistry(registry_dir=f"model_registry/{args.experiment_name}")
    
    # Register initial model version
    initial_version = model_registry.register_model(
        model=model,
        config=model_config,
        version="1.0.0",
        name=args.experiment_name,
        description="Initial model version for training",
        author="AAA-GDPPO"
    )
    print(f"Registered model version: {initial_version.version}")
    
    # 3. Experiment Tracking Setup
    print("Setting up experiment tracking...")
    experiment_config = ExperimentConfig(
        experiment_name=args.experiment_name,
        project_name="AAA-GDPPO",
        use_tensorboard=True,
        use_wandb=args.use_wandb,
        create_plots=True
    )
    
    experiment_tracker = ExperimentTracker(
        config=experiment_config,
        logger=Logger(name="ExperimentTracker")
    )
    
    # Log hyperparameters
    experiment_tracker.log_hyperparameters(
        model_config=model_config,
        training_config=training_config,
        ppo_config=training_config.get('ppo', {})
    )
    
    # Log model architecture
    experiment_tracker.log_model_architecture(model)
    
    # 4. Enhanced Checkpoint Management
    print("Setting up checkpoint management...")
    checkpoint_policy = CheckpointPolicy(
        save_frequency=100,  # Save every 100 episodes
        save_on_improvement=True,
        max_checkpoints=10,
        max_best_checkpoints=5,
        compress_checkpoints=True,
        include_optimizer=True,
        include_scheduler=True,
        include_random_state=True
    )
    
    checkpoint_manager = EnhancedCheckpointManager(
        checkpoint_dir=f"checkpoints/{args.experiment_name}",
        policy=checkpoint_policy,
        logger=Logger(name="CheckpointManager")
    )
    
    # 5. Visualization Setup (Optional)
    visualization_suite = None
    if args.visualize:
        print("Setting up visualization...")
        try:
            visualization_suite = create_visualization_suite(args.experiment_name)
            if 'dashboard' in visualization_suite:
                # Start dashboard in separate thread
                import threading
                dashboard_thread = threading.Thread(
                    target=visualization_suite['dashboard'].run,
                    daemon=True
                )
                dashboard_thread.start()
            
            if 'realtime_visualizer' in visualization_suite:
                visualization_suite['realtime_visualizer'].start_visualization()
        except Exception as e:
            print(f"Visualization setup failed: {e}")
            visualization_suite = None
    
    # 6. Training Configuration
    print("Configuring training...")
    training_cfg = TrainingConfig(
        total_episodes=args.episodes,
        parallel_envs=training_config.get('training', {}).get('parallel_envs', 8),
        eval_frequency=training_config.get('training', {}).get('eval_frequency', 100),
        save_frequency=training_config.get('training', {}).get('save_frequency', 200),
        early_stopping=True,
        patience=50,
        resume_from_checkpoint=args.resume is not None,
        checkpoint_path=args.resume,
        experiment_name=args.experiment_name
    )
    
    # 7. Training Manager Setup
    print("Setting up training manager...")
    training_manager = TrainingManager(
        model=model,
        config=training_cfg,
        config_manager=config_manager,
        logger=experiment_tracker.logger if hasattr(experiment_tracker, 'logger') else Logger(name="TrainingManager"),
        checkpoint_manager=checkpoint_manager
    )
    
    # 8. Training Execution
    print("Starting training...")
    try:
        with experiment_tracker:
            # Custom training loop with experiment tracking integration
            results = training_manager.train()
            
            # Log final results
            experiment_tracker.log_custom_metric(
                "final_performance", 
                results['best_performance'], 
                results['total_episodes']
            )
            
            # Create experiment summary
            summary = experiment_tracker.create_experiment_summary()
            print(f"Training completed! Summary: {summary}")
            
            # Register final model version
            if results['best_performance'] > initial_version.parameter_count:  # Example condition
                final_model_version = model_registry.register_model(
                    model=model,
                    config=model_config,
                    version="1.1.0",
                    name=f"{args.experiment_name}_trained",
                    description=f"Trained model with performance: {results['best_performance']:.4f}",
                    author="AAA-GDPPO",
                    compatible_versions=["1.0.0"]
                )
                print(f"Registered final model version: {final_model_version.version}")
            
            # Export best model
            best_checkpoint = checkpoint_manager.get_best_checkpoint()
            if best_checkpoint:
                export_path = f"exports/{args.experiment_name}"
                checkpoint_manager.export_checkpoint(
                    checkpoint_path=best_checkpoint.config["checkpoint_path"],
                    export_path=export_path,
                    include_optimizer=False,
                    include_training_state=False
                )
                print(f"Exported best model to: {export_path}")
    
    except KeyboardInterrupt:
        print("Training interrupted by user")
        experiment_tracker.finish_experiment("interrupted")
    
    except Exception as e:
        print(f"Training failed with error: {e}")
        experiment_tracker.finish_experiment("failed")
        raise
    
    finally:
        # Cleanup
        if visualization_suite:
            if 'realtime_visualizer' in visualization_suite:
                visualization_suite['realtime_visualizer'].stop_visualization()
            if 'dashboard' in visualization_suite:
                visualization_suite['dashboard'].close()
    
    print("Training pipeline completed!")


if __name__ == "__main__":
    main()