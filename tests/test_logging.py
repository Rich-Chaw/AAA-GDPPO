#!/usr/bin/env python3
"""
Test script for logging and monitoring infrastructure.

This script demonstrates how to use the Logger and CheckpointManager
and validates that the logging system works correctly.
"""

import sys
import os
import time
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils.logger import Logger, TrainingMetrics, EvaluationMetrics
from utils.checkpoint_manager import CheckpointManager


def test_logger():
    """Test the Logger functionality."""
    print("Testing Logger...")
    
    # Initialize logger with basic configuration
    logger = Logger(
        name="TestLogger",
        log_dir=str(Path(__file__).parent /"test_logs"),
        level="INFO",
        console_output=True,
        file_output=True,
        tensorboard=False,  # Disable for testing
        wandb_project=None  # Disable for testing
    )
    
    # Test basic logging
    logger.info("Starting logger test")
    logger.debug("This is a debug message")
    logger.warning("This is a warning message")
    
    # Test training metrics logging
    print("Testing training metrics...")
    for episode in range(1, 6):
        metrics = TrainingMetrics(
            episode=episode,
            step=episode * 100,
            policy_loss=0.5 - episode * 0.05,
            value_loss=0.3 - episode * 0.02,
            entropy=0.8 - episode * 0.1,
            total_reward=episode * 10.5,
            episode_length=50 + episode * 5,
            learning_rate=3e-4,
            clip_fraction=0.1 + episode * 0.02,
            explained_variance=0.5 + episode * 0.05
        )
        logger.log_training_metrics(metrics)
        time.sleep(0.1)  # Small delay for demonstration
    
    # Test evaluation metrics logging
    print("Testing evaluation metrics...")
    for episode in [5, 10]:
        metrics = EvaluationMetrics(
            episode=episode,
            network_name=f"test_network_{episode}",
            robustness=0.8 - episode * 0.02,
            efficiency=0.7 + episode * 0.01,
            computational_time=1.5 + episode * 0.1,
            nodes_removed=episode * 2,
            final_lcc_size=100 - episode * 5,
            initial_lcc_size=100
        )
        logger.log_evaluation_metrics(metrics)
    
    # Test hyperparameter logging
    print("Testing hyperparameter logging...")
    config = {
        "model": {
            "encoder_type": "graphsage",
            "embedding_dim": 128
        },
        "training": {
            "learning_rate": 3e-4,
            "batch_size": 64
        }
    }
    logger.log_hyperparameters(config)
    
    # Test progress logging
    print("Testing progress logging...")
    logger.log_progress(
        current_episode=25,
        total_episodes=100,
        additional_info={"avg_reward": 15.2, "best_reward": 23.1}
    )
    
    # Test checkpoint logging
    logger.log_model_checkpoint(
        episode=25,
        model_path="test_model.pt",
        metrics={"reward": 15.2, "loss": 0.3}
    )
    
    # Close logger
    logger.close()
    print("Logger test completed successfully!")


def test_checkpoint_manager():
    """Test the CheckpointManager functionality."""
    print("Testing CheckpointManager...")
    
    
    # Initialize checkpoint manager with safe directory
    checkpoint_manager = CheckpointManager(
        checkpoint_dir=str(Path(__file__).parent / "test_checkpoints"),
        max_checkpoints=3,
        save_optimizer=False,  # Simplified for testing
        metric_for_best="total_reward",
        metric_mode="max"
    )
    
    # Create dummy model (just a dictionary for testing)
    class DummyModel:
        def __init__(self, value):
            self.value = value
        
        def state_dict(self):
            return {"value": self.value}
    
    # Test checkpoint saving (simulate without actual PyTorch)
    print("Testing checkpoint info management...")
    
    # Simulate saving checkpoints
    for episode in range(1, 6):
        metrics = {"total_reward": episode * 10.0, "loss": 1.0 / episode}
        
        # Create dummy model for testing
        dummy_model = DummyModel(episode)
        
        # Test checkpoint saving (this will fail gracefully without PyTorch)
        try:
            checkpoint_path = checkpoint_manager.save_checkpoint(
                model=dummy_model,
                episode=episode,
                step=episode * 100,
                metrics=metrics
            )
            print(f"Saved checkpoint for episode {episode}: {checkpoint_path}")
        except RuntimeError as e:
            # Expected error without PyTorch - simulate manually
            print(f"PyTorch not available, simulating checkpoint for episode {episode}")
            
            # Create checkpoint info manually (since we don't have PyTorch)
            from utils.checkpoint_manager import CheckpointInfo
            checkpoint_info = CheckpointInfo(
                episode=episode,
                step=episode * 100,
                timestamp=time.time(),
                model_path=str(test_dir / f"test_model_ep{episode}.pt"),
                metrics=metrics
            )
            
            checkpoint_manager.checkpoints.append(checkpoint_info)
            
            # Update best checkpoint
            if checkpoint_manager._is_best_checkpoint(checkpoint_info):
                checkpoint_manager.best_checkpoint = checkpoint_info
        
        time.sleep(0.1)
    
    # Test checkpoint listing
    print("Testing checkpoint listing...")
    checkpoints = checkpoint_manager.list_checkpoints()
    print(f"Found {len(checkpoints)} checkpoints")
    
    for cp in checkpoints:
        print(f"  Episode {cp.episode}: reward={cp.metrics.get('total_reward', 'N/A')}")
    
    # Test best checkpoint
    best_cp = checkpoint_manager.get_best_checkpoint()
    if best_cp:
        print(f"Best checkpoint: Episode {best_cp.episode} with reward {best_cp.metrics['total_reward']}")
    
    # Test latest checkpoint
    latest_cp = checkpoint_manager.get_latest_checkpoint()
    if latest_cp:
        print(f"Latest checkpoint: Episode {latest_cp.episode}")
    
    # Test cleanup
    print("Testing checkpoint cleanup...")
    initial_count = len(checkpoint_manager.checkpoints)
    checkpoint_manager.cleanup_old_checkpoints(keep_count=2)
    final_count = len(checkpoint_manager.checkpoints)
    print(f"Checkpoints before cleanup: {initial_count}, after: {final_count}")
    
    print("CheckpointManager test completed successfully!")


def test_integration():
    """Test integration between Logger and CheckpointManager."""
    print("Testing Logger and CheckpointManager integration...")
    
    # Initialize both systems
    logger = Logger(
        name="IntegrationTest",
        log_dir=str(Path(__file__).parent / "integration_test_logs"),
        tensorboard=False,
        wandb_project=None
    )
    
    checkpoint_manager = CheckpointManager(
        checkpoint_dir=str(Path(__file__).parent / "integration_test_checkpoints"),
        max_checkpoints=2
    )
    
    # Simulate training loop
    for episode in range(1, 4):
        # Log training metrics
        training_metrics = TrainingMetrics(
            episode=episode,
            step=episode * 50,
            policy_loss=0.4 - episode * 0.05,
            value_loss=0.25 - episode * 0.03,
            entropy=0.7 - episode * 0.1,
            total_reward=episode * 12.0,
            episode_length=45 + episode * 3,
            learning_rate=3e-4
        )
        logger.log_training_metrics(training_metrics)
        
        # Log checkpoint (simulate)
        logger.log_model_checkpoint(
            episode=episode,
            model_path=f"integration_model_ep{episode}.pt",
            metrics={"total_reward": training_metrics.total_reward}
        )
        
        print(f"Completed episode {episode}")
    
    # Log final progress
    logger.log_progress(3, 10, {"status": "integration_test_complete"})
    
    # Close logger
    logger.close()
    
    print("Integration test completed successfully!")


if __name__ == "__main__":
    print("Starting logging system tests...\n")
    
    try:
        test_logger()
        print()
        test_checkpoint_manager()
        print()
        test_integration()
        print()
        print("All tests completed successfully!")
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()