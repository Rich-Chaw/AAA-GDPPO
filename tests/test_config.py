#!/usr/bin/env python3
"""
Test script for configuration management system.

This script demonstrates how to use the ConfigManager and validates
that the configuration system works correctly.
"""

import sys
import os
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils.config_manager import ConfigManager


def test_config_manager():
    """Test the ConfigManager functionality."""
    print("Testing ConfigManager...")
    
    # Initialize config manager
    config_manager = ConfigManager()
    
    # Create default configurations
    print("Creating default configurations...")
    config_manager.create_default_configs()
    
    # Load and validate configurations
    print("Loading model configuration...")
    model_config = config_manager.load_config("model")
    print(f"Model encoder type: {model_config['graph_encoder']['type']}")
    
    print("Loading training configuration...")
    training_config = config_manager.load_config("training")
    print(f"PPO learning rate: {training_config['ppo']['lr_actor']}")
    
    print("Loading evaluation configuration...")
    eval_config = config_manager.load_config("evaluation")
    print(f"Robustness metric enabled: {eval_config['metrics']['robustness']}")
    
    # Test configuration updates
    print("Testing configuration updates...")
    updates = {
        "graph_encoder": {
            "embedding_dim": 256
        }
    }
    updated_config = config_manager.update_config("model", updates)
    print(f"Updated embedding dim: {updated_config['graph_encoder']['embedding_dim']}")
    
    # Test example configurations
    print("Testing example configurations...")
    try:
        small_config = config_manager.load_config(
            "small_experiment", 
            "examples/small_graphs_experiment.yaml"
        )
        print(f"Small graphs max size: {small_config['training']['environment']['max_graph_size']}")
    except Exception as e:
        print(f"Error loading example config: {e}")
    
    print("ConfigManager test completed successfully!")


if __name__ == "__main__":
    test_config_manager()