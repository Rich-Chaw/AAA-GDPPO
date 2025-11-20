"""
Configuration management system for AAA-GDPPO.

This module provides a flexible configuration system that supports:
- YAML and JSON configuration files
- Configuration validation and schema checking
- Default value handling and parameter overrides
- Environment-specific configurations
"""

import os
import json
import yaml
from typing import Dict, Any, Optional, Union
from pathlib import Path
import jsonschema
from jsonschema import validate, ValidationError


class ConfigManager:
    """
    Centralized configuration management for the PPO network dismantling system.
    
    Supports loading from YAML/JSON files, validation against schemas,
    and hierarchical configuration with defaults and overrides.
    """
    
    def __init__(self, config_dir: Optional[Union[str, Path]] = None):
        """
        Initialize ConfigManager.
        
        Args:
            config_dir: Directory containing configuration files.
                       If None, uses the default config directory.
        """
        if config_dir is None:
            # Default to config directory relative to this file
            self.config_dir = Path(__file__).parent.parent.parent / "config"
        else:
            self.config_dir = Path(config_dir)
            
        self.config_dir.mkdir(parents=True, exist_ok=True)
        
        # Store loaded configurations
        self._configs = {}
        self._schemas = {}
        
    def load_config(self, 
                   config_name: str, 
                   config_file: Optional[str] = None,
                   validate_schema: bool = True) -> Dict[str, Any]:
        """
        Load configuration from file.
        
        Args:
            config_name: Name identifier for the configuration
            config_file: Path to config file. If None, uses config_name.yaml
            validate_schema: Whether to validate against schema
            
        Returns:
            Dictionary containing configuration parameters
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            ValidationError: If config doesn't match schema
        """
        if config_file is None:
            config_file = f"{config_name}.yaml"
            
        config_path = self.config_dir / config_file
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
            
        # Load configuration based on file extension
        with open(config_path, 'r', encoding='utf-8') as f:
            if config_path.suffix.lower() in ['.yaml', '.yml']:
                config = yaml.safe_load(f)
            elif config_path.suffix.lower() == '.json':
                config = json.load(f)
            else:
                raise ValueError(f"Unsupported config file format: {config_path.suffix}")
        
        # Validate against schema if requested
        if validate_schema:
            self._validate_config(config_name, config)
            
        # Store loaded config
        self._configs[config_name] = config
        
        return config
    
    def save_config(self, 
                   config_name: str, 
                   config: Dict[str, Any],
                   config_file: Optional[str] = None,
                   format: str = 'yaml') -> None:
        """
        Save configuration to file.
        
        Args:
            config_name: Name identifier for the configuration
            config: Configuration dictionary to save
            config_file: Output file path. If None, uses config_name.{format}
            format: Output format ('yaml' or 'json')
        """
        if config_file is None:
            config_file = f"{config_name}.{format}"
            
        config_path = self.config_dir / config_file
        
        with open(config_path, 'w', encoding='utf-8') as f:
            if format.lower() in ['yaml', 'yml']:
                yaml.dump(config, f, default_flow_style=False, indent=2)
            elif format.lower() == 'json':
                json.dump(config, f, indent=2)
            else:
                raise ValueError(f"Unsupported format: {format}")
                
        # Store in memory
        self._configs[config_name] = config
    
    def get_config(self, config_name: str) -> Dict[str, Any]:
        """
        Get previously loaded configuration.
        
        Args:
            config_name: Name of the configuration
            
        Returns:
            Configuration dictionary
            
        Raises:
            KeyError: If configuration hasn't been loaded
        """
        if config_name not in self._configs:
            raise KeyError(f"Configuration '{config_name}' not loaded. Call load_config() first.")
        return self._configs[config_name]
    
    def update_config(self, 
                     config_name: str, 
                     updates: Dict[str, Any],
                     validate_schema: bool = True) -> Dict[str, Any]:
        """
        Update existing configuration with new values.
        
        Args:
            config_name: Name of the configuration to update
            updates: Dictionary of updates to apply
            validate_schema: Whether to validate updated config
            
        Returns:
            Updated configuration dictionary
        """
        if config_name not in self._configs:
            raise KeyError(f"Configuration '{config_name}' not loaded.")
            
        # Deep merge updates
        config = self._deep_merge(self._configs[config_name], updates)
        
        # Validate if requested
        if validate_schema:
            self._validate_config(config_name, config)
            
        self._configs[config_name] = config
        return config
    
    def load_schema(self, schema_name: str, schema_file: Optional[str] = None) -> Dict[str, Any]:
        """
        Load JSON schema for configuration validation.
        
        Args:
            schema_name: Name identifier for the schema
            schema_file: Path to schema file. If None, uses schema_name_schema.json
            
        Returns:
            JSON schema dictionary
        """
        if schema_file is None:
            schema_file = f"{schema_name}_schema.json"
            
        schema_path = self.config_dir / "schemas" / schema_file
        
        if not schema_path.exists():
            # Create schemas directory if it doesn't exist
            schema_path.parent.mkdir(parents=True, exist_ok=True)
            return {}
            
        with open(schema_path, 'r', encoding='utf-8') as f:
            schema = json.load(f)
            
        self._schemas[schema_name] = schema
        return schema
    
    def _validate_config(self, config_name: str, config: Dict[str, Any]) -> None:
        """
        Validate configuration against its schema.
        
        Args:
            config_name: Name of the configuration
            config: Configuration to validate
            
        Raises:
            ValidationError: If validation fails
        """
        if config_name not in self._schemas:
            # Try to load schema
            try:
                self.load_schema(config_name)
            except FileNotFoundError:
                # No schema available, skip validation
                return
                
        if config_name in self._schemas:
            try:
                validate(instance=config, schema=self._schemas[config_name])
            except ValidationError as e:
                raise ValidationError(f"Configuration validation failed for '{config_name}': {e.message}")
    
    def _deep_merge(self, base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
        """
        Deep merge two dictionaries.
        
        Args:
            base: Base dictionary
            updates: Updates to apply
            
        Returns:
            Merged dictionary
        """
        result = base.copy()
        
        for key, value in updates.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
                
        return result
    
    def create_default_configs(self) -> None:
        """
        Create default configuration files if they don't exist.
        """
        # Create default model configuration
        if not (self.config_dir / "model.yaml").exists():
            self._create_default_model_config()
            
        # Create default training configuration
        if not (self.config_dir / "training.yaml").exists():
            self._create_default_training_config()
            
        # Create default evaluation configuration
        if not (self.config_dir / "evaluation.yaml").exists():
            self._create_default_evaluation_config()
    
    def _create_default_model_config(self) -> None:
        """Create default model configuration."""
        model_config = {
            "graph_encoder": {
                "type": "graphsage",  # Options: graphsage, gin, s2v
                "node_feature_dim": 16,
                "embedding_dim": 128,
                "num_layers": 3,
                "batch_norm": True,
                "dropout": 0.1
            },
            "actor_network": {
                "hidden_dim": 256,
                "num_layers": 2,
                "activation": "relu"
            },
            "critic_network": {
                "hidden_dim": 256,
                "num_layers": 2,
                "activation": "relu"
            },
            "shared_encoder": True
        }
        self.save_config("model", model_config)
    
    def _create_default_training_config(self) -> None:
        """Create default training configuration."""
        training_config = {
            "ppo": {
                "lr_actor": 3e-4,
                "lr_critic": 1e-3,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_ratio": 0.2,
                "entropy_coef": 0.01,
                "value_coef": 0.5,
                "max_grad_norm": 0.5,
                "num_epochs": 4,
                "batch_size": 64
            },
            "training": {
                "num_episodes": 10000,
                "max_steps_per_episode": 100,
                "parallel_envs": 8,
                "update_frequency": 2048,
                "eval_frequency": 1000,
                "save_frequency": 5000
            },
            "environment": {
                "reward_type": "robustness",
                "max_graph_size": 120,
                "min_graph_size": 30
            }
        }
        self.save_config("training", training_config)
    
    def _create_default_evaluation_config(self) -> None:
        """Create default evaluation configuration."""
        evaluation_config = {
            "metrics": {
                "robustness": True,
                "efficiency": True,
                "computational_time": True
            },
            "baselines": {
                "highest_degree_attack": True,
                "betweenness_attack": True,
                "closeness_attack": True,
                "pagerank_attack": True,
                "random_attack": True
            },
            "real_networks": {
                "data_dir": "data/real_networks",
                "formats": ["edgelist", "gml", "graphml"],
                "preprocessing": {
                    "remove_self_loops": True,
                    "largest_component_only": True,
                    "relabel_nodes": True
                }
            },
            "output": {
                "save_results": True,
                "results_dir": "results",
                "export_format": "csv"
            }
        }
        self.save_config("evaluation", evaluation_config)


def get_default_config_manager() -> ConfigManager:
    """
    Get a default ConfigManager instance with standard configuration directory.
    
    Returns:
        ConfigManager instance
    """
    return ConfigManager()