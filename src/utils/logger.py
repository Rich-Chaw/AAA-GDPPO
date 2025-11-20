"""
Logging and monitoring infrastructure for AAA-GDPPO.

This module provides comprehensive logging capabilities including:
- Structured logging with different verbosity levels
- File and console output options
- Integration with TensorBoard and Weights & Biases
- Training metrics tracking and visualization
- Progress monitoring and checkpoint management
"""

import os
import sys
import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from dataclasses import dataclass, asdict
import time

try:
    import torch
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None


@dataclass
class TrainingMetrics:
    """Data class for training metrics."""
    episode: int
    step: int
    policy_loss: float
    value_loss: float
    entropy: float
    total_reward: float
    episode_length: int
    learning_rate: float
    clip_fraction: Optional[float] = None
    explained_variance: Optional[float] = None
    grad_norm: Optional[float] = None
    timestamp: Optional[float] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()


@dataclass
class EvaluationMetrics:
    """Data class for evaluation metrics."""
    episode: int
    network_name: str
    robustness: float
    efficiency: float
    computational_time: float
    nodes_removed: int
    final_lcc_size: int
    initial_lcc_size: int
    timestamp: Optional[float] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()


class Logger:
    """
    Comprehensive logging system for PPO network dismantling.
    
    Supports multiple output formats and integrations:
    - Standard Python logging (console and file)
    - TensorBoard for training visualization
    - Weights & Biases for experiment tracking
    - JSON structured logging for metrics
    """
    
    def __init__(self,
                 name: str = "AAA-GDPPO",
                 log_dir: Optional[Union[str, Path]] = None,
                 level: str = "INFO",
                 console_output: bool = True,
                 file_output: bool = True,
                 tensorboard: bool = True,
                 wandb_project: Optional[str] = None,
                 wandb_config: Optional[Dict[str, Any]] = None):
        """
        Initialize Logger.
        
        Args:
            name: Logger name
            log_dir: Directory for log files. If None, creates logs/ directory
            level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            console_output: Enable console logging
            file_output: Enable file logging
            tensorboard: Enable TensorBoard logging
            wandb_project: Weights & Biases project name
            wandb_config: Configuration for W&B experiment
        """
        self.name = name
        self.level = getattr(logging, level.upper())
        
        # Set up log directory
        if log_dir is None:
            self.log_dir = Path("logs")
        else:
            self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create timestamp for this run
        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.log_dir / f"run_{self.run_timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Set up Python logger
        self.logger = self._setup_python_logger(console_output, file_output)
        
        # Set up TensorBoard
        self.tensorboard_writer = None
        if tensorboard and TENSORBOARD_AVAILABLE:
            self.tensorboard_writer = SummaryWriter(
                log_dir=str(self.run_dir / "tensorboard")
            )
            self.logger.info("TensorBoard logging enabled")
        elif tensorboard and not TENSORBOARD_AVAILABLE:
            self.logger.warning("TensorBoard requested but not available")
        
        # Set up Weights & Biases
        self.wandb_enabled = False
        if wandb_project and WANDB_AVAILABLE:
            try:
                wandb.init(
                    project=wandb_project,
                    config=wandb_config or {},
                    dir=str(self.run_dir)
                )
                self.wandb_enabled = True
                self.logger.info(f"Weights & Biases logging enabled (project: {wandb_project})")
            except Exception as e:
                self.logger.warning(f"Failed to initialize W&B: {e}")
        elif wandb_project and not WANDB_AVAILABLE:
            self.logger.warning("Weights & Biases requested but not available")
        
        # Metrics storage
        self.training_metrics: List[TrainingMetrics] = []
        self.evaluation_metrics: List[EvaluationMetrics] = []
        
        # Progress tracking
        self.start_time = time.time()
        # self.last_checkpoint_time = time.time()
        
        self.logger.info(f"Logger initialized for run: {self.run_timestamp}")
    
    def _setup_python_logger(self, console_output: bool, file_output: bool) -> logging.Logger:
        """Set up Python logger with formatters and handlers."""
        logger = logging.getLogger(self.name)
        logger.setLevel(self.level)
        
        # Clear existing handlers
        logger.handlers.clear()
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Console handler
        if console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.level)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
        
        # File handler
        if file_output:
            log_file = self.run_dir / f"{self.name}.log"
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(self.level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        
        return logger
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        self.logger.info(message, **kwargs)
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self.logger.debug(message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self.logger.warning(message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message."""
        self.logger.error(message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message."""
        self.logger.critical(message, **kwargs)
    
    def log_training_metrics(self, metrics: TrainingMetrics):
        """
        Log training metrics to all configured outputs.
        
        Args:
            metrics: TrainingMetrics instance
        """
        # Store metrics
        self.training_metrics.append(metrics)
        
        # Log to Python logger
        self.logger.info(
            f"Episode {metrics.episode}, Step {metrics.step}: "
            f"Policy Loss: {metrics.policy_loss:.4f}, "
            f"Value Loss: {metrics.value_loss:.4f}, "
            f"Entropy: {metrics.entropy:.4f}, "
            f"Reward: {metrics.total_reward:.2f}, "
            f"Length: {metrics.episode_length}"
        )
        
        # Log to TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_scalar("Training/PolicyLoss", metrics.policy_loss, metrics.step)
            self.tensorboard_writer.add_scalar("Training/ValueLoss", metrics.value_loss, metrics.step)
            self.tensorboard_writer.add_scalar("Training/Entropy", metrics.entropy, metrics.step)
            self.tensorboard_writer.add_scalar("Training/TotalReward", metrics.total_reward, metrics.episode)
            self.tensorboard_writer.add_scalar("Training/EpisodeLength", metrics.episode_length, metrics.episode)
            self.tensorboard_writer.add_scalar("Training/LearningRate", metrics.learning_rate, metrics.step)
            
            if metrics.clip_fraction is not None:
                self.tensorboard_writer.add_scalar("Training/ClipFraction", metrics.clip_fraction, metrics.step)
            if metrics.explained_variance is not None:
                self.tensorboard_writer.add_scalar("Training/ExplainedVariance", metrics.explained_variance, metrics.step)
            if metrics.grad_norm is not None:
                self.tensorboard_writer.add_scalar("Training/GradNorm", metrics.grad_norm, metrics.step)
        
        # Log to Weights & Biases
        if self.wandb_enabled:
            wandb_metrics = {
                "episode": metrics.episode,
                "step": metrics.step,
                "policy_loss": metrics.policy_loss,
                "value_loss": metrics.value_loss,
                "entropy": metrics.entropy,
                "total_reward": metrics.total_reward,
                "episode_length": metrics.episode_length,
                "learning_rate": metrics.learning_rate
            }
            
            if metrics.clip_fraction is not None:
                wandb_metrics["clip_fraction"] = metrics.clip_fraction
            if metrics.explained_variance is not None:
                wandb_metrics["explained_variance"] = metrics.explained_variance
            if metrics.grad_norm is not None:
                wandb_metrics["grad_norm"] = metrics.grad_norm
            
            wandb.log(wandb_metrics)
    
    def log_evaluation_metrics(self, metrics: EvaluationMetrics):
        """
        Log evaluation metrics to all configured outputs.
        
        Args:
            metrics: EvaluationMetrics instance
        """
        # Store metrics
        self.evaluation_metrics.append(metrics)
        
        # Log to Python logger
        self.logger.info(
            f"Evaluation Episode {metrics.episode} ({metrics.network_name}): "
            f"Robustness: {metrics.robustness:.4f}, "
            f"Efficiency: {metrics.efficiency:.4f}, "
            f"Time: {metrics.computational_time:.2f}s, "
            f"Nodes Removed: {metrics.nodes_removed}"
        )
        
        # Log to TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_scalar("Evaluation/Robustness", metrics.robustness, metrics.episode)
            self.tensorboard_writer.add_scalar("Evaluation/Efficiency", metrics.efficiency, metrics.episode)
            self.tensorboard_writer.add_scalar("Evaluation/ComputationalTime", metrics.computational_time, metrics.episode)
            self.tensorboard_writer.add_scalar("Evaluation/NodesRemoved", metrics.nodes_removed, metrics.episode)
        
        # Log to Weights & Biases
        if self.wandb_enabled:
            wandb.log({
                "eval_episode": metrics.episode,
                "eval_robustness": metrics.robustness,
                "eval_efficiency": metrics.efficiency,
                "eval_computational_time": metrics.computational_time,
                "eval_nodes_removed": metrics.nodes_removed,
                "eval_network": metrics.network_name
            })
    
    def log_hyperparameters(self, config: Dict[str, Any]):
        """
        Log hyperparameters and configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.logger.info("Hyperparameters:")
        for key, value in config.items():
            self.logger.info(f"  {key}: {value}")
        
        # Save config to file
        config_file = self.run_dir / "config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        # Log to TensorBoard
        if self.tensorboard_writer:
            # Flatten nested config for TensorBoard
            flat_config = self._flatten_dict(config)
            self.tensorboard_writer.add_hparams(flat_config, {})
        
        # Log to Weights & Biases
        if self.wandb_enabled:
            wandb.config.update(config)
    
    def log_model_checkpoint(self, 
                           episode: int, 
                           model_path: str, 
                           metrics: Optional[Dict[str, float]] = None):
        """
        Log model checkpoint information.
        
        Args:
            episode: Current episode number
            model_path: Path to saved model
            metrics: Optional metrics at checkpoint time
        """
        self.logger.info(f"Model checkpoint saved at episode {episode}: {model_path}")
        
        if metrics:
            self.logger.info(f"Checkpoint metrics: {metrics}")
        
        # Update checkpoint time
        # self.last_checkpoint_time = time.time()
        
        # Log to Weights & Biases
        if self.wandb_enabled and metrics:
            wandb.log({
                "checkpoint_episode": episode,
                **{f"checkpoint_{k}": v for k, v in metrics.items()}
            })
    
    def log_progress(self, 
                    current_episode: int, 
                    total_episodes: int,
                    additional_info: Optional[Dict[str, Any]] = None):
        """
        Log training progress information.
        
        Args:
            current_episode: Current episode number
            total_episodes: Total number of episodes
            additional_info: Additional progress information
        """
        progress_pct = (current_episode / total_episodes) * 100
        elapsed_time = time.time() - self.start_time
        
        # Estimate remaining time
        if current_episode > 0:
            time_per_episode = elapsed_time / current_episode
            remaining_episodes = total_episodes - current_episode
            estimated_remaining = time_per_episode * remaining_episodes
            
            self.logger.info(
                f"Progress: {current_episode}/{total_episodes} ({progress_pct:.1f}%) - "
                f"Elapsed: {elapsed_time/3600:.1f}h - "
                f"Estimated remaining: {estimated_remaining/3600:.1f}h"
            )
        else:
            self.logger.info(f"Progress: {current_episode}/{total_episodes} ({progress_pct:.1f}%)")
        
        if additional_info:
            for key, value in additional_info.items():
                self.logger.info(f"  {key}: {value}")
    
    def save_metrics_to_file(self):
        """Save all collected metrics to JSON files."""
        # Save training metrics
        if self.training_metrics:
            training_file = self.run_dir / "training_metrics.json"
            with open(training_file, 'w') as f:
                json.dump([asdict(m) for m in self.training_metrics], f, indent=2)
            self.logger.info(f"Training metrics saved to {training_file}")
        
        # Save evaluation metrics
        if self.evaluation_metrics:
            eval_file = self.run_dir / "evaluation_metrics.json"
            with open(eval_file, 'w') as f:
                json.dump([asdict(m) for m in self.evaluation_metrics], f, indent=2)
            self.logger.info(f"Evaluation metrics saved to {eval_file}")
    
    def close(self):
        """Close all logging resources."""
        # Save metrics
        self.save_metrics_to_file()
        
        # Close TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.close()
        
        # Finish W&B run
        if self.wandb_enabled:
            wandb.finish()
        
        self.logger.info("Logger closed")
    
    def _flatten_dict(self, d: Dict[str, Any], parent_key: str = '', sep: str = '/') -> Dict[str, Any]:
        """Flatten nested dictionary for TensorBoard hparams."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                # Convert to string if not a basic type
                if not isinstance(v, (int, float, str, bool)):
                    v = str(v)
                items.append((new_key, v))
        return dict(items)
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


def get_default_logger(name: str = "AAA-GDPPO", **kwargs) -> Logger:
    """
    Get a default Logger instance with standard configuration.
    
    Args:
        name: Logger name
        **kwargs: Additional arguments for Logger
        
    Returns:
        Logger instance
    """
    return Logger(name=name, **kwargs)