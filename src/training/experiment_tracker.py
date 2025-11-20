"""
Experiment tracking and logging system for AAA-GDPPO.

This module provides comprehensive experiment tracking capabilities including:
- Integration with TensorBoard and Weights & Biases
- Hyperparameter logging and experiment reproducibility
- Real-time training progress visualization
- Experiment comparison and analysis tools
- Automated experiment organization and metadata management
"""

import os
import json
import time
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Union, Tuple
from dataclasses import dataclass, asdict
import logging

try:
    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    plt = None
    sns = None

try:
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

try:
    from ..utils.logger import Logger, TrainingMetrics, EvaluationMetrics
    from ..utils.config_manager import ConfigManager
except ImportError:
    # Fallback for direct execution
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    try:
        from utils.logger import Logger, TrainingMetrics, EvaluationMetrics
        from utils.config_manager import ConfigManager
    except ImportError:
        Logger = None
        TrainingMetrics = None
        EvaluationMetrics = None
        ConfigManager = None


@dataclass
class ExperimentConfig:
    """Configuration for experiment tracking."""
    
    # Experiment identification
    experiment_name: str
    project_name: str = "AAA-GDPPO"
    tags: List[str] = None
    notes: Optional[str] = None
    
    # Tracking backends
    use_tensorboard: bool = True
    use_wandb: bool = False
    use_local_logging: bool = True
    
    # Weights & Biases configuration
    wandb_entity: Optional[str] = None
    wandb_group: Optional[str] = None
    wandb_job_type: str = "training"
    
    # Logging configuration
    log_frequency: int = 10  # Log every N episodes
    save_frequency: int = 100  # Save plots every N episodes
    
    # Visualization settings
    create_plots: bool = True
    plot_format: str = "png"  # png, pdf, svg
    plot_dpi: int = 300
    
    # Storage settings
    base_dir: str = "experiments"
    auto_cleanup: bool = True
    max_experiments: int = 50


@dataclass
class ExperimentMetadata:
    """Metadata for an experiment."""
    
    experiment_id: str
    experiment_name: str
    project_name: str
    start_time: float
    end_time: Optional[float] = None
    status: str = "running"  # running, completed, failed, interrupted
    
    # Configuration
    model_config: Dict[str, Any] = None
    training_config: Dict[str, Any] = None
    ppo_config: Dict[str, Any] = None
    
    # Environment info
    python_version: str = ""
    pytorch_version: str = ""
    cuda_version: str = ""
    device_info: str = ""
    
    # Git info (if available)
    git_commit: Optional[str] = None
    git_branch: Optional[str] = None
    git_dirty: bool = False
    
    # Tags and notes
    tags: List[str] = None
    notes: Optional[str] = None
    
    # Results summary
    best_performance: Optional[float] = None
    total_episodes: int = 0
    total_steps: int = 0
    training_time: Optional[float] = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.model_config is None:
            self.model_config = {}
        if self.training_config is None:
            self.training_config = {}
        if self.ppo_config is None:
            self.ppo_config = {}


class ExperimentTracker:
    """
    Comprehensive experiment tracking system.
    
    Provides unified interface for logging to multiple backends,
    experiment organization, and result visualization.
    """
    
    def __init__(self, 
                 config: ExperimentConfig,
                 logger: Optional[Logger] = None):
        """
        Initialize ExperimentTracker.
        
        Args:
            config: Experiment tracking configuration
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger
        
        # Generate unique experiment ID
        self.experiment_id = self._generate_experiment_id()
        
        # Set up experiment directory
        self.experiment_dir = Path(self.config.base_dir) / self.experiment_id
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize metadata
        self.metadata = ExperimentMetadata(
            experiment_id=self.experiment_id,
            experiment_name=self.config.experiment_name,
            project_name=self.config.project_name,
            start_time=time.time(),
            tags=self.config.tags or [],
            notes=self.config.notes
        )
        
        # Collect environment information
        self._collect_environment_info()
        
        # Initialize tracking backends
        self.tensorboard_writer = None
        self.wandb_run = None
        self._setup_tracking_backends()
        
        # Data storage
        self.training_metrics: List[TrainingMetrics] = []
        self.evaluation_metrics: List[EvaluationMetrics] = []
        self.custom_metrics: Dict[str, List[Tuple[int, float]]] = {}
        
        # Visualization
        self.plots_dir = self.experiment_dir / "plots"
        self.plots_dir.mkdir(exist_ok=True)
        
        # Save initial metadata
        self._save_metadata()
        
        if self.logger:
            self.logger.info(f"Experiment tracker initialized: {self.experiment_id}")
    
    def _generate_experiment_id(self) -> str:
        """Generate unique experiment ID."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create hash from experiment name and config
        config_str = json.dumps(asdict(self.config), sort_keys=True)
        config_hash = hashlib.md5(config_str.encode()).hexdigest()[:8]
        
        return f"{self.config.experiment_name}_{timestamp}_{config_hash}"
    
    def _collect_environment_info(self):
        """Collect environment and system information."""
        import sys
        import platform
        
        self.metadata.python_version = sys.version
        
        try:
            import torch
            self.metadata.pytorch_version = torch.__version__
            if torch.cuda.is_available():
                self.metadata.cuda_version = torch.version.cuda
                self.metadata.device_info = torch.cuda.get_device_name()
            else:
                self.metadata.device_info = "CPU"
        except ImportError:
            pass
        
        # Try to get git information
        try:
            import subprocess
            
            # Get commit hash
            result = subprocess.run(
                ['git', 'rev-parse', 'HEAD'], 
                capture_output=True, text=True, cwd='.'
            )
            if result.returncode == 0:
                self.metadata.git_commit = result.stdout.strip()
            
            # Get branch name
            result = subprocess.run(
                ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], 
                capture_output=True, text=True, cwd='.'
            )
            if result.returncode == 0:
                self.metadata.git_branch = result.stdout.strip()
            
            # Check if repository is dirty
            result = subprocess.run(
                ['git', 'diff', '--quiet'], 
                capture_output=True, cwd='.'
            )
            self.metadata.git_dirty = result.returncode != 0
            
        except (subprocess.SubprocessError, FileNotFoundError):
            pass
    
    def _setup_tracking_backends(self):
        """Initialize tracking backends."""
        # TensorBoard
        if self.config.use_tensorboard and TENSORBOARD_AVAILABLE:
            tensorboard_dir = self.experiment_dir / "tensorboard"
            self.tensorboard_writer = SummaryWriter(log_dir=str(tensorboard_dir))
            if self.logger:
                self.logger.info("TensorBoard logging enabled")
        
        # Weights & Biases
        if self.config.use_wandb and WANDB_AVAILABLE:
            try:
                wandb_config = {
                    'experiment_id': self.experiment_id,
                    'experiment_name': self.config.experiment_name
                }
                
                self.wandb_run = wandb.init(
                    project=self.config.project_name,
                    entity=self.config.wandb_entity,
                    group=self.config.wandb_group,
                    job_type=self.config.wandb_job_type,
                    name=self.config.experiment_name,
                    tags=self.config.tags,
                    notes=self.config.notes,
                    config=wandb_config,
                    dir=str(self.experiment_dir)
                )
                
                if self.logger:
                    self.logger.info("Weights & Biases logging enabled")
                    
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Failed to initialize W&B: {e}")
    
    def log_hyperparameters(self, 
                           model_config: Dict[str, Any],
                           training_config: Dict[str, Any],
                           ppo_config: Dict[str, Any]):
        """
        Log hyperparameters and configuration.
        
        Args:
            model_config: Model configuration
            training_config: Training configuration
            ppo_config: PPO configuration
        """
        # Store in metadata
        self.metadata.model_config = model_config
        self.metadata.training_config = training_config
        self.metadata.ppo_config = ppo_config
        
        # Combine all configs
        all_config = {
            'model': model_config,
            'training': training_config,
            'ppo': ppo_config,
            'experiment': asdict(self.config)
        }
        
        # Log to TensorBoard
        if self.tensorboard_writer:
            # Flatten config for TensorBoard
            flat_config = self._flatten_dict(all_config)
            self.tensorboard_writer.add_hparams(flat_config, {})
        
        # Log to W&B
        if self.wandb_run:
            wandb.config.update(all_config)
        
        # Save to file
        config_file = self.experiment_dir / "config.json"
        with open(config_file, 'w') as f:
            json.dump(all_config, f, indent=2)
        
        # Update metadata
        self._save_metadata()
        
        if self.logger:
            self.logger.info("Hyperparameters logged")
    
    def log_training_metrics(self, metrics: TrainingMetrics):
        """
        Log training metrics to all backends.
        
        Args:
            metrics: Training metrics to log
        """
        # Store metrics
        self.training_metrics.append(metrics)
        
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
        
        # Log to W&B
        if self.wandb_run:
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
        
        # Update best performance
        if (self.metadata.best_performance is None or 
            metrics.total_reward > self.metadata.best_performance):
            self.metadata.best_performance = metrics.total_reward
        
        # Update counters
        self.metadata.total_episodes = metrics.episode
        self.metadata.total_steps = metrics.step
        
        # Create plots periodically
        if (self.config.create_plots and PLOTTING_AVAILABLE and 
            metrics.episode % self.config.save_frequency == 0):
            self._create_training_plots()
    
    def log_evaluation_metrics(self, metrics: EvaluationMetrics):
        """
        Log evaluation metrics to all backends.
        
        Args:
            metrics: Evaluation metrics to log
        """
        # Store metrics
        self.evaluation_metrics.append(metrics)
        
        # Log to TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_scalar("Evaluation/Robustness", metrics.robustness, metrics.episode)
            self.tensorboard_writer.add_scalar("Evaluation/Efficiency", metrics.efficiency, metrics.episode)
            self.tensorboard_writer.add_scalar("Evaluation/ComputationalTime", metrics.computational_time, metrics.episode)
            self.tensorboard_writer.add_scalar("Evaluation/NodesRemoved", metrics.nodes_removed, metrics.episode)
        
        # Log to W&B
        if self.wandb_run:
            wandb.log({
                "eval_episode": metrics.episode,
                "eval_robustness": metrics.robustness,
                "eval_efficiency": metrics.efficiency,
                "eval_computational_time": metrics.computational_time,
                "eval_nodes_removed": metrics.nodes_removed,
                "eval_network": metrics.network_name
            })
    
    def log_custom_metric(self, 
                         name: str, 
                         value: float, 
                         step: int,
                         category: str = "Custom"):
        """
        Log custom metric.
        
        Args:
            name: Metric name
            value: Metric value
            step: Step number
            category: Metric category for organization
        """
        # Store metric
        if name not in self.custom_metrics:
            self.custom_metrics[name] = []
        self.custom_metrics[name].append((step, value))
        
        # Log to TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_scalar(f"{category}/{name}", value, step)
        
        # Log to W&B
        if self.wandb_run:
            wandb.log({f"{category.lower()}_{name}": value}, step=step)
    
    def log_model_architecture(self, model: torch.nn.Module):
        """
        Log model architecture information.
        
        Args:
            model: PyTorch model
        """
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Log parameter counts
        self.log_custom_metric("total_parameters", total_params, 0, "Model")
        self.log_custom_metric("trainable_parameters", trainable_params, 0, "Model")
        
        # Save model summary
        model_info = {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "model_structure": str(model)
        }
        
        model_file = self.experiment_dir / "model_info.json"
        with open(model_file, 'w') as f:
            json.dump(model_info, f, indent=2)
        
        if self.logger:
            self.logger.info(f"Model architecture logged: {total_params:,} total parameters")
    
    def log_system_metrics(self, 
                          cpu_usage: Optional[float] = None,
                          memory_usage: Optional[float] = None,
                          gpu_usage: Optional[float] = None,
                          gpu_memory: Optional[float] = None,
                          step: int = 0):
        """
        Log system resource usage metrics.
        
        Args:
            cpu_usage: CPU usage percentage
            memory_usage: Memory usage in GB
            gpu_usage: GPU usage percentage
            gpu_memory: GPU memory usage in GB
            step: Step number
        """
        if cpu_usage is not None:
            self.log_custom_metric("cpu_usage", cpu_usage, step, "System")
        
        if memory_usage is not None:
            self.log_custom_metric("memory_usage", memory_usage, step, "System")
        
        if gpu_usage is not None:
            self.log_custom_metric("gpu_usage", gpu_usage, step, "System")
        
        if gpu_memory is not None:
            self.log_custom_metric("gpu_memory", gpu_memory, step, "System")
    
    def _create_training_plots(self):
        """Create training progress plots."""
        if not PLOTTING_AVAILABLE or not self.training_metrics:
            return
        
        try:
            # Set up plotting style
            plt.style.use('seaborn-v0_8' if hasattr(plt.style, 'seaborn-v0_8') else 'default')
            
            # Create figure with subplots
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            fig.suptitle(f"Training Progress - {self.config.experiment_name}", fontsize=16)
            
            # Extract data
            episodes = [m.episode for m in self.training_metrics]
            rewards = [m.total_reward for m in self.training_metrics]
            policy_losses = [m.policy_loss for m in self.training_metrics]
            value_losses = [m.value_loss for m in self.training_metrics]
            entropies = [m.entropy for m in self.training_metrics]
            episode_lengths = [m.episode_length for m in self.training_metrics]
            
            # Plot rewards
            axes[0, 0].plot(episodes, rewards, 'b-', alpha=0.7)
            axes[0, 0].set_title('Episode Rewards')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].grid(True, alpha=0.3)
            
            # Plot policy loss
            axes[0, 1].plot(episodes, policy_losses, 'r-', alpha=0.7)
            axes[0, 1].set_title('Policy Loss')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Plot value loss
            axes[0, 2].plot(episodes, value_losses, 'g-', alpha=0.7)
            axes[0, 2].set_title('Value Loss')
            axes[0, 2].set_xlabel('Episode')
            axes[0, 2].set_ylabel('Loss')
            axes[0, 2].grid(True, alpha=0.3)
            
            # Plot entropy
            axes[1, 0].plot(episodes, entropies, 'm-', alpha=0.7)
            axes[1, 0].set_title('Policy Entropy')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Entropy')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Plot episode lengths
            axes[1, 1].plot(episodes, episode_lengths, 'c-', alpha=0.7)
            axes[1, 1].set_title('Episode Lengths')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Length')
            axes[1, 1].grid(True, alpha=0.3)
            
            # Plot moving average of rewards
            if len(rewards) > 10:
                window_size = min(50, len(rewards) // 10)
                moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
                moving_episodes = episodes[window_size-1:]
                axes[1, 2].plot(episodes, rewards, 'b-', alpha=0.3, label='Raw')
                axes[1, 2].plot(moving_episodes, moving_avg, 'b-', linewidth=2, label=f'MA({window_size})')
                axes[1, 2].legend()
            else:
                axes[1, 2].plot(episodes, rewards, 'b-', alpha=0.7)
            
            axes[1, 2].set_title('Reward Trend')
            axes[1, 2].set_xlabel('Episode')
            axes[1, 2].set_ylabel('Reward')
            axes[1, 2].grid(True, alpha=0.3)
            
            # Adjust layout and save
            plt.tight_layout()
            
            plot_path = self.plots_dir / f"training_progress_{len(self.training_metrics):06d}.{self.config.plot_format}"
            plt.savefig(plot_path, dpi=self.config.plot_dpi, bbox_inches='tight')
            plt.close()
            
            # Log plot to W&B
            if self.wandb_run:
                wandb.log({"training_progress": wandb.Image(str(plot_path))})
            
        except Exception as e:
            if self.logger:
                self.logger.warning(f"Failed to create training plots: {e}")
    
    def create_experiment_summary(self) -> Dict[str, Any]:
        """Create comprehensive experiment summary."""
        summary = {
            'experiment_info': asdict(self.metadata),
            'performance_summary': self._get_performance_summary(),
            'training_summary': self._get_training_summary(),
            'evaluation_summary': self._get_evaluation_summary()
        }
        
        # Save summary to file
        summary_file = self.experiment_dir / "experiment_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        return summary
    
    def _get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary statistics."""
        if not self.training_metrics:
            return {}
        
        rewards = [m.total_reward for m in self.training_metrics]
        
        return {
            'best_reward': max(rewards),
            'final_reward': rewards[-1],
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'reward_improvement': rewards[-1] - rewards[0] if len(rewards) > 1 else 0
        }
    
    def _get_training_summary(self) -> Dict[str, Any]:
        """Get training summary statistics."""
        if not self.training_metrics:
            return {}
        
        return {
            'total_episodes': len(self.training_metrics),
            'total_steps': self.training_metrics[-1].step if self.training_metrics else 0,
            'training_time': time.time() - self.metadata.start_time,
            'final_policy_loss': self.training_metrics[-1].policy_loss if self.training_metrics else None,
            'final_value_loss': self.training_metrics[-1].value_loss if self.training_metrics else None
        }
    
    def _get_evaluation_summary(self) -> Dict[str, Any]:
        """Get evaluation summary statistics."""
        if not self.evaluation_metrics:
            return {}
        
        robustness_scores = [m.robustness for m in self.evaluation_metrics]
        efficiency_scores = [m.efficiency for m in self.evaluation_metrics]
        
        return {
            'num_evaluations': len(self.evaluation_metrics),
            'mean_robustness': np.mean(robustness_scores),
            'std_robustness': np.std(robustness_scores),
            'mean_efficiency': np.mean(efficiency_scores),
            'std_efficiency': np.std(efficiency_scores)
        }
    
    def _save_metadata(self):
        """Save experiment metadata to file."""
        metadata_file = self.experiment_dir / "metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(asdict(self.metadata), f, indent=2, default=str)
    
    def _flatten_dict(self, d: Dict[str, Any], parent_key: str = '', sep: str = '/') -> Dict[str, Any]:
        """Flatten nested dictionary."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                # Convert to string if not a basic type
                if not isinstance(v, (int, float, str, bool, type(None))):
                    v = str(v)
                items.append((new_key, v))
        return dict(items)
    
    def finish_experiment(self, status: str = "completed"):
        """
        Finish experiment and clean up resources.
        
        Args:
            status: Final experiment status
        """
        # Update metadata
        self.metadata.end_time = time.time()
        self.metadata.status = status
        self.metadata.training_time = self.metadata.end_time - self.metadata.start_time
        
        # Save final metadata
        self._save_metadata()
        
        # Create final summary
        self.create_experiment_summary()
        
        # Save all metrics to files
        if self.training_metrics:
            training_file = self.experiment_dir / "training_metrics.json"
            with open(training_file, 'w') as f:
                json.dump([asdict(m) for m in self.training_metrics], f, indent=2, default=str)
        
        if self.evaluation_metrics:
            eval_file = self.experiment_dir / "evaluation_metrics.json"
            with open(eval_file, 'w') as f:
                json.dump([asdict(m) for m in self.evaluation_metrics], f, indent=2, default=str)
        
        if self.custom_metrics:
            custom_file = self.experiment_dir / "custom_metrics.json"
            with open(custom_file, 'w') as f:
                json.dump(self.custom_metrics, f, indent=2)
        
        # Create final plots
        if self.config.create_plots and PLOTTING_AVAILABLE:
            self._create_training_plots()
        
        # Close backends
        if self.tensorboard_writer:
            self.tensorboard_writer.close()
        
        if self.wandb_run:
            wandb.finish()
        
        # Cleanup old experiments if requested
        if self.config.auto_cleanup:
            self._cleanup_old_experiments()
        
        if self.logger:
            self.logger.info(f"Experiment finished: {status}")
    
    def _cleanup_old_experiments(self):
        """Clean up old experiments to save disk space."""
        try:
            base_dir = Path(self.config.base_dir)
            if not base_dir.exists():
                return
            
            # Get all experiment directories
            experiment_dirs = [d for d in base_dir.iterdir() if d.is_dir()]
            
            # Sort by modification time (newest first)
            experiment_dirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            # Keep only the most recent experiments
            if len(experiment_dirs) > self.config.max_experiments:
                for old_dir in experiment_dirs[self.config.max_experiments:]:
                    try:
                        import shutil
                        shutil.rmtree(old_dir)
                        if self.logger:
                            self.logger.info(f"Cleaned up old experiment: {old_dir.name}")
                    except Exception as e:
                        if self.logger:
                            self.logger.warning(f"Failed to cleanup {old_dir}: {e}")
        
        except Exception as e:
            if self.logger:
                self.logger.warning(f"Failed to cleanup old experiments: {e}")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        status = "failed" if exc_type is not None else "completed"
        self.finish_experiment(status)


def create_experiment_tracker(experiment_name: str,
                            project_name: str = "AAA-GDPPO",
                            use_wandb: bool = False,
                            **kwargs) -> ExperimentTracker:
    """
    Factory function to create an ExperimentTracker.
    
    Args:
        experiment_name: Name of the experiment
        project_name: Name of the project
        use_wandb: Whether to use Weights & Biases
        **kwargs: Additional configuration options
        
    Returns:
        Configured ExperimentTracker instance
    """
    config = ExperimentConfig(
        experiment_name=experiment_name,
        project_name=project_name,
        use_wandb=use_wandb,
        **kwargs
    )
    
    logger = Logger(name="ExperimentTracker")
    
    return ExperimentTracker(config=config, logger=logger)