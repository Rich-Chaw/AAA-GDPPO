"""
Training workflow management for AAA-GDPPO.

This module implements the TrainingManager class that orchestrates complete
training workflows including:
- Training loop coordination with proper epoch management
- Validation scheduling and early stopping
- Learning rate scheduling
- Training interruption handling and resumption
- Integration with all training components
"""

import os
import time
import signal
import threading
from pathlib import Path
from typing import Dict, Any, Optional, List, Callable, Union
from dataclasses import dataclass
import logging

try:
    import torch
    import torch.multiprocessing as mp
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    mp = None

try:
    from .ppo_trainer import PPOTrainer, PPOConfig
    from ..models.actor_critic import ActorCritic
    from ..environment.network_dismantling_env import NetworkDismantlingEnv
    from ..utils.config_manager import ConfigManager
    from ..utils.logger import Logger, TrainingMetrics, EvaluationMetrics
    from ..utils.checkpoint_manager import CheckpointManager
    from ..utils.graph_generator import GraphGenerator
    from ..evaluation.evaluator import RealNetworkEvaluator
except ImportError:
    # Fallback for direct execution
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    try:
        from training.ppo_trainer import PPOTrainer, PPOConfig
        from models.actor_critic import ActorCritic
        from environment.network_dismantling_env import NetworkDismantlingEnv
        from utils.config_manager import ConfigManager
        from utils.logger import Logger, TrainingMetrics, EvaluationMetrics
        from utils.checkpoint_manager import CheckpointManager
        from utils.graph_generator import GraphGenerator
        from evaluation.evaluator import RealNetworkEvaluator
    except ImportError:
        # Create placeholders for missing components
        PPOTrainer = None
        PPOConfig = None
        ActorCritic = None
        NetworkDismantlingEnv = None
        ConfigManager = None
        Logger = None
        TrainingMetrics = None
        EvaluationMetrics = None
        CheckpointManager = None
        GraphGenerator = None
        RealNetworkEvaluator = None


@dataclass
class TrainingConfig:
    """Configuration for training workflow management."""
    
    # Training parameters
    total_episodes: int = 10000
    max_steps_per_episode: int = 100
    parallel_envs: int = 8
    
    # Update and evaluation frequencies
    update_frequency: int = 2048  # Steps between policy updates
    eval_frequency: int = 1000    # Episodes between evaluations
    save_frequency: int = 5000    # Episodes between checkpoints
    log_frequency: int = 100      # Episodes between detailed logging
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 50            # Episodes without improvement
    min_improvement: float = 0.01 # Minimum improvement threshold
    
    # Learning rate scheduling
    lr_scheduling: bool = True
    lr_schedule_type: str = "linear"  # linear, cosine, plateau
    lr_decay_factor: float = 0.1
    lr_patience: int = 20
    
    # Validation
    validation_episodes: int = 10
    validation_graphs: int = 50
    
    # Resume training
    resume_from_checkpoint: bool = True
    checkpoint_path: Optional[str] = None
    
    # Resource management
    device: str = "auto"  # auto, cpu, cuda
    num_workers: int = 4
    pin_memory: bool = True
    
    # Experiment tracking
    experiment_name: Optional[str] = None
    tags: List[str] = None
    notes: Optional[str] = None


class TrainingManager:
    """
    Main training workflow manager that coordinates all training components.
    
    Responsibilities:
    - Orchestrate complete training loops with proper epoch management
    - Handle validation scheduling and early stopping
    - Manage learning rate scheduling
    - Coordinate checkpointing and model persistence
    - Handle training interruptions and resumption
    - Integrate logging and monitoring
    """
    
    def __init__(self,
                 model: ActorCritic,
                 config: Optional[TrainingConfig] = None,
                 ppo_config: Optional[PPOConfig] = None,
                 config_manager: Optional[ConfigManager] = None,
                 logger: Optional[Logger] = None,
                 checkpoint_manager: Optional[CheckpointManager] = None):
        """
        Initialize TrainingManager.
        
        Args:
            model: Actor-Critic model to train
            config: Training configuration
            ppo_config: PPO-specific configuration
            config_manager: Configuration manager
            logger: Logger instance
            checkpoint_manager: Checkpoint manager
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for training")
        
        self.model = model
        self.config = config or TrainingConfig()
        self.ppo_config = ppo_config or PPOConfig()
        
        # Set up device
        self.device = self._setup_device()
        self.model.to(self.device)
        
        # Initialize components
        self.config_manager = config_manager or ConfigManager()
        self.logger = logger or Logger(
            name="TrainingManager",
            tensorboard=True,
            wandb_project="AAA-GDPPO" if self.config.experiment_name else None
        )
        self.checkpoint_manager = checkpoint_manager or CheckpointManager(
            checkpoint_dir="checkpoints",
            max_checkpoints=5,
            metric_for_best="mean_episode_reward"
        )
        
        # Initialize trainer
        self.trainer = PPOTrainer(
            actor_critic=self.model,
            config=self.ppo_config,
            device=self.device,
            logger=self.logger.logger
        )
        
        # Training state
        self.current_episode = 0
        self.current_step = 0
        self.best_performance = float('-inf')
        self.episodes_without_improvement = 0
        self.training_interrupted = False
        
        # Environment management
        self.envs: List[NetworkDismantlingEnv] = []
        self.validation_envs: List[NetworkDismantlingEnv] = []
        
        # Graph generator for training data
        self.graph_generator = GraphGenerator()
        
        # Evaluation components
        self.evaluator = None
        if RealNetworkEvaluator:
            self.evaluator = RealNetworkEvaluator()
        
        # Learning rate scheduler
        self.lr_scheduler = None
        if self.config.lr_scheduling:
            self._setup_lr_scheduler()
        
        # Signal handling for graceful interruption
        self._setup_signal_handlers()
        
        # Training statistics
        self.training_history = {
            'episodes': [],
            'rewards': [],
            'losses': [],
            'eval_scores': []
        }
        
        self.logger.info("TrainingManager initialized")
        self.logger.log_hyperparameters({
            'training_config': self.config.__dict__,
            'ppo_config': self.ppo_config.__dict__
        })
    
    def _setup_device(self) -> torch.device:
        """Set up training device."""
        if self.config.device == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda")
                self.logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
            else:
                device = torch.device("cpu")
                self.logger.info("Using CPU device")
        else:
            device = torch.device(self.config.device)
            self.logger.info(f"Using specified device: {device}")
        
        return device
    
    def _setup_lr_scheduler(self):
        """Set up learning rate scheduler."""
        if self.config.lr_schedule_type == "linear":
            # Linear decay scheduler
            def lr_lambda(step):
                return max(0.1, 1.0 - step / self.config.total_episodes)
            
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.trainer.actor_optimizer, lr_lambda
            )
        elif self.config.lr_schedule_type == "cosine":
            # Cosine annealing scheduler
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.trainer.actor_optimizer, T_max=self.config.total_episodes
            )
        elif self.config.lr_schedule_type == "plateau":
            # Reduce on plateau scheduler
            self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.trainer.actor_optimizer,
                mode='max',
                factor=self.config.lr_decay_factor,
                patience=self.config.lr_patience,
                verbose=True
            )
        
        self.logger.info(f"Learning rate scheduler initialized: {self.config.lr_schedule_type}")
    
    def _setup_signal_handlers(self):
        """Set up signal handlers for graceful interruption."""
        def signal_handler(signum, frame):
            self.logger.info(f"Received signal {signum}, initiating graceful shutdown...")
            self.training_interrupted = True
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    def _create_environments(self) -> List[NetworkDismantlingEnv]:
        """Create training environments."""
        envs = []
        for i in range(self.config.parallel_envs):
            env = NetworkDismantlingEnv(
                graph_generator=self.graph_generator,
                max_steps=self.config.max_steps_per_episode,
                reward_type='robustness'
            )
            envs.append(env)
        
        self.logger.info(f"Created {len(envs)} training environments")
        return envs
    
    def _create_validation_environments(self) -> List[NetworkDismantlingEnv]:
        """Create validation environments."""
        envs = []
        for i in range(self.config.validation_episodes):
            env = NetworkDismantlingEnv(
                graph_generator=self.graph_generator,
                max_steps=self.config.max_steps_per_episode,
                reward_type='robustness'
            )
            envs.append(env)
        
        self.logger.info(f"Created {len(envs)} validation environments")
        return envs
    
    def train(self) -> Dict[str, Any]:
        """
        Execute complete training workflow.
        
        Returns:
            Dictionary with training results and statistics
        """
        self.logger.info("Starting training workflow")
        
        # Resume from checkpoint if requested
        if self.config.resume_from_checkpoint:
            self._resume_from_checkpoint()
        
        # Create environments
        self.envs = self._create_environments()
        self.validation_envs = self._create_validation_environments()
        
        # Training loop
        try:
            while (self.current_episode < self.config.total_episodes and 
                   not self.training_interrupted):
                
                # Execute training step
                step_results = self._training_step()
                
                # Update training history
                self._update_training_history(step_results)
                
                # Validation
                if self.current_episode % self.config.eval_frequency == 0:
                    validation_results = self._validation_step()
                    self._handle_validation_results(validation_results)
                
                # Checkpointing
                if self.current_episode % self.config.save_frequency == 0:
                    self._save_checkpoint()
                
                # Learning rate scheduling
                if self.lr_scheduler is not None:
                    self._update_learning_rate(step_results)
                
                # Early stopping check
                if self.config.early_stopping and self._should_early_stop():
                    self.logger.info("Early stopping triggered")
                    break
                
                # Progress logging
                if self.current_episode % self.config.log_frequency == 0:
                    self._log_progress()
                
                self.current_episode += 1
        
        except Exception as e:
            self.logger.error(f"Training error: {e}")
            # Save emergency checkpoint
            self._save_checkpoint(emergency=True)
            raise
        
        finally:
            # Final cleanup
            self._cleanup_training()
        
        # Training completed
        final_results = self._finalize_training()
        self.logger.info("Training workflow completed")
        
        return final_results
    
    def _training_step(self) -> Dict[str, Any]:
        """Execute one training step."""
        # Collect experience and update policy
        step_results = self.trainer.train_step(self.envs)
        
        # Update step counter
        self.current_step += step_results.get('total_steps', 0)
        
        # Log training metrics
        if TrainingMetrics:
            metrics = TrainingMetrics(
                episode=self.current_episode,
                step=self.current_step,
                policy_loss=step_results.get('policy_loss', 0.0),
                value_loss=step_results.get('value_loss', 0.0),
                entropy=step_results.get('entropy', 0.0),
                total_reward=step_results.get('mean_episode_reward', 0.0),
                episode_length=int(step_results.get('mean_episode_length', 0)),
                learning_rate=step_results.get('actor_lr', 0.0),
                clip_fraction=step_results.get('clip_fraction'),
                grad_norm=step_results.get('grad_norm')
            )
            self.logger.log_training_metrics(metrics)
        
        return step_results
    
    def _validation_step(self) -> Dict[str, Any]:
        """Execute validation step."""
        self.logger.info("Running validation...")
        
        validation_rewards = []
        validation_lengths = []
        
        # Run validation episodes
        for env in self.validation_envs:
            state_info = env.reset()
            episode_reward = 0.0
            episode_length = 0
            done = False
            
            while not done:
                # Get action from model
                with torch.no_grad():
                    action, _, _ = self.trainer.actor_critic.act(
                        [state_info['graph']], 
                        torch.tensor(state_info['available_actions']).unsqueeze(0).bool()
                    )
                
                # Step environment
                state_info, reward, done, _ = env.step(action[0].item())
                episode_reward += reward
                episode_length += 1
                
                if episode_length >= self.config.max_steps_per_episode:
                    break
            
            validation_rewards.append(episode_reward)
            validation_lengths.append(episode_length)
        
        # Calculate validation metrics
        validation_results = {
            'mean_reward': sum(validation_rewards) / len(validation_rewards),
            'std_reward': torch.tensor(validation_rewards).std().item(),
            'mean_length': sum(validation_lengths) / len(validation_lengths),
            'num_episodes': len(validation_rewards)
        }
        
        self.logger.info(f"Validation results: {validation_results}")
        
        # Log evaluation metrics
        if EvaluationMetrics:
            eval_metrics = EvaluationMetrics(
                episode=self.current_episode,
                network_name="validation",
                robustness=validation_results['mean_reward'],
                efficiency=validation_results['mean_length'],
                computational_time=0.0,  # Not measured in validation
                nodes_removed=int(validation_results['mean_length']),
                final_lcc_size=0,  # Not tracked in simple validation
                initial_lcc_size=0
            )
            self.logger.log_evaluation_metrics(eval_metrics)
        
        return validation_results
    
    def _handle_validation_results(self, validation_results: Dict[str, Any]):
        """Handle validation results for early stopping and best model tracking."""
        current_performance = validation_results['mean_reward']
        
        # Check for improvement
        if current_performance > self.best_performance + self.config.min_improvement:
            self.best_performance = current_performance
            self.episodes_without_improvement = 0
            
            # Save best model
            self._save_checkpoint(is_best=True)
            self.logger.info(f"New best performance: {self.best_performance:.4f}")
        else:
            self.episodes_without_improvement += 1
            self.logger.info(
                f"No improvement for {self.episodes_without_improvement} evaluations "
                f"(best: {self.best_performance:.4f})"
            )
    
    def _should_early_stop(self) -> bool:
        """Check if early stopping criteria are met."""
        return self.episodes_without_improvement >= self.config.patience
    
    def _update_learning_rate(self, step_results: Dict[str, Any]):
        """Update learning rate based on scheduler type."""
        if self.config.lr_schedule_type == "plateau":
            # Use validation performance for plateau scheduler
            if hasattr(self, '_last_validation_performance'):
                self.lr_scheduler.step(self._last_validation_performance)
        else:
            # Step-based schedulers
            self.lr_scheduler.step()
    
    def _save_checkpoint(self, is_best: bool = False, emergency: bool = False):
        """Save training checkpoint."""
        try:
            # Prepare metrics for checkpoint
            metrics = {
                'mean_episode_reward': self.best_performance,
                'current_episode': self.current_episode,
                'current_step': self.current_step
            }
            
            # Prepare config
            config = {
                'training_config': self.config.__dict__,
                'ppo_config': self.ppo_config.__dict__
            }
            
            # Save checkpoint
            checkpoint_path = self.checkpoint_manager.save_checkpoint(
                model=self.model,
                optimizer=self.trainer.actor_optimizer,
                episode=self.current_episode,
                step=self.current_step,
                metrics=metrics,
                config=config,
                is_best=is_best
            )
            
            # Log checkpoint
            checkpoint_type = "emergency" if emergency else ("best" if is_best else "regular")
            self.logger.log_model_checkpoint(
                episode=self.current_episode,
                model_path=checkpoint_path,
                metrics=metrics
            )
            self.logger.info(f"Saved {checkpoint_type} checkpoint: {checkpoint_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save checkpoint: {e}")
    
    def _resume_from_checkpoint(self):
        """Resume training from checkpoint."""
        try:
            if self.config.checkpoint_path:
                # Load specific checkpoint
                checkpoint_data, checkpoint_info = self.checkpoint_manager.load_checkpoint(
                    self.config.checkpoint_path
                )
            else:
                # Load latest checkpoint
                checkpoint_data, checkpoint_info = self.checkpoint_manager.load_checkpoint()
            
            # Restore model state
            self.model.load_state_dict(checkpoint_data['model'])
            
            # Restore optimizer state
            if checkpoint_data['optimizer']:
                self.trainer.actor_optimizer.load_state_dict(checkpoint_data['optimizer'])
            
            # Restore training state
            self.current_episode = checkpoint_data['episode']
            self.current_step = checkpoint_data['step']
            
            if checkpoint_data['metrics']:
                self.best_performance = checkpoint_data['metrics'].get(
                    'mean_episode_reward', float('-inf')
                )
            
            self.logger.info(
                f"Resumed training from episode {self.current_episode}, "
                f"step {self.current_step}"
            )
            
        except Exception as e:
            self.logger.warning(f"Failed to resume from checkpoint: {e}")
            self.logger.info("Starting training from scratch")
    
    def _update_training_history(self, step_results: Dict[str, Any]):
        """Update training history with step results."""
        self.training_history['episodes'].append(self.current_episode)
        self.training_history['rewards'].append(step_results.get('mean_episode_reward', 0.0))
        self.training_history['losses'].append(step_results.get('policy_loss', 0.0))
    
    def _log_progress(self):
        """Log training progress."""
        progress_info = {
            'episodes_completed': self.current_episode,
            'total_episodes': self.config.total_episodes,
            'best_performance': self.best_performance,
            'episodes_without_improvement': self.episodes_without_improvement
        }
        
        self.logger.log_progress(
            current_episode=self.current_episode,
            total_episodes=self.config.total_episodes,
            additional_info=progress_info
        )
    
    def _cleanup_training(self):
        """Clean up training resources."""
        # Close environments
        for env in self.envs + self.validation_envs:
            if hasattr(env, 'close'):
                env.close()
        
        # Save final metrics
        self.logger.save_metrics_to_file()
        
        self.logger.info("Training cleanup completed")
    
    def _finalize_training(self) -> Dict[str, Any]:
        """Finalize training and return results."""
        # Save final checkpoint
        self._save_checkpoint()
        
        # Prepare final results
        results = {
            'total_episodes': self.current_episode,
            'total_steps': self.current_step,
            'best_performance': self.best_performance,
            'training_history': self.training_history,
            'final_model_path': self.checkpoint_manager.get_best_checkpoint(),
            'training_interrupted': self.training_interrupted
        }
        
        return results
    
    def evaluate_on_real_networks(self, 
                                 network_paths: List[str],
                                 save_results: bool = True) -> Dict[str, Any]:
        """
        Evaluate trained model on real networks.
        
        Args:
            network_paths: List of paths to real network files
            save_results: Whether to save evaluation results
            
        Returns:
            Dictionary with evaluation results
        """
        if not self.evaluator:
            self.logger.warning("Real network evaluator not available")
            return {}
        
        self.logger.info(f"Evaluating on {len(network_paths)} real networks")
        
        # Load best model
        try:
            checkpoint_data, _ = self.checkpoint_manager.load_checkpoint(load_best=True)
            self.model.load_state_dict(checkpoint_data['model'])
            self.model.eval()
        except Exception as e:
            self.logger.warning(f"Failed to load best model: {e}")
        
        # Run evaluation
        evaluation_results = self.evaluator.evaluate_model(
            model=self.model,
            network_paths=network_paths
        )
        
        if save_results:
            # Save results to file
            results_path = Path("results") / f"evaluation_{int(time.time())}.json"
            results_path.parent.mkdir(parents=True, exist_ok=True)
            
            import json
            with open(results_path, 'w') as f:
                json.dump(evaluation_results, f, indent=2)
            
            self.logger.info(f"Evaluation results saved to {results_path}")
        
        return evaluation_results
    
    def get_training_statistics(self) -> Dict[str, Any]:
        """Get comprehensive training statistics."""
        stats = {
            'current_episode': self.current_episode,
            'current_step': self.current_step,
            'best_performance': self.best_performance,
            'episodes_without_improvement': self.episodes_without_improvement,
            'training_history': self.training_history,
            'model_parameters': sum(p.numel() for p in self.model.parameters()),
            'trainable_parameters': sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        }
        
        # Add trainer statistics if available
        if hasattr(self.trainer, 'get_training_stats'):
            stats['trainer_stats'] = self.trainer.get_training_stats()
        
        return stats
    
    def stop_training(self):
        """Gracefully stop training."""
        self.logger.info("Training stop requested")
        self.training_interrupted = True
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self._cleanup_training()
        if self.logger:
            self.logger.close()


def create_training_manager(config_path: Optional[str] = None,
                          experiment_name: Optional[str] = None) -> TrainingManager:
    """
    Factory function to create a TrainingManager with default configuration.
    
    Args:
        config_path: Path to configuration file
        experiment_name: Name for the experiment
        
    Returns:
        Configured TrainingManager instance
    """
    # Load configuration
    config_manager = ConfigManager()
    
    if config_path:
        training_config_dict = config_manager.load_config("training", config_path)
    else:
        try:
            training_config_dict = config_manager.load_config("training")
        except FileNotFoundError:
            # Create default config
            config_manager.create_default_configs()
            training_config_dict = config_manager.load_config("training")
    
    # Create training config
    training_config = TrainingConfig(**training_config_dict.get('training', {}))
    if experiment_name:
        training_config.experiment_name = experiment_name
    
    # Create PPO config
    ppo_config = PPOConfig(**training_config_dict.get('ppo', {}))
    
    # Load model config
    try:
        model_config_dict = config_manager.load_config("model")
    except FileNotFoundError:
        model_config_dict = {}
    
    # Create model (placeholder - would need actual model creation)
    if ActorCritic:
        model = ActorCritic(
            # Model parameters would be loaded from config
            max_nodes=120,  # This should come from config
            **model_config_dict.get('model', {})
        )
    else:
        raise RuntimeError("ActorCritic model not available")
    
    # Create logger
    logger = Logger(
        name=experiment_name or "AAA-GDPPO",
        tensorboard=True,
        wandb_project="AAA-GDPPO" if experiment_name else None
    )
    
    # Create checkpoint manager
    checkpoint_manager = CheckpointManager(
        checkpoint_dir=f"checkpoints/{experiment_name}" if experiment_name else "checkpoints"
    )
    
    # Create training manager
    training_manager = TrainingManager(
        model=model,
        config=training_config,
        ppo_config=ppo_config,
        config_manager=config_manager,
        logger=logger,
        checkpoint_manager=checkpoint_manager
    )
    
    return training_manager