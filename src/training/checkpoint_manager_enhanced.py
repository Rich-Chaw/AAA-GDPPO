"""
Enhanced checkpoint management system for AAA-GDPPO.

This module provides advanced checkpointing capabilities including:
- Configurable frequency and retention policies
- Version compatibility and migration
- Complete training state persistence
- Best model selection with multiple criteria
- Automatic checkpoint cleanup and organization
- Distributed training checkpoint synchronization
"""

import os
import json
import shutil
import pickle
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Union, Callable
from dataclasses import dataclass, asdict
import time
import logging
from collections import defaultdict

try:
    import torch
    import torch.distributed as dist
    TORCH_AVAILABLE = True
    DISTRIBUTED_AVAILABLE = hasattr(dist, 'is_initialized')
except ImportError:
    TORCH_AVAILABLE = False
    DISTRIBUTED_AVAILABLE = False
    torch = None
    dist = None

try:
    from ..utils.checkpoint_manager import CheckpointManager, CheckpointInfo
    from ..utils.logger import Logger
except ImportError:
    # Fallback for direct execution
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    try:
        from utils.checkpoint_manager import CheckpointManager, CheckpointInfo
        from utils.logger import Logger
    except ImportError:
        CheckpointManager = None
        CheckpointInfo = None
        Logger = None


@dataclass
class CheckpointPolicy:
    """Configuration for checkpoint saving policy."""
    
    # Frequency settings
    save_frequency: int = 100  # Episodes between saves
    save_by_steps: bool = False  # Save by steps instead of episodes
    step_frequency: int = 10000  # Steps between saves (if save_by_steps=True)
    
    # Time-based saving
    save_by_time: bool = False  # Save by time intervals
    time_frequency: float = 3600.0  # Seconds between saves
    
    # Performance-based saving
    save_on_improvement: bool = True  # Save when performance improves
    improvement_threshold: float = 0.01  # Minimum improvement to trigger save
    
    # Retention policy
    max_checkpoints: int = 10  # Maximum regular checkpoints to keep
    max_best_checkpoints: int = 5  # Maximum best checkpoints to keep
    keep_every_n: Optional[int] = None  # Keep every N-th checkpoint permanently
    
    # Best model criteria
    best_metric: str = "mean_episode_reward"  # Metric for best model selection
    best_mode: str = "max"  # 'max' or 'min'
    multi_criteria: bool = False  # Use multiple criteria for best model
    criteria_weights: Dict[str, float] = None  # Weights for multi-criteria
    
    # Storage settings
    compress_checkpoints: bool = True  # Compress checkpoint files
    include_optimizer: bool = True  # Include optimizer state
    include_scheduler: bool = True  # Include scheduler state
    include_random_state: bool = True  # Include random number generator state
    
    # Validation
    validate_on_load: bool = True  # Validate checkpoints when loading
    backup_on_corruption: bool = True  # Create backup if corruption detected


@dataclass
class TrainingState:
    """Complete training state for persistence."""
    
    # Training progress
    episode: int = 0
    step: int = 0
    epoch: int = 0
    
    # Performance tracking
    best_performance: float = float('-inf')
    best_episode: int = 0
    episodes_without_improvement: int = 0
    
    # Training history
    training_history: Dict[str, List[float]] = None
    evaluation_history: Dict[str, List[float]] = None
    
    # Random states
    torch_rng_state: Optional[torch.Tensor] = None
    numpy_rng_state: Optional[Dict] = None
    python_rng_state: Optional[Tuple] = None
    
    # Custom state
    custom_state: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.training_history is None:
            self.training_history = defaultdict(list)
        if self.evaluation_history is None:
            self.evaluation_history = defaultdict(list)
        if self.custom_state is None:
            self.custom_state = {}


class EnhancedCheckpointManager:
    """
    Enhanced checkpoint manager with advanced features.
    
    Provides comprehensive checkpoint management including:
    - Flexible saving policies
    - Multi-criteria best model selection
    - Complete training state persistence
    - Version compatibility handling
    - Distributed training support
    """
    
    def __init__(self,
                 checkpoint_dir: Optional[str] = None,
                 policy: Optional[CheckpointPolicy] = None,
                 logger: Optional[Logger] = None):
        """
        Initialize EnhancedCheckpointManager.
        
        Args:
            checkpoint_dir: Directory for saving checkpoints
            policy: Checkpoint saving policy
            logger: Logger instance
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for checkpoint management")
        
        self.checkpoint_dir = Path(checkpoint_dir or "checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.policy = policy or CheckpointPolicy()
        self.logger = logger or logging.getLogger(__name__)
        
        # Initialize base checkpoint manager
        if CheckpointManager:
            self.base_manager = CheckpointManager(
                checkpoint_dir=str(self.checkpoint_dir),
                max_checkpoints=self.policy.max_checkpoints,
                save_optimizer=self.policy.include_optimizer,
                metric_for_best=self.policy.best_metric,
                metric_mode=self.policy.best_mode
            )
        else:
            self.base_manager = None
        
        # State tracking
        self.training_state = TrainingState()
        self.last_save_time = time.time()
        self.last_save_episode = 0
        self.last_save_step = 0
        
        # Best model tracking
        self.best_checkpoints: List[CheckpointInfo] = []
        self.performance_history: List[Tuple[int, float]] = []
        
        # Version compatibility
        self.checkpoint_version = "1.0"
        self.compatibility_handlers = {}
        
        # Distributed training support
        self.is_distributed = DISTRIBUTED_AVAILABLE and dist.is_initialized() if dist else False
        self.is_main_process = not self.is_distributed or dist.get_rank() == 0
        
        # Load existing state
        self._load_manager_state()
        
        self.logger.info(f"Enhanced checkpoint manager initialized: {self.checkpoint_dir}")
    
    def should_save_checkpoint(self,
                              episode: int,
                              step: int,
                              metrics: Optional[Dict[str, float]] = None) -> bool:
        """
        Determine if a checkpoint should be saved based on policy.
        
        Args:
            episode: Current episode number
            step: Current step number
            metrics: Current performance metrics
            
        Returns:
            True if checkpoint should be saved
        """
        current_time = time.time()
        
        # Frequency-based saving
        if self.policy.save_by_steps:
            if step - self.last_save_step >= self.policy.step_frequency:
                return True
        else:
            if episode - self.last_save_episode >= self.policy.save_frequency:
                return True
        
        # Time-based saving
        if self.policy.save_by_time:
            if current_time - self.last_save_time >= self.policy.time_frequency:
                return True
        
        # Performance-based saving
        if self.policy.save_on_improvement and metrics:
            if self._is_performance_improvement(metrics):
                return True
        
        return False
    
    def save_checkpoint(self,
                       model: torch.nn.Module,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                       episode: int = 0,
                       step: int = 0,
                       metrics: Optional[Dict[str, float]] = None,
                       custom_state: Optional[Dict[str, Any]] = None,
                       force_save: bool = False,
                       checkpoint_name: Optional[str] = None) -> Optional[str]:
        """
        Save comprehensive checkpoint.
        
        Args:
            model: Model to save
            optimizer: Optimizer to save
            scheduler: Learning rate scheduler to save
            episode: Current episode number
            step: Current step number
            metrics: Performance metrics
            custom_state: Custom state to save
            force_save: Force save regardless of policy
            checkpoint_name: Custom checkpoint name
            
        Returns:
            Path to saved checkpoint or None if not saved
        """
        # Check if we should save (unless forced)
        if not force_save and not self.should_save_checkpoint(episode, step, metrics):
            return None
        
        # Only main process saves in distributed training
        if not self.is_main_process:
            return None
        
        try:
            # Update training state
            self.training_state.episode = episode
            self.training_state.step = step
            
            if metrics:
                # Update performance tracking
                current_performance = metrics.get(self.policy.best_metric, float('-inf'))
                if current_performance > self.training_state.best_performance:
                    self.training_state.best_performance = current_performance
                    self.training_state.best_episode = episode
                    self.training_state.episodes_without_improvement = 0
                else:
                    self.training_state.episodes_without_improvement += 1
                
                # Update history
                for key, value in metrics.items():
                    self.training_state.training_history[key].append(value)
            
            # Capture random states
            if self.policy.include_random_state:
                self._capture_random_states()
            
            # Add custom state
            if custom_state:
                self.training_state.custom_state.update(custom_state)
            
            # Create checkpoint directory
            if checkpoint_name is None:
                checkpoint_name = f"checkpoint_ep{episode:06d}_step{step:08d}"
            
            checkpoint_path = self.checkpoint_dir / checkpoint_name
            checkpoint_path.mkdir(parents=True, exist_ok=True)
            
            # Save model
            model_path = checkpoint_path / "model.pt"
            if self.policy.compress_checkpoints:
                torch.save(model.state_dict(), model_path, _use_new_zipfile_serialization=True)
            else:
                torch.save(model.state_dict(), model_path)
            
            # Save optimizer
            optimizer_path = None
            if optimizer and self.policy.include_optimizer:
                optimizer_path = checkpoint_path / "optimizer.pt"
                torch.save(optimizer.state_dict(), optimizer_path)
            
            # Save scheduler
            scheduler_path = None
            if scheduler and self.policy.include_scheduler:
                scheduler_path = checkpoint_path / "scheduler.pt"
                torch.save(scheduler.state_dict(), scheduler_path)
            
            # Save training state
            training_state_path = checkpoint_path / "training_state.pkl"
            with open(training_state_path, 'wb') as f:
                pickle.dump(asdict(self.training_state), f)
            
            # Save metadata
            metadata = {
                "version": self.checkpoint_version,
                "timestamp": time.time(),
                "episode": episode,
                "step": step,
                "metrics": metrics or {},
                "model_path": str(model_path),
                "optimizer_path": str(optimizer_path) if optimizer_path else None,
                "scheduler_path": str(scheduler_path) if scheduler_path else None,
                "training_state_path": str(training_state_path),
                "policy": asdict(self.policy)
            }
            
            metadata_path = checkpoint_path / "metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # Create checkpoint info
            checkpoint_info = CheckpointInfo(
                episode=episode,
                step=step,
                timestamp=time.time(),
                model_path=str(model_path),
                optimizer_path=str(optimizer_path) if optimizer_path else None,
                metrics=metrics,
                config={"checkpoint_path": str(checkpoint_path)}
            )
            
            # Update tracking
            self.last_save_time = time.time()
            self.last_save_episode = episode
            self.last_save_step = step
            
            # Handle best model tracking
            is_best = self._update_best_checkpoints(checkpoint_info)
            
            # Cleanup old checkpoints
            self._cleanup_checkpoints()
            
            # Save manager state
            self._save_manager_state()
            
            checkpoint_type = "best" if is_best else "regular"
            self.logger.info(f"Saved {checkpoint_type} checkpoint: {checkpoint_path}")
            
            return str(checkpoint_path)
            
        except Exception as e:
            self.logger.error(f"Failed to save checkpoint: {e}")
            return None
    
    def load_checkpoint(self,
                       checkpoint_path: Optional[str] = None,
                       load_best: bool = False,
                       load_latest: bool = False,
                       model: Optional[torch.nn.Module] = None,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                       strict: bool = True) -> Tuple[Dict[str, Any], TrainingState]:
        """
        Load comprehensive checkpoint.
        
        Args:
            checkpoint_path: Specific checkpoint path to load
            load_best: Load best checkpoint
            load_latest: Load latest checkpoint
            model: Model to load state into
            optimizer: Optimizer to load state into
            scheduler: Scheduler to load state into
            strict: Strict loading for model state dict
            
        Returns:
            Tuple of (checkpoint_data, training_state)
        """
        # Determine which checkpoint to load
        if load_best:
            if not self.best_checkpoints:
                raise ValueError("No best checkpoint available")
            checkpoint_info = self.best_checkpoints[0]  # Best is first
            checkpoint_path = Path(checkpoint_info.config["checkpoint_path"])
        elif load_latest:
            checkpoint_path = self._find_latest_checkpoint()
            if not checkpoint_path:
                raise ValueError("No checkpoints available")
        elif checkpoint_path:
            checkpoint_path = Path(checkpoint_path)
        else:
            raise ValueError("Must specify checkpoint_path, load_best=True, or load_latest=True")
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        try:
            # Load metadata
            metadata_path = checkpoint_path / "metadata.json"
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            # Version compatibility check
            checkpoint_version = metadata.get("version", "1.0")
            if checkpoint_version != self.checkpoint_version:
                self.logger.warning(f"Loading checkpoint with different version: {checkpoint_version}")
                if checkpoint_version in self.compatibility_handlers:
                    metadata = self.compatibility_handlers[checkpoint_version](metadata)
            
            # Load model
            model_data = None
            if metadata["model_path"]:
                model_data = torch.load(metadata["model_path"], map_location='cpu')
                if model is not None:
                    model.load_state_dict(model_data, strict=strict)
            
            # Load optimizer
            optimizer_data = None
            if metadata["optimizer_path"] and Path(metadata["optimizer_path"]).exists():
                optimizer_data = torch.load(metadata["optimizer_path"], map_location='cpu')
                if optimizer is not None:
                    optimizer.load_state_dict(optimizer_data)
            
            # Load scheduler
            scheduler_data = None
            if metadata["scheduler_path"] and Path(metadata["scheduler_path"]).exists():
                scheduler_data = torch.load(metadata["scheduler_path"], map_location='cpu')
                if scheduler is not None:
                    scheduler.load_state_dict(scheduler_data)
            
            # Load training state
            training_state = TrainingState()
            if metadata["training_state_path"] and Path(metadata["training_state_path"]).exists():
                with open(metadata["training_state_path"], 'rb') as f:
                    state_dict = pickle.load(f)
                    training_state = TrainingState(**state_dict)
            
            # Restore random states
            if self.policy.include_random_state:
                self._restore_random_states(training_state)
            
            # Update internal state
            self.training_state = training_state
            
            checkpoint_data = {
                "model": model_data,
                "optimizer": optimizer_data,
                "scheduler": scheduler_data,
                "metadata": metadata,
                "episode": metadata["episode"],
                "step": metadata["step"],
                "metrics": metadata["metrics"]
            }
            
            self.logger.info(f"Loaded checkpoint from: {checkpoint_path}")
            
            return checkpoint_data, training_state
            
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {e}")
            
            # Try backup if available and corruption handling is enabled
            if self.policy.backup_on_corruption:
                backup_path = checkpoint_path.with_suffix('.backup')
                if backup_path.exists():
                    self.logger.info(f"Attempting to load from backup: {backup_path}")
                    return self.load_checkpoint(str(backup_path), model=model, 
                                              optimizer=optimizer, scheduler=scheduler, strict=strict)
            
            raise
    
    def create_backup(self, checkpoint_path: str) -> str:
        """
        Create backup of checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint to backup
            
        Returns:
            Path to backup
        """
        checkpoint_path = Path(checkpoint_path)
        backup_path = checkpoint_path.with_suffix('.backup')
        
        if checkpoint_path.is_dir():
            shutil.copytree(checkpoint_path, backup_path, dirs_exist_ok=True)
        else:
            shutil.copy2(checkpoint_path, backup_path)
        
        self.logger.info(f"Created backup: {backup_path}")
        return str(backup_path)
    
    def validate_checkpoint(self, checkpoint_path: str) -> bool:
        """
        Validate checkpoint integrity.
        
        Args:
            checkpoint_path: Path to checkpoint to validate
            
        Returns:
            True if checkpoint is valid
        """
        try:
            checkpoint_path = Path(checkpoint_path)
            
            # Check if directory exists
            if not checkpoint_path.exists():
                return False
            
            # Check metadata
            metadata_path = checkpoint_path / "metadata.json"
            if not metadata_path.exists():
                return False
            
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            # Check required files
            required_files = ["model.pt"]
            for file_name in required_files:
                file_path = checkpoint_path / file_name
                if not file_path.exists():
                    return False
            
            # Try loading model
            model_path = checkpoint_path / "model.pt"
            torch.load(model_path, map_location='cpu')
            
            return True
            
        except Exception as e:
            self.logger.warning(f"Checkpoint validation failed: {e}")
            return False
    
    def list_checkpoints(self, 
                        sort_by: str = "timestamp",
                        ascending: bool = False) -> List[Dict[str, Any]]:
        """
        List all available checkpoints.
        
        Args:
            sort_by: Sort criteria ('timestamp', 'episode', 'step', 'performance')
            ascending: Sort order
            
        Returns:
            List of checkpoint information
        """
        checkpoints = []
        
        for checkpoint_dir in self.checkpoint_dir.iterdir():
            if not checkpoint_dir.is_dir():
                continue
            
            metadata_path = checkpoint_dir / "metadata.json"
            if not metadata_path.exists():
                continue
            
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                checkpoint_info = {
                    "path": str(checkpoint_dir),
                    "name": checkpoint_dir.name,
                    "episode": metadata.get("episode", 0),
                    "step": metadata.get("step", 0),
                    "timestamp": metadata.get("timestamp", 0),
                    "metrics": metadata.get("metrics", {}),
                    "is_valid": self.validate_checkpoint(str(checkpoint_dir))
                }
                
                checkpoints.append(checkpoint_info)
                
            except Exception as e:
                self.logger.warning(f"Failed to read checkpoint metadata: {checkpoint_dir}: {e}")
        
        # Sort checkpoints
        if sort_by == "timestamp":
            checkpoints.sort(key=lambda x: x["timestamp"], reverse=not ascending)
        elif sort_by == "episode":
            checkpoints.sort(key=lambda x: x["episode"], reverse=not ascending)
        elif sort_by == "step":
            checkpoints.sort(key=lambda x: x["step"], reverse=not ascending)
        elif sort_by == "performance":
            metric_key = self.policy.best_metric
            checkpoints.sort(
                key=lambda x: x["metrics"].get(metric_key, float('-inf')), 
                reverse=not ascending
            )
        
        return checkpoints
    
    def cleanup_corrupted_checkpoints(self):
        """Remove corrupted checkpoints."""
        checkpoints = self.list_checkpoints()
        
        for checkpoint in checkpoints:
            if not checkpoint["is_valid"]:
                try:
                    shutil.rmtree(checkpoint["path"])
                    self.logger.info(f"Removed corrupted checkpoint: {checkpoint['name']}")
                except Exception as e:
                    self.logger.warning(f"Failed to remove corrupted checkpoint: {e}")
    
    def export_checkpoint(self, 
                         checkpoint_path: str,
                         export_path: str,
                         include_optimizer: bool = False,
                         include_training_state: bool = False):
        """
        Export checkpoint for sharing or deployment.
        
        Args:
            checkpoint_path: Source checkpoint path
            export_path: Destination export path
            include_optimizer: Include optimizer state
            include_training_state: Include training state
        """
        checkpoint_path = Path(checkpoint_path)
        export_path = Path(export_path)
        export_path.mkdir(parents=True, exist_ok=True)
        
        # Copy model
        model_src = checkpoint_path / "model.pt"
        model_dst = export_path / "model.pt"
        shutil.copy2(model_src, model_dst)
        
        # Copy metadata
        metadata_src = checkpoint_path / "metadata.json"
        metadata_dst = export_path / "metadata.json"
        shutil.copy2(metadata_src, metadata_dst)
        
        # Optionally copy optimizer
        if include_optimizer:
            optimizer_src = checkpoint_path / "optimizer.pt"
            if optimizer_src.exists():
                optimizer_dst = export_path / "optimizer.pt"
                shutil.copy2(optimizer_src, optimizer_dst)
        
        # Optionally copy training state
        if include_training_state:
            state_src = checkpoint_path / "training_state.pkl"
            if state_src.exists():
                state_dst = export_path / "training_state.pkl"
                shutil.copy2(state_src, state_dst)
        
        self.logger.info(f"Exported checkpoint to: {export_path}")
    
    def _is_performance_improvement(self, metrics: Dict[str, float]) -> bool:
        """Check if current metrics represent an improvement."""
        if self.policy.best_metric not in metrics:
            return False
        
        current_performance = metrics[self.policy.best_metric]
        
        if self.policy.multi_criteria and self.policy.criteria_weights:
            # Multi-criteria evaluation
            current_score = self._calculate_multi_criteria_score(metrics)
            best_score = self._calculate_multi_criteria_score(
                {"best_performance": self.training_state.best_performance}
            )
            
            if self.policy.best_mode == "max":
                return current_score > best_score + self.policy.improvement_threshold
            else:
                return current_score < best_score - self.policy.improvement_threshold
        else:
            # Single criterion evaluation
            if self.policy.best_mode == "max":
                return current_performance > self.training_state.best_performance + self.policy.improvement_threshold
            else:
                return current_performance < self.training_state.best_performance - self.policy.improvement_threshold
    
    def _calculate_multi_criteria_score(self, metrics: Dict[str, float]) -> float:
        """Calculate weighted multi-criteria score."""
        if not self.policy.criteria_weights:
            return metrics.get(self.policy.best_metric, 0.0)
        
        score = 0.0
        total_weight = 0.0
        
        for metric, weight in self.policy.criteria_weights.items():
            if metric in metrics:
                score += metrics[metric] * weight
                total_weight += weight
        
        return score / total_weight if total_weight > 0 else 0.0
    
    def _update_best_checkpoints(self, checkpoint_info: CheckpointInfo) -> bool:
        """Update best checkpoints list."""
        if not checkpoint_info.metrics:
            return False
        
        current_performance = checkpoint_info.metrics.get(self.policy.best_metric)
        if current_performance is None:
            return False
        
        # Check if this is a new best
        is_new_best = False
        if not self.best_checkpoints:
            is_new_best = True
        else:
            best_performance = self.best_checkpoints[0].metrics.get(self.policy.best_metric, float('-inf'))
            if self.policy.best_mode == "max":
                is_new_best = current_performance > best_performance
            else:
                is_new_best = current_performance < best_performance
        
        if is_new_best:
            # Add to beginning of list
            self.best_checkpoints.insert(0, checkpoint_info)
        else:
            # Insert in sorted order
            inserted = False
            for i, best_cp in enumerate(self.best_checkpoints):
                best_perf = best_cp.metrics.get(self.policy.best_metric, float('-inf'))
                
                if self.policy.best_mode == "max":
                    if current_performance > best_perf:
                        self.best_checkpoints.insert(i, checkpoint_info)
                        inserted = True
                        break
                else:
                    if current_performance < best_perf:
                        self.best_checkpoints.insert(i, checkpoint_info)
                        inserted = True
                        break
            
            if not inserted:
                self.best_checkpoints.append(checkpoint_info)
        
        # Limit number of best checkpoints
        if len(self.best_checkpoints) > self.policy.max_best_checkpoints:
            self.best_checkpoints = self.best_checkpoints[:self.policy.max_best_checkpoints]
        
        return is_new_best
    
    def _cleanup_checkpoints(self):
        """Clean up old checkpoints according to policy."""
        checkpoints = self.list_checkpoints(sort_by="timestamp", ascending=False)
        
        # Keep recent checkpoints
        checkpoints_to_keep = set()
        
        # Keep best checkpoints
        for best_cp in self.best_checkpoints:
            checkpoints_to_keep.add(best_cp.config.get("checkpoint_path"))
        
        # Keep every N-th checkpoint if specified
        if self.policy.keep_every_n:
            for i, cp in enumerate(checkpoints):
                if cp["episode"] % self.policy.keep_every_n == 0:
                    checkpoints_to_keep.add(cp["path"])
        
        # Keep most recent checkpoints
        for cp in checkpoints[:self.policy.max_checkpoints]:
            checkpoints_to_keep.add(cp["path"])
        
        # Remove old checkpoints
        for cp in checkpoints[self.policy.max_checkpoints:]:
            if cp["path"] not in checkpoints_to_keep:
                try:
                    shutil.rmtree(cp["path"])
                    self.logger.debug(f"Removed old checkpoint: {cp['name']}")
                except Exception as e:
                    self.logger.warning(f"Failed to remove checkpoint: {e}")
    
    def _capture_random_states(self):
        """Capture random number generator states."""
        self.training_state.torch_rng_state = torch.get_rng_state()
        
        try:
            import numpy as np
            self.training_state.numpy_rng_state = np.random.get_state()
        except ImportError:
            pass
        
        try:
            import random
            self.training_state.python_rng_state = random.getstate()
        except ImportError:
            pass
    
    def _restore_random_states(self, training_state: TrainingState):
        """Restore random number generator states."""
        if training_state.torch_rng_state is not None:
            torch.set_rng_state(training_state.torch_rng_state)
        
        if training_state.numpy_rng_state is not None:
            try:
                import numpy as np
                np.random.set_state(training_state.numpy_rng_state)
            except ImportError:
                pass
        
        if training_state.python_rng_state is not None:
            try:
                import random
                random.setstate(training_state.python_rng_state)
            except ImportError:
                pass
    
    def _find_latest_checkpoint(self) -> Optional[Path]:
        """Find the latest checkpoint."""
        checkpoints = self.list_checkpoints(sort_by="timestamp", ascending=False)
        return Path(checkpoints[0]["path"]) if checkpoints else None
    
    def _save_manager_state(self):
        """Save checkpoint manager state."""
        state = {
            "training_state": asdict(self.training_state),
            "best_checkpoints": [asdict(cp) for cp in self.best_checkpoints],
            "performance_history": self.performance_history,
            "last_save_time": self.last_save_time,
            "last_save_episode": self.last_save_episode,
            "last_save_step": self.last_save_step
        }
        
        state_path = self.checkpoint_dir / "manager_state.json"
        with open(state_path, 'w') as f:
            json.dump(state, f, indent=2, default=str)
    
    def _load_manager_state(self):
        """Load checkpoint manager state."""
        state_path = self.checkpoint_dir / "manager_state.json"
        
        if not state_path.exists():
            return
        
        try:
            with open(state_path, 'r') as f:
                state = json.load(f)
            
            # Restore training state
            if "training_state" in state:
                self.training_state = TrainingState(**state["training_state"])
            
            # Restore best checkpoints
            if "best_checkpoints" in state:
                self.best_checkpoints = [
                    CheckpointInfo.from_dict(cp_data) 
                    for cp_data in state["best_checkpoints"]
                ]
            
            # Restore other state
            self.performance_history = state.get("performance_history", [])
            self.last_save_time = state.get("last_save_time", time.time())
            self.last_save_episode = state.get("last_save_episode", 0)
            self.last_save_step = state.get("last_save_step", 0)
            
        except Exception as e:
            self.logger.warning(f"Failed to load manager state: {e}")


def create_enhanced_checkpoint_manager(checkpoint_dir: str = "checkpoints",
                                     **policy_kwargs) -> EnhancedCheckpointManager:
    """
    Factory function to create an EnhancedCheckpointManager.
    
    Args:
        checkpoint_dir: Directory for checkpoints
        **policy_kwargs: Policy configuration arguments
        
    Returns:
        Configured EnhancedCheckpointManager instance
    """
    policy = CheckpointPolicy(**policy_kwargs)
    logger = Logger(name="CheckpointManager") if Logger else None
    
    return EnhancedCheckpointManager(
        checkpoint_dir=checkpoint_dir,
        policy=policy,
        logger=logger
    )