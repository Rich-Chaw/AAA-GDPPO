"""
Checkpoint management system for AAA-GDPPO.

This module provides utilities for:
- Model checkpointing and loading
- Training state persistence
- Best model selection and retention
- Automatic checkpoint cleanup
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict
import time
import glob

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None


@dataclass
class CheckpointInfo:
    """Information about a model checkpoint."""
    episode: int
    step: int
    timestamp: float
    model_path: str
    optimizer_path: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    config: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CheckpointInfo':
        """Create from dictionary."""
        return cls(**data)


class CheckpointManager:
    """
    Manages model checkpoints and training state persistence.
    
    Features:
    - Automatic checkpoint saving at specified intervals
    - Best model tracking based on metrics
    - Checkpoint cleanup to manage disk space
    - Training resumption from checkpoints
    """
    
    def __init__(self,
                 checkpoint_dir: Optional[str] = None,
                 max_checkpoints: int = 5,
                 save_optimizer: bool = True,
                 metric_for_best: str = "total_reward",
                 metric_mode: str = "max"):
        """
        Initialize CheckpointManager.
        
        Args:
            checkpoint_dir: Directory for saving checkpoints
            max_checkpoints: Maximum number of checkpoints to keep
            save_optimizer: Whether to save optimizer state
            metric_for_best: Metric name for determining best model
            metric_mode: 'max' or 'min' for best model selection
        """
        if checkpoint_dir is None:
            self.checkpoint_dir = Path("checkpoints")
        else:
            self.checkpoint_dir = Path(checkpoint_dir)
        
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_checkpoints = max_checkpoints
        self.save_optimizer = save_optimizer
        self.metric_for_best = metric_for_best
        self.metric_mode = metric_mode
        
        # Track checkpoints
        self.checkpoints: List[CheckpointInfo] = []
        self.best_checkpoint: Optional[CheckpointInfo] = None
        
        # Load existing checkpoint info
        self._load_checkpoint_registry()
    
    def save_checkpoint(self,
                       model: Any,
                       optimizer: Optional[Any] = None,
                       episode: int = 0,
                       step: int = 0,
                       metrics: Optional[Dict[str, float]] = None,
                       config: Optional[Dict[str, Any]] = None,
                       is_best: bool = False) -> str:
        """
        Save model checkpoint.
        
        Args:
            model: Model to save
            optimizer: Optimizer to save (optional)
            episode: Current episode number
            step: Current step number
            metrics: Performance metrics
            config: Model configuration
            is_best: Whether this is the best model so far
            
        Returns:
            Path to saved checkpoint
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available for checkpoint saving")
        
        timestamp = time.time()
        checkpoint_name = f"checkpoint_ep{episode:06d}_step{step:08d}"
        
        # Create checkpoint directory
        checkpoint_path = self.checkpoint_dir / checkpoint_name
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = checkpoint_path / "model.pt"
        if hasattr(model, 'state_dict'):
            torch.save(model.state_dict(), model_path)
        else:
            torch.save(model, model_path)
        
        # Save optimizer
        optimizer_path = None
        if optimizer is not None and self.save_optimizer:
            optimizer_path = checkpoint_path / "optimizer.pt"
            torch.save(optimizer.state_dict(), optimizer_path)
        
        # Save metadata
        metadata = {
            "episode": episode,
            "step": step,
            "timestamp": timestamp,
            "metrics": metrics or {},
            "config": config or {}
        }
        
        metadata_path = checkpoint_path / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Create checkpoint info
        checkpoint_info = CheckpointInfo(
            episode=episode,
            step=step,
            timestamp=timestamp,
            model_path=str(model_path),
            optimizer_path=str(optimizer_path) if optimizer_path else None,
            metrics=metrics,
            config=config
        )
        
        # Add to registry
        self.checkpoints.append(checkpoint_info)
        
        # Update best checkpoint
        if is_best or self._is_best_checkpoint(checkpoint_info):
            self.best_checkpoint = checkpoint_info
            # Save best model separately
            best_model_path = self.checkpoint_dir / "best_model.pt"
            shutil.copy2(model_path, best_model_path)
        
        # Cleanup old checkpoints
        self._cleanup_checkpoints()
        
        # Save registry
        self._save_checkpoint_registry()
        
        return str(checkpoint_path)
    
    def load_checkpoint(self, 
                       checkpoint_path: Optional[str] = None,
                       load_best: bool = False) -> Tuple[Dict[str, Any], CheckpointInfo]:
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to specific checkpoint. If None, loads latest
            load_best: Whether to load the best checkpoint
            
        Returns:
            Tuple of (checkpoint_data, checkpoint_info)
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available for checkpoint loading")
        
        if load_best:
            if self.best_checkpoint is None:
                raise ValueError("No best checkpoint available")
            checkpoint_info = self.best_checkpoint
        elif checkpoint_path is not None:
            # Find checkpoint info by path
            checkpoint_info = None
            for cp in self.checkpoints:
                if checkpoint_path in cp.model_path:
                    checkpoint_info = cp
                    break
            if checkpoint_info is None:
                raise ValueError(f"Checkpoint not found: {checkpoint_path}")
        else:
            # Load latest checkpoint
            if not self.checkpoints:
                raise ValueError("No checkpoints available")
            checkpoint_info = max(self.checkpoints, key=lambda x: x.timestamp)
        
        # Load model
        model_data = torch.load(checkpoint_info.model_path, map_location='cpu')
        
        # Load optimizer if available
        optimizer_data = None
        if checkpoint_info.optimizer_path and os.path.exists(checkpoint_info.optimizer_path):
            optimizer_data = torch.load(checkpoint_info.optimizer_path, map_location='cpu')
        
        checkpoint_data = {
            "model": model_data,
            "optimizer": optimizer_data,
            "episode": checkpoint_info.episode,
            "step": checkpoint_info.step,
            "metrics": checkpoint_info.metrics,
            "config": checkpoint_info.config
        }
        
        return checkpoint_data, checkpoint_info
    
    def get_latest_checkpoint(self) -> Optional[CheckpointInfo]:
        """Get information about the latest checkpoint."""
        if not self.checkpoints:
            return None
        return max(self.checkpoints, key=lambda x: x.timestamp)
    
    def get_best_checkpoint(self) -> Optional[CheckpointInfo]:
        """Get information about the best checkpoint."""
        return self.best_checkpoint
    
    def list_checkpoints(self) -> List[CheckpointInfo]:
        """Get list of all available checkpoints."""
        return sorted(self.checkpoints, key=lambda x: x.timestamp, reverse=True)
    
    def delete_checkpoint(self, checkpoint_info: CheckpointInfo):
        """Delete a specific checkpoint."""
        # Safety check: ensure the checkpoint path is within our checkpoint directory
        checkpoint_path = Path(checkpoint_info.model_path).parent
        
        # Resolve absolute paths to prevent directory traversal attacks
        checkpoint_abs = checkpoint_path.resolve()
        checkpoint_dir_abs = self.checkpoint_dir.resolve()
        
        # Verify the checkpoint is actually within our checkpoint directory
        try:
            checkpoint_abs.relative_to(checkpoint_dir_abs)
        except ValueError:
            # Path is outside checkpoint directory - don't delete
            print(f"Warning: Checkpoint path {checkpoint_path} is outside checkpoint directory {self.checkpoint_dir}")
            print("Skipping deletion for safety")
            return
        
        # Remove files only if they exist and are in the right place
        if checkpoint_path.exists() and checkpoint_path.is_dir():
            try:
                shutil.rmtree(checkpoint_path)
                print(f"Deleted checkpoint directory: {checkpoint_path}")
            except Exception as e:
                print(f"Warning: Failed to delete checkpoint directory {checkpoint_path}: {e}")
        
        # Remove from registry
        self.checkpoints = [cp for cp in self.checkpoints if cp != checkpoint_info]
        
        # Update best if necessary
        if self.best_checkpoint == checkpoint_info:
            self.best_checkpoint = None
            # Find new best
            for cp in self.checkpoints:
                if self._is_best_checkpoint(cp):
                    self.best_checkpoint = cp
                    break
        
        self._save_checkpoint_registry()
    
    def cleanup_old_checkpoints(self, keep_count: Optional[int] = None):
        """Remove old checkpoints, keeping only the most recent ones."""
        if keep_count is None:
            keep_count = self.max_checkpoints
        
        if len(self.checkpoints) <= keep_count:
            return
        
        # Sort by timestamp and keep the most recent
        sorted_checkpoints = sorted(self.checkpoints, key=lambda x: x.timestamp, reverse=True)
        
        # Always keep the best checkpoint
        checkpoints_to_keep = sorted_checkpoints[:keep_count]
        if self.best_checkpoint and self.best_checkpoint not in checkpoints_to_keep:
            checkpoints_to_keep.append(self.best_checkpoint)
        
        # Delete old checkpoints
        for cp in self.checkpoints:
            if cp not in checkpoints_to_keep:
                self.delete_checkpoint(cp)
    
    def _is_best_checkpoint(self, checkpoint_info: CheckpointInfo) -> bool:
        """Check if this checkpoint is the best so far."""
        if not checkpoint_info.metrics or self.metric_for_best not in checkpoint_info.metrics:
            return False
        
        current_metric = checkpoint_info.metrics[self.metric_for_best]
        
        if self.best_checkpoint is None:
            return True
        
        if not self.best_checkpoint.metrics or self.metric_for_best not in self.best_checkpoint.metrics:
            return True
        
        best_metric = self.best_checkpoint.metrics[self.metric_for_best]
        
        if self.metric_mode == "max":
            return current_metric > best_metric
        else:
            return current_metric < best_metric
    
    def _cleanup_checkpoints(self):
        """Remove excess checkpoints."""
        if len(self.checkpoints) > self.max_checkpoints:
            self.cleanup_old_checkpoints()
    
    def _save_checkpoint_registry(self):
        """Save checkpoint registry to file."""
        registry_path = self.checkpoint_dir / "checkpoint_registry.json"
        
        registry_data = {
            "checkpoints": [cp.to_dict() for cp in self.checkpoints],
            "best_checkpoint": self.best_checkpoint.to_dict() if self.best_checkpoint else None,
            "config": {
                "max_checkpoints": self.max_checkpoints,
                "metric_for_best": self.metric_for_best,
                "metric_mode": self.metric_mode
            }
        }
        
        with open(registry_path, 'w') as f:
            json.dump(registry_data, f, indent=2)
    
    def _load_checkpoint_registry(self):
        """Load checkpoint registry from file."""
        registry_path = self.checkpoint_dir / "checkpoint_registry.json"
        
        if not registry_path.exists():
            return
        
        try:
            with open(registry_path, 'r') as f:
                registry_data = json.load(f)
            
            # Load checkpoints
            self.checkpoints = [
                CheckpointInfo.from_dict(cp_data) 
                for cp_data in registry_data.get("checkpoints", [])
            ]
            
            # Load best checkpoint
            best_data = registry_data.get("best_checkpoint")
            if best_data:
                self.best_checkpoint = CheckpointInfo.from_dict(best_data)
            
            # Verify checkpoint files still exist
            self._verify_checkpoints()
            
        except Exception as e:
            print(f"Warning: Failed to load checkpoint registry: {e}")
            self.checkpoints = []
            self.best_checkpoint = None
    
    def _verify_checkpoints(self):
        """Verify that checkpoint files still exist and remove invalid entries."""
        valid_checkpoints = []
        
        for cp in self.checkpoints:
            if os.path.exists(cp.model_path):
                valid_checkpoints.append(cp)
        
        self.checkpoints = valid_checkpoints
        
        # Verify best checkpoint
        if self.best_checkpoint and not os.path.exists(self.best_checkpoint.model_path):
            self.best_checkpoint = None


def get_default_checkpoint_manager(**kwargs) -> CheckpointManager:
    """
    Get a default CheckpointManager instance.
    
    Args:
        **kwargs: Additional arguments for CheckpointManager
        
    Returns:
        CheckpointManager instance
    """
    return CheckpointManager(**kwargs)