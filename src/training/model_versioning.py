"""
Model versioning and compatibility system for AAA-GDPPO.

This module provides model version management including:
- Model version tracking and compatibility
- Automatic model migration between versions
- Model registry and deployment management
- Configuration compatibility checking
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Callable, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import logging

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None

try:
    from ..utils.logger import Logger
except ImportError:
    # Fallback for direct execution
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    try:
        from utils.logger import Logger
    except ImportError:
        Logger = None


@dataclass
class ModelVersion:
    """Model version information."""
    
    version: str
    major: int
    minor: int
    patch: int
    
    # Metadata
    name: str
    description: str
    author: str
    created_at: str
    
    # Compatibility
    compatible_versions: List[str]
    breaking_changes: List[str]
    
    # Model info
    architecture_hash: str
    config_hash: str
    parameter_count: int
    
    # Files
    model_path: str
    config_path: str
    
    @classmethod
    def from_string(cls, version_string: str) -> 'ModelVersion':
        """Create ModelVersion from version string (e.g., '1.2.3')."""
        parts = version_string.split('.')
        if len(parts) != 3:
            raise ValueError(f"Invalid version string: {version_string}")
        
        major, minor, patch = map(int, parts)
        
        return cls(
            version=version_string,
            major=major,
            minor=minor,
            patch=patch,
            name="",
            description="",
            author="",
            created_at=datetime.now().isoformat(),
            compatible_versions=[],
            breaking_changes=[],
            architecture_hash="",
            config_hash="",
            parameter_count=0,
            model_path="",
            config_path=""
        )
    
    def is_compatible_with(self, other_version: str) -> bool:
        """Check if this version is compatible with another version."""
        if other_version == self.version:
            return True
        
        return other_version in self.compatible_versions
    
    def is_newer_than(self, other_version: str) -> bool:
        """Check if this version is newer than another version."""
        other_parts = other_version.split('.')
        if len(other_parts) != 3:
            return False
        
        other_major, other_minor, other_patch = map(int, other_parts)
        
        if self.major > other_major:
            return True
        elif self.major == other_major:
            if self.minor > other_minor:
                return True
            elif self.minor == other_minor:
                return self.patch > other_patch
        
        return False


class ModelRegistry:
    """
    Registry for managing model versions and deployments.
    
    Provides centralized management of model versions,
    compatibility tracking, and deployment coordination.
    """
    
    def __init__(self, 
                 registry_dir: Optional[str] = None,
                 logger: Optional[Logger] = None):
        """
        Initialize ModelRegistry.
        
        Args:
            registry_dir: Directory for model registry
            logger: Logger instance
        """
        self.registry_dir = Path(registry_dir or "model_registry")
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logger or logging.getLogger(__name__)
        
        # Registry data
        self.versions: Dict[str, ModelVersion] = {}
        self.migration_handlers: Dict[Tuple[str, str], Callable] = {}
        
        # Load existing registry
        self._load_registry()
        
        self.logger.info(f"Model registry initialized: {self.registry_dir}")
    
    def register_model(self,
                      model: nn.Module,
                      config: Dict[str, Any],
                      version: str,
                      name: str,
                      description: str = "",
                      author: str = "",
                      compatible_versions: Optional[List[str]] = None,
                      breaking_changes: Optional[List[str]] = None) -> ModelVersion:
        """
        Register a new model version.
        
        Args:
            model: PyTorch model to register
            config: Model configuration
            version: Version string (e.g., '1.0.0')
            name: Model name
            description: Model description
            author: Model author
            compatible_versions: List of compatible version strings
            breaking_changes: List of breaking changes from previous versions
            
        Returns:
            ModelVersion object
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for model registration")
        
        # Create version object
        model_version = ModelVersion.from_string(version)
        model_version.name = name
        model_version.description = description
        model_version.author = author
        model_version.compatible_versions = compatible_versions or []
        model_version.breaking_changes = breaking_changes or []
        
        # Calculate hashes
        model_version.architecture_hash = self._calculate_architecture_hash(model)
        model_version.config_hash = self._calculate_config_hash(config)
        model_version.parameter_count = sum(p.numel() for p in model.parameters())
        
        # Create version directory
        version_dir = self.registry_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = version_dir / "model.pt"
        torch.save(model.state_dict(), model_path)
        model_version.model_path = str(model_path)
        
        # Save config
        config_path = version_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        model_version.config_path = str(config_path)
        
        # Save version metadata
        metadata_path = version_dir / "version.json"
        with open(metadata_path, 'w') as f:
            json.dump(asdict(model_version), f, indent=2)
        
        # Add to registry
        self.versions[version] = model_version
        
        # Save registry
        self._save_registry()
        
        self.logger.info(f"Registered model version {version}: {name}")
        
        return model_version
    
    def load_model(self,
                  version: str,
                  model_class: Optional[type] = None,
                  **model_kwargs) -> Tuple[nn.Module, Dict[str, Any]]:
        """
        Load a model version.
        
        Args:
            version: Version string to load
            model_class: Model class to instantiate
            **model_kwargs: Additional arguments for model instantiation
            
        Returns:
            Tuple of (model, config)
        """
        if version not in self.versions:
            raise ValueError(f"Model version {version} not found in registry")
        
        model_version = self.versions[version]
        
        # Load config
        with open(model_version.config_path, 'r') as f:
            config = json.load(f)
        
        # Load model
        if model_class is not None:
            # Instantiate model with config
            model = model_class(**config, **model_kwargs)
            model.load_state_dict(torch.load(model_version.model_path, map_location='cpu'))
        else:
            # Load state dict only
            model = torch.load(model_version.model_path, map_location='cpu')
        
        self.logger.info(f"Loaded model version {version}")
        
        return model, config
    
    def migrate_model(self,
                     from_version: str,
                     to_version: str,
                     model_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Migrate model state between versions.
        
        Args:
            from_version: Source version
            to_version: Target version
            model_state: Model state dict to migrate
            
        Returns:
            Migrated model state dict
        """
        if from_version == to_version:
            return model_state
        
        # Check if direct migration handler exists
        migration_key = (from_version, to_version)
        if migration_key in self.migration_handlers:
            return self.migration_handlers[migration_key](model_state)
        
        # Try to find migration path
        migration_path = self._find_migration_path(from_version, to_version)
        if not migration_path:
            raise ValueError(f"No migration path from {from_version} to {to_version}")
        
        # Apply migrations in sequence
        current_state = model_state
        for i in range(len(migration_path) - 1):
            from_ver = migration_path[i]
            to_ver = migration_path[i + 1]
            migration_key = (from_ver, to_ver)
            
            if migration_key in self.migration_handlers:
                current_state = self.migration_handlers[migration_key](current_state)
            else:
                raise ValueError(f"Missing migration handler for {from_ver} -> {to_ver}")
        
        self.logger.info(f"Migrated model from {from_version} to {to_version}")
        
        return current_state
    
    def register_migration_handler(self,
                                  from_version: str,
                                  to_version: str,
                                  handler: Callable[[Dict[str, Any]], Dict[str, Any]]):
        """
        Register a migration handler between versions.
        
        Args:
            from_version: Source version
            to_version: Target version
            handler: Migration function
        """
        migration_key = (from_version, to_version)
        self.migration_handlers[migration_key] = handler
        
        self.logger.info(f"Registered migration handler: {from_version} -> {to_version}")
    
    def list_versions(self, 
                     sort_by: str = "version",
                     ascending: bool = True) -> List[ModelVersion]:
        """
        List all registered model versions.
        
        Args:
            sort_by: Sort criteria ('version', 'created_at', 'parameter_count')
            ascending: Sort order
            
        Returns:
            List of ModelVersion objects
        """
        versions = list(self.versions.values())
        
        if sort_by == "version":
            versions.sort(key=lambda v: (v.major, v.minor, v.patch), reverse=not ascending)
        elif sort_by == "created_at":
            versions.sort(key=lambda v: v.created_at, reverse=not ascending)
        elif sort_by == "parameter_count":
            versions.sort(key=lambda v: v.parameter_count, reverse=not ascending)
        
        return versions
    
    def get_latest_version(self) -> Optional[ModelVersion]:
        """Get the latest model version."""
        versions = self.list_versions(sort_by="version", ascending=False)
        return versions[0] if versions else None
    
    def get_compatible_versions(self, version: str) -> List[str]:
        """Get list of versions compatible with the given version."""
        if version not in self.versions:
            return []
        
        model_version = self.versions[version]
        compatible = [version]  # Always compatible with itself
        
        for other_version in self.versions:
            if other_version != version:
                if model_version.is_compatible_with(other_version):
                    compatible.append(other_version)
        
        return compatible
    
    def validate_compatibility(self, 
                             version1: str, 
                             version2: str) -> Tuple[bool, List[str]]:
        """
        Validate compatibility between two versions.
        
        Args:
            version1: First version
            version2: Second version
            
        Returns:
            Tuple of (is_compatible, issues)
        """
        if version1 not in self.versions or version2 not in self.versions:
            return False, ["One or both versions not found in registry"]
        
        v1 = self.versions[version1]
        v2 = self.versions[version2]
        
        issues = []
        
        # Check direct compatibility
        if not v1.is_compatible_with(version2) and not v2.is_compatible_with(version1):
            issues.append(f"Versions {version1} and {version2} are not marked as compatible")
        
        # Check architecture compatibility
        if v1.architecture_hash != v2.architecture_hash:
            issues.append("Different model architectures")
        
        # Check for breaking changes
        if v1.is_newer_than(version2):
            newer, older = v1, v2
        else:
            newer, older = v2, v1
        
        if newer.breaking_changes:
            issues.extend([f"Breaking change: {change}" for change in newer.breaking_changes])
        
        is_compatible = len(issues) == 0
        
        return is_compatible, issues
    
    def export_version(self, 
                      version: str, 
                      export_path: str,
                      include_metadata: bool = True):
        """
        Export a model version for sharing or deployment.
        
        Args:
            version: Version to export
            export_path: Export destination path
            include_metadata: Include version metadata
        """
        if version not in self.versions:
            raise ValueError(f"Version {version} not found")
        
        model_version = self.versions[version]
        export_path = Path(export_path)
        export_path.mkdir(parents=True, exist_ok=True)
        
        # Copy model file
        import shutil
        shutil.copy2(model_version.model_path, export_path / "model.pt")
        shutil.copy2(model_version.config_path, export_path / "config.json")
        
        if include_metadata:
            metadata_path = export_path / "version.json"
            with open(metadata_path, 'w') as f:
                json.dump(asdict(model_version), f, indent=2)
        
        self.logger.info(f"Exported version {version} to {export_path}")
    
    def import_version(self, import_path: str) -> ModelVersion:
        """
        Import a model version from exported files.
        
        Args:
            import_path: Path to imported version files
            
        Returns:
            Imported ModelVersion
        """
        import_path = Path(import_path)
        
        # Load metadata
        metadata_path = import_path / "version.json"
        if not metadata_path.exists():
            raise FileNotFoundError("Version metadata not found")
        
        with open(metadata_path, 'r') as f:
            version_data = json.load(f)
        
        model_version = ModelVersion(**version_data)
        
        # Copy files to registry
        version_dir = self.registry_dir / model_version.version
        version_dir.mkdir(parents=True, exist_ok=True)
        
        import shutil
        shutil.copy2(import_path / "model.pt", version_dir / "model.pt")
        shutil.copy2(import_path / "config.json", version_dir / "config.json")
        shutil.copy2(metadata_path, version_dir / "version.json")
        
        # Update paths
        model_version.model_path = str(version_dir / "model.pt")
        model_version.config_path = str(version_dir / "config.json")
        
        # Add to registry
        self.versions[model_version.version] = model_version
        self._save_registry()
        
        self.logger.info(f"Imported version {model_version.version}")
        
        return model_version
    
    def _calculate_architecture_hash(self, model: nn.Module) -> str:
        """Calculate hash of model architecture."""
        # Get model structure string
        model_str = str(model)
        
        # Calculate hash
        return hashlib.md5(model_str.encode()).hexdigest()
    
    def _calculate_config_hash(self, config: Dict[str, Any]) -> str:
        """Calculate hash of configuration."""
        config_str = json.dumps(config, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()
    
    def _find_migration_path(self, from_version: str, to_version: str) -> Optional[List[str]]:
        """Find migration path between versions using BFS."""
        if from_version == to_version:
            return [from_version]
        
        # Build graph of available migrations
        from collections import deque
        
        queue = deque([(from_version, [from_version])])
        visited = {from_version}
        
        while queue:
            current_version, path = queue.popleft()
            
            # Check all possible next versions
            for (from_ver, to_ver) in self.migration_handlers.keys():
                if from_ver == current_version and to_ver not in visited:
                    new_path = path + [to_ver]
                    
                    if to_ver == to_version:
                        return new_path
                    
                    queue.append((to_ver, new_path))
                    visited.add(to_ver)
        
        return None
    
    def _save_registry(self):
        """Save registry to file."""
        registry_data = {
            "versions": {v: asdict(version) for v, version in self.versions.items()},
            "migration_handlers": list(self.migration_handlers.keys())
        }
        
        registry_path = self.registry_dir / "registry.json"
        with open(registry_path, 'w') as f:
            json.dump(registry_data, f, indent=2)
    
    def _load_registry(self):
        """Load registry from file."""
        registry_path = self.registry_dir / "registry.json"
        
        if not registry_path.exists():
            return
        
        try:
            with open(registry_path, 'r') as f:
                registry_data = json.load(f)
            
            # Load versions
            for version_str, version_data in registry_data.get("versions", {}).items():
                self.versions[version_str] = ModelVersion(**version_data)
            
            self.logger.info(f"Loaded {len(self.versions)} model versions from registry")
            
        except Exception as e:
            self.logger.warning(f"Failed to load registry: {e}")


class CompatibilityChecker:
    """
    Utility for checking model and configuration compatibility.
    """
    
    def __init__(self, registry: ModelRegistry):
        """
        Initialize CompatibilityChecker.
        
        Args:
            registry: Model registry instance
        """
        self.registry = registry
    
    def check_model_compatibility(self, 
                                 model1: nn.Module,
                                 model2: nn.Module) -> Tuple[bool, List[str]]:
        """
        Check compatibility between two model instances.
        
        Args:
            model1: First model
            model2: Second model
            
        Returns:
            Tuple of (is_compatible, issues)
        """
        issues = []
        
        # Check parameter counts
        params1 = sum(p.numel() for p in model1.parameters())
        params2 = sum(p.numel() for p in model2.parameters())
        
        if params1 != params2:
            issues.append(f"Different parameter counts: {params1} vs {params2}")
        
        # Check state dict keys
        state1 = set(model1.state_dict().keys())
        state2 = set(model2.state_dict().keys())
        
        missing_in_2 = state1 - state2
        missing_in_1 = state2 - state1
        
        if missing_in_2:
            issues.append(f"Keys missing in model2: {missing_in_2}")
        
        if missing_in_1:
            issues.append(f"Keys missing in model1: {missing_in_1}")
        
        # Check parameter shapes for common keys
        common_keys = state1 & state2
        for key in common_keys:
            shape1 = model1.state_dict()[key].shape
            shape2 = model2.state_dict()[key].shape
            
            if shape1 != shape2:
                issues.append(f"Shape mismatch for {key}: {shape1} vs {shape2}")
        
        is_compatible = len(issues) == 0
        
        return is_compatible, issues
    
    def check_config_compatibility(self,
                                  config1: Dict[str, Any],
                                  config2: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Check compatibility between two configurations.
        
        Args:
            config1: First configuration
            config2: Second configuration
            
        Returns:
            Tuple of (is_compatible, issues)
        """
        issues = []
        
        # Check for critical configuration differences
        critical_keys = [
            'model_type', 'architecture', 'input_dim', 'output_dim',
            'hidden_dim', 'num_layers', 'activation'
        ]
        
        for key in critical_keys:
            if key in config1 and key in config2:
                if config1[key] != config2[key]:
                    issues.append(f"Critical config difference for {key}: {config1[key]} vs {config2[key]}")
            elif key in config1 or key in config2:
                issues.append(f"Critical config key {key} missing in one configuration")
        
        is_compatible = len(issues) == 0
        
        return is_compatible, issues


def create_model_registry(registry_dir: str = "model_registry") -> ModelRegistry:
    """
    Factory function to create a ModelRegistry.
    
    Args:
        registry_dir: Directory for model registry
        
    Returns:
        ModelRegistry instance
    """
    logger = Logger(name="ModelRegistry") if Logger else None
    return ModelRegistry(registry_dir=registry_dir, logger=logger)