"""
Configuration loading and serialization utilities.

This module provides utilities to load and save configs from/to JSON and YAML,
with support for:
- Auto-detection of file format based on extension
- JSON $ref resolution for cross-file references
- YAML anchors and aliases for templating
- Deep merging of multiple config files
- Conversion of Config dataclasses to dicts for serialization
"""

import json
from pathlib import Path
from typing import Any, List, Dict, Optional
from dataclasses import asdict, is_dataclass


class ConfigLoader:
    """Load and merge configs from JSON/YAML with templating support."""

    @staticmethod
    def load_config(config_path: Path) -> dict:
        """
        Auto-detect format and load config.

        Args:
            config_path: Path to config file (.json, .yaml, or .yml)

        Returns:
            Loaded configuration as dict

        Raises:
            ValueError: If file format is not supported
        """
        config_path = Path(config_path)

        if config_path.suffix in ['.yaml', '.yml']:
            return ConfigLoader.load_yaml(config_path)
        elif config_path.suffix == '.json':
            return ConfigLoader.load_json(config_path)
        else:
            raise ValueError(
                f"Unsupported config format: {config_path.suffix}. "
                f"Supported: .json, .yaml, .yml"
            )

    @staticmethod
    def load_yaml(config_path: Path) -> dict:
        """
        Load YAML with anchor/alias support.

        Args:
            config_path: Path to YAML file

        Returns:
            Loaded configuration as dict
        """
        try:
            import yaml
        except ImportError:
            raise ImportError(
                "pyyaml is required for YAML support. "
                "Install with: pip install pyyaml"
            )

        with open(config_path) as f:
            return yaml.safe_load(f)

    @staticmethod
    def load_json(config_path: Path) -> dict:
        """
        Load JSON with optional $ref resolution.

        Args:
            config_path: Path to JSON file

        Returns:
            Loaded configuration with resolved references
        """
        with open(config_path) as f:
            config = json.load(f)
        return ConfigLoader._resolve_references(config, config_path.parent)

    @staticmethod
    def _resolve_references(obj: Any, base_dir: Path) -> Any:
        """
        Recursively resolve $ref in JSON.

        $ref allows referencing external JSON files:
        {"$ref": "path/to/file.json"}

        Any additional keys in the object override values from the reference.

        Args:
            obj: Object to resolve references in
            base_dir: Base directory for relative paths

        Returns:
            Object with all $ref resolved
        """
        if isinstance(obj, dict):
            if "$ref" in obj:
                ref_path = base_dir / obj["$ref"]
                referenced = ConfigLoader.load_config(ref_path)

                # Merge remaining keys from current object
                result = referenced.copy() if isinstance(referenced, dict) else referenced
                for key, value in obj.items():
                    if key != "$ref":
                        if isinstance(result, dict):
                            result[key] = value
                        else:
                            raise ValueError(
                                f"Cannot merge keys into non-dict referenced value "
                                f"from {ref_path}"
                            )

                return ConfigLoader._resolve_references(result, base_dir)
            else:
                return {
                    k: ConfigLoader._resolve_references(v, base_dir)
                    for k, v in obj.items()
                }
        elif isinstance(obj, list):
            return [ConfigLoader._resolve_references(item, base_dir) for item in obj]
        else:
            return obj

    @staticmethod
    def load_merged_config(config_paths: List[Path]) -> dict:
        """
        Load and deep-merge multiple configs.

        Configs are merged in order, with later configs overriding earlier ones.

        Args:
            config_paths: List of config file paths to merge

        Returns:
            Merged configuration dict
        """
        merged = {}
        for path in config_paths:
            config = ConfigLoader.load_config(path)
            merged = ConfigLoader._deep_merge(merged, config)
        return merged

    @staticmethod
    def _deep_merge(base: dict, override: dict) -> dict:
        """
        Deep merge two dicts.

        Values from override replace values in base. Nested dicts are merged
        recursively.

        Args:
            base: Base dictionary
            override: Override dictionary

        Returns:
            Merged dictionary
        """
        result = base.copy()
        for key, value in override.items():
            if (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = ConfigLoader._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    @staticmethod
    def save_config_as_json(config: dict, output_path: Path, indent: int = 2):
        """
        Save config to JSON file.

        Handles conversion of Config dataclasses to dicts.

        Args:
            config: Configuration dict (may contain dataclass instances)
            output_path: Path to save JSON file
            indent: JSON indentation level
        """
        json_config = ConfigLoader._config_to_dict(config)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(json_config, f, indent=indent)

    @staticmethod
    def save_config_as_yaml(config: dict, output_path: Path):
        """
        Save config to YAML file.

        Handles conversion of Config dataclasses to dicts.

        Args:
            config: Configuration dict (may contain dataclass instances)
            output_path: Path to save YAML file
        """
        try:
            import yaml
        except ImportError:
            raise ImportError(
                "pyyaml is required for YAML support. "
                "Install with: pip install pyyaml"
            )

        yaml_config = ConfigLoader._config_to_dict(config)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            yaml.dump(yaml_config, f, default_flow_style=False, sort_keys=False)

    @staticmethod
    def _config_to_dict(obj: Any) -> Any:
        """
        Convert Config dataclasses to dicts recursively.

        Handles:
        - Dataclasses with to_dict() method
        - Dataclasses without to_dict() (use asdict())
        - Nested dicts and lists
        - Path objects (convert to strings)

        Args:
            obj: Object to convert

        Returns:
            Plain Python dict/list/primitive
        """
        if hasattr(obj, 'to_dict'):
            # Use custom to_dict() method if available
            return obj.to_dict()
        elif is_dataclass(obj):
            # Use dataclasses.asdict() for dataclasses
            return ConfigLoader._config_to_dict(asdict(obj))
        elif isinstance(obj, dict):
            return {k: ConfigLoader._config_to_dict(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [ConfigLoader._config_to_dict(item) for item in obj]
        elif isinstance(obj, Path):
            # Convert Path to string for JSON/YAML serialization
            return str(obj)
        else:
            return obj
