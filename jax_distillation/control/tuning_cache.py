"""Configuration hashing and tuning result caching.

Provides deterministic cache keys based on column and control configuration,
with both in-memory and optional disk-based caching.

Cache key is a SHA-256 hash of canonically-serialized configuration,
including all physical column parameters and control architecture settings
that affect tuning.
"""

import json
import hashlib
from pathlib import Path

import numpy as np
import jax.numpy as jnp


SCHEMA_VERSION = 1

# Module-level in-memory cache
_memory_cache: dict[str, dict] = {}


def _serialize_value(val):
    """Convert a value to a JSON-serializable Python type.

    Handles JAX/numpy arrays, NamedTuples, chex dataclasses, and
    standard Python types.

    Args:
        val: Any value from a config tree.

    Returns:
        JSON-serializable Python value.
    """
    # JAX/numpy arrays
    if isinstance(val, (jnp.ndarray, np.ndarray)):
        if val.ndim == 0:
            return round(float(val), 10)
        return [round(float(x), 10) for x in val.tolist()]

    # Python scalars
    if isinstance(val, (bool,)):
        return val
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return round(float(val), 10)
    if isinstance(val, str):
        return val
    if val is None:
        return None

    # NamedTuple (has _fields)
    if isinstance(val, tuple) and hasattr(val, '_fields'):
        return {f: _serialize_value(getattr(val, f)) for f in val._fields}

    # chex dataclass or dataclass (has __dataclass_fields__)
    if hasattr(val, '__dataclass_fields__'):
        return {
            f: _serialize_value(getattr(val, f))
            for f in val.__dataclass_fields__
        }

    # Regular dict
    if isinstance(val, dict):
        return {str(k): _serialize_value(v) for k, v in val.items()}

    # Regular list/tuple
    if isinstance(val, (list, tuple)):
        return [_serialize_value(v) for v in val]

    # Fallback: string representation
    return str(val)


def config_hash(column_config, control_config) -> str:
    """Compute a deterministic SHA-256 hash of configuration.

    The hash covers all physical column parameters and control architecture
    settings that affect tuning results.

    Args:
        column_config: ColumnConfig with physical parameters.
        control_config: ControlSystemConfig with loop settings.

    Returns:
        Hex string of SHA-256 hash.
    """
    config_dict = {
        "column": _serialize_value(column_config),
        "control": _serialize_value(control_config),
    }
    canonical = json.dumps(config_dict, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def load_tuning(tune_key: str, cache_dir=None) -> dict | None:
    """Load cached tuning results.

    Checks in-memory cache first, then optional disk cache.

    Args:
        tune_key: Configuration hash key.
        cache_dir: Optional directory for disk cache.

    Returns:
        Tuning results dict if found, None otherwise.
    """
    # In-memory cache
    if tune_key in _memory_cache:
        return _memory_cache[tune_key]

    # Disk cache
    if cache_dir is not None:
        path = Path(cache_dir) / f"{tune_key}.json"
        if path.exists():
            try:
                data = json.loads(path.read_text())
                if data.get("schema_version") == SCHEMA_VERSION:
                    # Store in memory for future lookups
                    _memory_cache[tune_key] = data
                    return data
            except (json.JSONDecodeError, KeyError):
                pass

    return None


def save_tuning(tune_key: str, tuning_results: dict, cache_dir=None):
    """Save tuning results to cache.

    Always saves to in-memory cache. Optionally saves to disk.

    Args:
        tune_key: Configuration hash key.
        tuning_results: Dict of loop tuning results.
        cache_dir: Optional directory for disk cache.
    """
    cache_data = {
        "schema_version": SCHEMA_VERSION,
        "tune_key": tune_key,
        **tuning_results,
    }

    # In-memory
    _memory_cache[tune_key] = cache_data

    # Disk
    if cache_dir is not None:
        path = Path(cache_dir) / f"{tune_key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache_data, indent=2, sort_keys=True))


def clear_memory_cache():
    """Clear the in-memory tuning cache. Useful for testing."""
    _memory_cache.clear()
