"""
DoMIX / LoRA bridge utilities.

This module holds DoMIX-specific logic that should not live in the generic
training engine (`engine_finetuning.py`) nor in the experiment entrypoint
(`task_domix_bridge_train.py`).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Module-level cache for LoRA state dicts (avoids repeated disk I/O per user)
# ---------------------------------------------------------------------------
_lora_file_cache: Dict[str, Dict[str, torch.Tensor]] = {}


def _cached_load_file(path_str: str) -> Dict[str, torch.Tensor]:
    """Load a safetensors file, returning a cached copy when available."""
    if path_str in _lora_file_cache:
        return _lora_file_cache[path_str]
    from safetensors.torch import load_file
    state = load_file(path_str)
    return state


def _cached_torch_load(path_str: str, device) -> Dict[str, torch.Tensor]:
    """Load a .pt file, returning a cached copy when available."""
    if path_str in _lora_file_cache:
        return _lora_file_cache[path_str]
    return torch.load(path_str, map_location=device)


def cache_lora_weights(lora_ckpt_paths: List[str], device) -> None:
    """Pre-load and cache LoRA state dicts to avoid repeated disk I/O during inference."""
    from safetensors.torch import load_file
    for path in lora_ckpt_paths:
        p = Path(str(path))
        if p.is_dir():
            st_path = str(p / "adapter_model.safetensors")
            if Path(st_path).exists() and st_path not in _lora_file_cache:
                _lora_file_cache[st_path] = load_file(st_path)
        else:
            path_str = str(p)
            if p.exists() and path_str not in _lora_file_cache:
                _lora_file_cache[path_str] = torch.load(path_str, map_location=device)
    print(f"✓ Cached {len(_lora_file_cache)} LoRA weight files in memory")


def clear_lora_cache() -> None:
    """Clear the LoRA weight cache to free memory."""
    _lora_file_cache.clear()


# ---------------------------------------------------------------------------
# Snapshot / restore for fast per-user reset (avoids PeftModel.from_pretrained)
# ---------------------------------------------------------------------------
_domix_base_snapshot: Dict[str, torch.Tensor] = {}


def snapshot_domix_base_weights(model) -> None:
    """Take a snapshot of all DoMIX-related weights after the initial setup.

    Call this once after ``load_n_loras_and_concat_auto`` + ``initialize_domix_bridge_diagonal_uniform``
    so that per-user inference can cheaply restore the base state via ``restore_domix_base_weights``.
    """
    _domix_base_snapshot.clear()
    for name, param in model.named_parameters():
        if any(k in name for k in (
            "lora_As_cat", "lora_Bs_cat", "lora_As_stacked", "lora_Bs_stacked",
            "domix_bridge_matrix",
            "lora_A.", "lora_B.",
        )):
            _domix_base_snapshot[name] = param.data.clone()
    print(f"✓ Snapshot: cached {len(_domix_base_snapshot)} DoMIX/LoRA tensors for fast reset")


def restore_domix_base_weights(model) -> None:
    """Restore DoMIX/LoRA weights from the snapshot (in-place tensor copy, no module rebuild)."""
    if not _domix_base_snapshot:
        raise RuntimeError("No snapshot available. Call snapshot_domix_base_weights() first.")
    param_dict = dict(model.named_parameters())
    restored = 0
    for name, cached_tensor in _domix_base_snapshot.items():
        if name in param_dict:
            param_dict[name].data.copy_(cached_tensor)
            restored += 1
    buf_dict = dict(model.named_buffers())
    for name, cached_tensor in _domix_base_snapshot.items():
        if name not in param_dict and name in buf_dict:
            buf_dict[name].data.copy_(cached_tensor)
            restored += 1


def clear_domix_snapshot() -> None:
    """Free the snapshot memory."""
    _domix_base_snapshot.clear()


def load_peft_lora_state_dict(lora_path, device, verify_values: bool = False):
    """
    Load PEFT format LoRA (adapter_config.json + adapter_model.safetensors) and extract state dict.
    Falls back to torch .pt state dict if `lora_path` is not a PEFT directory.
    """
    lora_path = Path(lora_path)

    if not lora_path.is_dir():
        result = _cached_torch_load(str(lora_path), device)
        if verify_values:
            return result, {}, {}
        return result

    safetensors_path = lora_path / "adapter_model.safetensors"
    config_path = lora_path / "adapter_config.json"

    if safetensors_path.exists() and config_path.exists():
        try:
            from safetensors.torch import load_file
        except ImportError as e:
            raise ImportError("safetensors is required for PEFT format. pip install safetensors") from e

        peft_state_dict = _cached_load_file(str(safetensors_path))
        original_peft_dict = {}
        if verify_values:
            original_peft_dict = {k: v.clone() for k, v in peft_state_dict.items()}

        perpcs_state_dict = {}
        module_alias_map = {
            "lora_wq": "q_proj",
            "lora_wk": "k_proj",
            "lora_wv": "v_proj",
            "lora_wo": "o_proj",
            "lora_w1": "up_proj",
            "lora_w2": "down_proj",
            "lora_w3": "gate_proj",
        }
        conversion_map = {}

        for peft_key, value in peft_state_dict.items():
            parts = peft_key.split(".")

            layer_idx = None
            module_name = None
            lora_type = None  # down/up

            for i, part in enumerate(parts):
                if part == "layers" and i + 1 < len(parts):
                    try:
                        layer_idx = int(parts[i + 1])
                    except ValueError:
                        continue
                if part in [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ]:
                    module_name = part
                elif part in module_alias_map:
                    module_name = module_alias_map[part]
                if part in ["lora_A", "lora_down"]:
                    lora_type = "down"
                if part in ["lora_B", "lora_up"]:
                    lora_type = "up"

            if layer_idx is None or module_name is None or lora_type is None:
                continue

            if lora_type == "down":
                perpcs_key = f"model.layers.{layer_idx}.self_attn.{module_name}.lora_down.weight"
            else:
                perpcs_key = f"model.layers.{layer_idx}.self_attn.{module_name}.lora_up.weight"

            conversion_map[perpcs_key] = peft_key
            perpcs_state_dict[perpcs_key] = value.clone() if hasattr(value, "clone") else value

        if verify_values:
            return perpcs_state_dict, original_peft_dict, conversion_map
        return perpcs_state_dict

    result = _cached_torch_load(str(lora_path), device)
    if verify_values:
        return result, {}, {}
    return result


def verify_lora_tensor_values(original_peft_dict, conversion_map, loaded_state_dict, model, sample_keys: int = 5) -> bool:
    mismatches = []
    model_state_dict = model.state_dict()

    sample_checked = 0
    for perpcs_key, peft_key in list(conversion_map.items())[:sample_keys]:
        if peft_key not in original_peft_dict:
            continue
        original_value = original_peft_dict[peft_key]
        converted_value = loaded_state_dict.get(perpcs_key)

        if converted_value is not None and original_value.shape == converted_value.shape:
            if not torch.allclose(original_value.float(), converted_value.float(), atol=1e-6):
                diff = (original_value.float() - converted_value.float()).abs()
                mismatches.append((perpcs_key, diff.max().item()))

        # also check model-loaded value if key exists
        for model_key in model_state_dict.keys():
            if perpcs_key in model_key or perpcs_key.replace("model.model.", "") in model_key:
                model_value = model_state_dict[model_key]
                if original_value.shape == model_value.shape and not torch.allclose(
                    original_value.float(), model_value.float(), atol=1e-6
                ):
                    diff = (original_value.float() - model_value.float()).abs()
                    mismatches.append((model_key, diff.max().item()))
                break

        sample_checked += 1

    return len(mismatches) == 0


def load_n_loras_and_concat_auto(model, lora_ckpt_paths, device, model_type: str = "llama", verify_values: bool = False):
    if model_type == "hf_standard":
        return load_n_loras_and_concat_peft(model, lora_ckpt_paths, device, verify_values)
    return load_n_loras_and_concat(model, lora_ckpt_paths, device, verify_values)


def load_n_loras_and_concat_peft(model, lora_ckpt_paths, device, verify_values: bool = False):
    from peft import PeftModel
    from peft.tuners.lora import Linear as PEFTLinear
    from safetensors.torch import load_file

    num_loras = len(lora_ckpt_paths)
    model_ref = model.model if hasattr(model, "model") else model

    if num_loras == 1:
        # reset first LoRA
        first_lora_path = lora_ckpt_paths[0]
        if isinstance(model_ref, PeftModel):
            base_model = model_ref.get_base_model()
            model_ref = PeftModel.from_pretrained(base_model, str(first_lora_path))
            if hasattr(model, "model"):
                model.model = model_ref
        return model

    first_lora_path = lora_ckpt_paths[0]
    if isinstance(model_ref, PeftModel):
        base_model = model_ref.get_base_model()
        model_ref = PeftModel.from_pretrained(base_model, str(first_lora_path))
        if hasattr(model, "model"):
            model.model = model_ref

    if not isinstance(model_ref, PeftModel):
        return load_n_loras_and_concat(model, lora_ckpt_paths, device, verify_values)

    adapter_name = "default"
    if hasattr(model_ref, "peft_config") and model_ref.peft_config:
        adapter_name = list(model_ref.peft_config.keys())[0] if model_ref.peft_config else "default"

    # Load remaining LoRAs into stacked arrays
    loaded_count = 0
    for lora_idx in range(1, num_loras):
        path_obj = Path(str(lora_ckpt_paths[lora_idx]))
        if not path_obj.is_dir():
            continue
        st_path = path_obj / "adapter_model.safetensors"
        if not st_path.exists():
            continue
        peft_state_dict = _cached_load_file(str(st_path))

        peft_to_module = {}
        for name, module in model_ref.named_modules():
            if isinstance(module, PEFTLinear) or (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
                if hasattr(module, "use_domix") and module.use_domix:
                    parts = name.split(".")
                    module_name = None
                    layer_idx = None
                    for i, part in enumerate(parts):
                        if part in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                            module_name = part
                        if part == "layers" and i + 1 < len(parts):
                            try:
                                layer_idx = int(parts[i + 1])
                            except (ValueError, IndexError):
                                pass
                    if module_name and layer_idx is not None:
                        peft_key_A = f"base_model.model.model.layers.{layer_idx}.self_attn.{module_name}.lora_A.weight"
                        peft_key_B = f"base_model.model.model.layers.{layer_idx}.self_attn.{module_name}.lora_B.weight"
                        peft_to_module[peft_key_A] = (module, peft_key_B)

        stack_idx = lora_idx - 1
        for peft_key_A, (module, peft_key_B) in peft_to_module.items():
            if peft_key_A in peft_state_dict and peft_key_B in peft_state_dict:
                if hasattr(module, "lora_As_stacked") and hasattr(module, "lora_Bs_stacked"):
                    if 0 <= stack_idx < module.lora_As_stacked.shape[0]:
                        module.lora_As_stacked.data[stack_idx].copy_(peft_state_dict[peft_key_A])
                        module.lora_Bs_stacked.data[stack_idx].copy_(peft_state_dict[peft_key_B])
                        loaded_count += 1

    # Concatenate into *_cat to preserve grads
    for name, module in model_ref.named_modules():
        if isinstance(module, PEFTLinear) or (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            if hasattr(module, "use_domix") and module.use_domix and hasattr(module, "lora_As_stacked"):
                lora_A_module = module.lora_A
                lora_B_module = module.lora_B
                if isinstance(lora_A_module, torch.nn.ModuleDict):
                    lora_A_module = lora_A_module.get(adapter_name) or lora_A_module.get("default") or list(lora_A_module.values())[0]
                if isinstance(lora_B_module, torch.nn.ModuleDict):
                    lora_B_module = lora_B_module.get(adapter_name) or lora_B_module.get("default") or list(lora_B_module.values())[0]

                in_features = getattr(lora_A_module, "in_features", lora_A_module.weight.shape[1])
                out_features = getattr(lora_B_module, "out_features", lora_B_module.weight.shape[0])

                lora_A_weight = lora_A_module.weight
                if module.lora_As_stacked.numel() > 0:
                    stacked = module.lora_As_stacked.view(-1, in_features)
                    module.lora_As_cat.data.copy_(torch.cat([lora_A_weight, stacked], dim=0))
                else:
                    module.lora_As_cat.data.copy_(lora_A_weight)

                lora_B_weight = lora_B_module.weight
                if module.lora_Bs_stacked.numel() > 0:
                    stackedB = module.lora_Bs_stacked.permute(1, 0, 2).contiguous().view(out_features, -1)
                    module.lora_Bs_cat.data.copy_(torch.cat([lora_B_weight, stackedB], dim=1))
                else:
                    module.lora_Bs_cat.data.copy_(lora_B_weight)

                module.cated = True

    return model


def load_n_loras_and_concat(model, lora_ckpt_paths, device, verify_values: bool = False):
    num_loras = len(lora_ckpt_paths)

    lora_states = []
    original_peft_dicts = []
    conversion_maps = []

    for path in lora_ckpt_paths:
        if verify_values:
            result = load_peft_lora_state_dict(str(path), device, verify_values=True)
            if isinstance(result, tuple) and len(result) == 3:
                lora_state, original_peft_dict, conversion_map = result
                original_peft_dicts.append(original_peft_dict)
                conversion_maps.append(conversion_map)
            else:
                lora_state = result
                original_peft_dicts.append({})
                conversion_maps.append({})
        else:
            lora_state = load_peft_lora_state_dict(str(path), device)
            original_peft_dicts.append({})
            conversion_maps.append({})
        lora_states.append(lora_state)

    model_state = model.state_dict()
    updated_params = set()

    for name, param in model.named_parameters():
        if "lora_module.lora_down.weight" in name or "lora_down.weight" in name:
            key_variants = [name, name.replace("lora_module.", "")]
            matched_key = next((k for k in key_variants if k in lora_states[0]), None)
            if matched_key:
                param.data.copy_(lora_states[0][matched_key])
                updated_params.add(name)

            base_name = name.replace(".lora_module.lora_down.weight", "").replace(".lora_down.weight", "")
            stacked_name = base_name + (".lora_module.lora_As_stacked" if "lora_module" in name else ".lora_As_stacked")
            if stacked_name in model_state:
                for lora_idx in range(1, num_loras):
                    for key in key_variants:
                        if key in lora_states[lora_idx]:
                            model_state[stacked_name][lora_idx - 1].copy_(lora_states[lora_idx][key])
                            updated_params.add(stacked_name)
                            break

        elif "lora_module.lora_up.weight" in name or "lora_up.weight" in name:
            key_variants = [name, name.replace("lora_module.", "")]
            matched_key = next((k for k in key_variants if k in lora_states[0]), None)
            if matched_key:
                param.data.copy_(lora_states[0][matched_key])
                updated_params.add(name)

            base_name = name.replace(".lora_module.lora_up.weight", "").replace(".lora_up.weight", "")
            stacked_name = base_name + (".lora_module.lora_Bs_stacked" if "lora_module" in name else ".lora_Bs_stacked")
            if stacked_name in model_state:
                for lora_idx in range(1, num_loras):
                    for key in key_variants:
                        if key in lora_states[lora_idx]:
                            model_state[stacked_name][lora_idx - 1].copy_(lora_states[lora_idx][key])
                            updated_params.add(stacked_name)
                            break

    model.load_state_dict(model_state)

    # concatenate now
    concat_count = 0
    domix_modules = []
    for name, module in model.named_modules():
        if hasattr(module, "lora_module"):
            lora_module = module.lora_module
            if hasattr(lora_module, "use_domix") and lora_module.use_domix:
                has_all = all(hasattr(lora_module, a) for a in ["lora_As_cat", "lora_Bs_cat", "lora_As_stacked", "lora_Bs_stacked"])
                if has_all and lora_module.lora_As_stacked is not None and lora_module.lora_Bs_stacked is not None:
                    domix_modules.append(lora_module)
        elif hasattr(module, "use_domix") and module.use_domix:
            has_all = all(hasattr(module, a) for a in ["lora_As_cat", "lora_Bs_cat", "lora_As_stacked", "lora_Bs_stacked"])
            if has_all and module.lora_As_stacked is not None and module.lora_Bs_stacked is not None:
                domix_modules.append(module)

    for module in domix_modules:
        lora_As_stacked_reshaped = module.lora_As_stacked.view(-1, module.lora_down.in_features)
        module.lora_As_cat.data.copy_(torch.cat([module.lora_down.weight, lora_As_stacked_reshaped], dim=0))
        lora_Bs_stacked_reshaped = (
            module.lora_Bs_stacked.permute(1, 0, 2).contiguous().view(module.lora_up.out_features, -1)
        )
        module.lora_Bs_cat.data.copy_(torch.cat([module.lora_up.weight, lora_Bs_stacked_reshaped], dim=1))
        module.cated = True
        concat_count += 1

    if concat_count == 0:
        raise RuntimeError("No DoMIX modules were concatenated (model not initialized with use_domix=True?).")

    if verify_values and original_peft_dicts and conversion_maps and original_peft_dicts[0] and conversion_maps[0]:
        verify_lora_tensor_values(original_peft_dicts[0], conversion_maps[0], lora_states[0], model, sample_keys=5)

    return model


def initialize_domix_bridge_diagonal_uniform(model, device, diagonal_value: float = 0.5):
    for name, param in model.named_parameters():
        if "domix_bridge_matrix" in name:
            size = param.shape[0]
            param.data.zero_()
            diagonal_values = torch.full((size,), diagonal_value, device=param.data.device)
            param.data.copy_(torch.diag(diagonal_values))
    return model


def set_domix_trainable(model, args):
    trainable_params = []
    for name, param in model.named_parameters():
        if args.train_bridge_only:
            should_train = "domix_bridge_matrix" in name
        else:
            should_train = ("domix_bridge_matrix" in name) or ("lora_Bs_cat" in name)

        param.requires_grad = bool(should_train)
        if should_train:
            trainable_params.append(name)
    return trainable_params


def load_lora_state_for_ablation(lora_path, device):
    p = Path(lora_path)
    if p.is_dir():
        st_path = p / "adapter_model.safetensors"
        if not st_path.exists():
            raise FileNotFoundError(f"No adapter_model.safetensors in LoRA dir: {p}")
        state = _cached_load_file(str(st_path))
        state = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in state.items()}
        return state
    return _cached_torch_load(str(p), device)


def init_adapter_from_loras(model, lora_ckpt_paths, device, average: bool = True):
    if not lora_ckpt_paths:
        return model

    merged_state = {}
    num_loaded = 0

    for path in lora_ckpt_paths:
        p = Path(str(path))
        if not p.exists():
            continue
        try:
            state = load_lora_state_for_ablation(str(path), device=device)
            if not merged_state:
                merged_state = {
                    k: (v.clone().to(device) if hasattr(v, "clone") else torch.tensor(v, device=device))
                    for k, v in state.items()
                }
            else:
                for k, v in state.items():
                    v_t = v.to(device) if isinstance(v, torch.Tensor) else torch.tensor(v, device=device)
                    if k in merged_state:
                        merged_state[k] += v_t
                    else:
                        merged_state[k] = v_t
            num_loaded += 1
        except Exception:
            continue

    if num_loaded == 0:
        return model

    if average and num_loaded > 1:
        for k in merged_state:
            if isinstance(merged_state[k], torch.Tensor):
                merged_state[k] /= float(num_loaded)

    model_ref = getattr(model, "model", model)
    model_state = model_ref.state_dict()

    # Detect PEFT adapter name used in model state_dict keys.
    # Example model keys:
    #   ...lora_A.default.weight / ...lora_B.default.weight
    # Example ckpt keys (from adapter_model.safetensors):
    #   ...lora_A.weight / ...lora_B.weight
    #
    # We map ckpt keys -> model keys by inserting the detected adapter name.
    adapter_name = None
    try:
        adapter_names = set()
        for mk in model_state.keys():
            m = re.search(r"\.lora_[AB]\.([^.]+)\.weight$", mk)
            if m:
                adapter_names.add(m.group(1))
        if adapter_names:
            # Prefer the common PEFT default adapter name if present.
            adapter_name = "default" if "default" in adapter_names else sorted(adapter_names)[0]
    except Exception:
        adapter_name = None

    def _candidate_model_keys(ckpt_key: str) -> List[str]:
        """Return possible model state_dict keys that correspond to a ckpt key."""
        cands = [ckpt_key]

        # Handle PEFT prefix differences:
        # - Checkpoint keys from adapter_model.safetensors: base_model.model.model.layers...
        # - Model state_dict keys: model.layers... (or base_model.model.model.layers...)
        # Try removing base_model.model.model. prefix
        if ckpt_key.startswith("base_model.model.model."):
            # Remove base_model.model.model. prefix
            key_without_prefix = ckpt_key[len("base_model.model.model."):]
            cands.append(key_without_prefix)
            
            # Also try with model. prefix (common case)
            if not key_without_prefix.startswith("model."):
                cands.append("model." + key_without_prefix)
        
        # First, collect all base candidates (with and without prefix)
        base_candidates = list(cands)
        
        # If model uses adapter-qualified keys, try inserting adapter_name.
        if adapter_name:
            # For all base candidates, try inserting adapter_name
            for cand in base_candidates:
                if ".lora_A.weight" in cand:
                    cands.append(cand.replace(".lora_A.weight", f".lora_A.{adapter_name}.weight"))
                if ".lora_B.weight" in cand:
                    cands.append(cand.replace(".lora_B.weight", f".lora_B.{adapter_name}.weight"))

        # If ckpt key already has an adapter segment but model doesn't, try stripping it.
        # This handles cases where checkpoint has adapter name but model doesn't
        for cand in base_candidates:
            if ".lora_A." in cand or ".lora_B." in cand:
                # Try removing adapter name if present
                stripped = re.sub(r"\.lora_A\.[^.]+\.weight$", ".lora_A.weight", cand)
                if stripped != cand:
                    cands.append(stripped)
                stripped = re.sub(r"\.lora_B\.[^.]+\.weight$", ".lora_B.weight", cand)
                if stripped != cand:
                    cands.append(stripped)

        # Dedup while preserving order
        out, seen = [], set()
        for x in cands:
            if x not in seen:
                out.append(x)
                seen.add(x)
        return out

    filtered_state = {}
    renamed_matches = 0
    for k, v in merged_state.items():
        if not hasattr(v, "shape"):
            continue
        for mk in _candidate_model_keys(k):
            if mk in model_state and v.shape == model_state[mk].shape:
                filtered_state[mk] = v
                if mk != k:
                    renamed_matches += 1
                break

    if filtered_state:
        model_ref.load_state_dict(filtered_state, strict=False)

    del merged_state, filtered_state, model_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def compute_gradient_norms(model, args) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    def extract_layer_idx(name: str):
        match = re.search(r"\.layers\.(\d+)\.", name)
        if match:
            return int(match.group(1))
        match = re.search(r"layers\[(\d+)\]", name)
        if match:
            return int(match.group(1))
        return None

    gradient_norms: Dict[str, float] = {}
    gradient_norms_by_layer: Dict[str, List[float]] = {}
    layer_groups = {}
    param_names_by_group = {"lora_A": set(), "lora_B": set(), "lora_Bs_cat": set(), "domix_bridge_matrix": set()}
    
    # Store parameter and gradient tensors for computing product gradient norm
    layer_param_grads = {}  # layer_idx -> {"domix_bridge": (param, grad), "lora_Bs_cat": (param, grad)}

    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grad_norm = param.grad.data.norm(2).item()
            layer_idx = extract_layer_idx(name)
            if layer_idx is None:
                layer_idx = -1

            if layer_idx not in layer_groups:
                layer_groups[layer_idx] = {"lora_A": [], "lora_B": [], "lora_Bs_cat": [], "domix_bridge_matrix": []}
                layer_param_grads[layer_idx] = {"domix_bridge": None, "lora_Bs_cat": None}

            if getattr(args, "ablation_mode", "none") in ["lora_B", "lora_AB", "pissa", "lora_ga"]:
                if ("lora_down" in name) or ("lora_A" in name) or ("lora_a" in name):
                    layer_groups[layer_idx]["lora_A"].append(grad_norm)
                    param_names_by_group["lora_A"].add(name)
                elif ("lora_up" in name) or ("lora_B" in name) or ("lora_b" in name):
                    layer_groups[layer_idx]["lora_B"].append(grad_norm)
                    param_names_by_group["lora_B"].add(name)
            else:
                if "lora_Bs_cat" in name:
                    layer_groups[layer_idx]["lora_Bs_cat"].append(grad_norm)
                    param_names_by_group["lora_Bs_cat"].add(name)
                    # Store parameter and gradient for product computation (no clone needed, used immediately)
                    layer_param_grads[layer_idx]["lora_Bs_cat"] = (param.data, param.grad.data)
                elif "domix_bridge_matrix" in name:
                    layer_groups[layer_idx]["domix_bridge_matrix"].append(grad_norm)
                    param_names_by_group["domix_bridge_matrix"].add(name)
                    # Store parameter and gradient for product computation (no clone needed, used immediately)
                    layer_param_grads[layer_idx]["domix_bridge"] = (param.data, param.grad.data)

    # Build per-layer lists in sorted layer order for gradient_norms_by_layer (layerwise plotting)
    sorted_layer_indices = sorted(k for k in layer_groups.keys() if k >= 0)

    if getattr(args, "ablation_mode", "none") in ["lora_B", "lora_AB", "pissa", "lora_ga"]:
        if getattr(args, "ablation_mode") in ["lora_AB", "pissa", "lora_ga"]:
            lora_A_layer_norms = []
            for idx in sorted_layer_indices:
                groups = layer_groups[idx]
                norm = (sum(g**2 for g in groups["lora_A"])) ** 0.5 if groups["lora_A"] else 0.0
                lora_A_layer_norms.append(norm)
            if any(n > 0 for n in lora_A_layer_norms):
                gradient_norms["lora_A"] = sum(lora_A_layer_norms) / len([n for n in lora_A_layer_norms if n > 0])
            gradient_norms_by_layer["lora_A"] = lora_A_layer_norms

        lora_B_layer_norms = []
        for idx in sorted_layer_indices:
            groups = layer_groups[idx]
            norm = (sum(g**2 for g in groups["lora_B"])) ** 0.5 if groups["lora_B"] else 0.0
            lora_B_layer_norms.append(norm)
        if any(n > 0 for n in lora_B_layer_norms):
            gradient_norms["lora_B"] = sum(lora_B_layer_norms) / len([n for n in lora_B_layer_norms if n > 0])
        gradient_norms_by_layer["lora_B"] = lora_B_layer_norms
    else:
        lora_Bs_cat_layer_norms = []
        for idx in sorted_layer_indices:
            groups = layer_groups[idx]
            norm = (sum(g**2 for g in groups["lora_Bs_cat"])) ** 0.5 if groups["lora_Bs_cat"] else 0.0
            lora_Bs_cat_layer_norms.append(norm)
        if any(n > 0 for n in lora_Bs_cat_layer_norms):
            gradient_norms["lora_Bs_cat"] = sum(lora_Bs_cat_layer_norms) / len([n for n in lora_Bs_cat_layer_norms if n > 0])
        gradient_norms_by_layer["lora_Bs_cat"] = lora_Bs_cat_layer_norms

        domix_bridge_layer_norms = []
        for idx in sorted_layer_indices:
            groups = layer_groups[idx]
            norm = (sum(g**2 for g in groups["domix_bridge_matrix"])) ** 0.5 if groups["domix_bridge_matrix"] else 0.0
            domix_bridge_layer_norms.append(norm)
        if any(n > 0 for n in domix_bridge_layer_norms):
            gradient_norms["domix_bridge_matrix"] = sum(domix_bridge_layer_norms) / len([n for n in domix_bridge_layer_norms if n > 0])
        gradient_norms_by_layer["domix_bridge_matrix"] = domix_bridge_layer_norms
        
        # Compute gradient norm of the product: domix_bridge @ lora_Bs_cat
        # For C = A @ B, the gradient of C w.r.t. parameters involves both A and B
        # We compute the gradient norm of the product by considering the combined effect
        product_layer_norms = []
        for layer_idx in sorted_layer_indices:
            param_grads = layer_param_grads.get(layer_idx, {})
            domix_param, domix_grad = param_grads.get("domix_bridge", (None, None))
            bcat_param, bcat_grad = param_grads.get("lora_Bs_cat", (None, None))
            
            if domix_param is not None and bcat_param is not None and domix_grad is not None and bcat_grad is not None:
                try:
                    # Compute the gradient of the product C = domix_bridge @ lora_Bs_cat
                    # Using chain rule: 
                    # If C = A @ B, then dC/dA = grad_A @ B^T and dC/dB = A^T @ grad_B
                    # The gradient norm of the product is approximated by combining both contributions
                    
                    # Compute gradient contributions from each component
                    # Contribution from domix_bridge gradient: grad_domix @ bcat_param^T
                    grad_from_domix = None
                    if domix_grad.dim() >= 2 and bcat_param.dim() >= 2:
                        # Try different dimension combinations
                        try:
                            # Standard: grad_domix @ bcat_param^T
                            grad_from_domix = torch.matmul(domix_grad, bcat_param.T)
                        except RuntimeError:
                            try:
                                # Alternative: if dimensions are swapped
                                grad_from_domix = torch.matmul(domix_grad.T, bcat_param)
                            except RuntimeError:
                                # If still fails, use a scalar approximation
                                grad_from_domix = None
                    
                    # Contribution from lora_Bs_cat gradient: domix_param^T @ grad_bcat
                    grad_from_bcat = None
                    if domix_param.dim() >= 2 and bcat_grad.dim() >= 2:
                        try:
                            # Standard: domix_param^T @ grad_bcat
                            grad_from_bcat = torch.matmul(domix_param.T, bcat_grad)
                        except RuntimeError:
                            try:
                                # Alternative: if dimensions are swapped
                                grad_from_bcat = torch.matmul(domix_param, bcat_grad.T)
                            except RuntimeError:
                                # If still fails, use a scalar approximation
                                grad_from_bcat = None
                    
                    # Compute combined gradient norm
                    if grad_from_domix is not None and grad_from_bcat is not None:
                        # Both contributions computed successfully
                        if grad_from_domix.shape == grad_from_bcat.shape:
                            combined_grad = grad_from_domix + grad_from_bcat
                            product_norm = combined_grad.norm(2).item()
                        else:
                            # Shapes don't match, combine norms
                            norm_domix = grad_from_domix.norm(2).item()
                            norm_bcat = grad_from_bcat.norm(2).item()
                            product_norm = (norm_domix**2 + norm_bcat**2) ** 0.5
                    elif grad_from_domix is not None:
                        # Only domix contribution available
                        product_norm = grad_from_domix.norm(2).item()
                    elif grad_from_bcat is not None:
                        # Only bcat contribution available
                        product_norm = grad_from_bcat.norm(2).item()
                    else:
                        # Fallback: use geometric mean of individual gradient norms
                        norm_domix = domix_grad.norm(2).item()
                        norm_bcat = bcat_grad.norm(2).item()
                        product_norm = (norm_domix * norm_bcat) ** 0.5
                    
                    product_layer_norms.append(product_norm)
                except Exception as e:
                    # If computation fails, skip this layer
                    product_layer_norms.append(0.0)
            else:
                product_layer_norms.append(0.0)
        
        if product_layer_norms:
            nonzero = [n for n in product_layer_norms if n > 0]
            if nonzero:
                gradient_norms["domix_bridge_x_lora_Bs_cat"] = sum(nonzero) / len(nonzero)
            gradient_norms_by_layer["domix_bridge_x_lora_Bs_cat"] = product_layer_norms

    # best-effort: save which params were used once
    try:
        if not hasattr(args, "grad_param_names_saved") or not args.grad_param_names_saved:
            save_dir = getattr(args, "output_dir", ".")
            if hasattr(args, "current_user_id"):
                user_dir = os.path.join(save_dir, f"user_{args.current_user_id}")
                Path(user_dir).mkdir(parents=True, exist_ok=True)
                save_path = os.path.join(user_dir, "grad_param_names.json")
            else:
                Path(save_dir).mkdir(parents=True, exist_ok=True)
                save_path = os.path.join(save_dir, "grad_param_names.json")

            serializable = {k: sorted(list(v)) for k, v in param_names_by_group.items() if v}
            output_dict = {
                "ablation_mode": getattr(args, "ablation_mode", None),
                "num_splits": getattr(args, "num_splits", None),
                "parameter_groups": serializable,
                "total_params_by_group": {k: len(v) for k, v in serializable.items()},
            }
            with open(save_path, "w") as f:
                json.dump(output_dict, f, indent=2)
            args.grad_param_names_saved = True
    except Exception:
        pass

    return gradient_norms, gradient_norms_by_layer


def plot_gradient_norms_by_user_step(all_user_gradient_norms, output_dir: str, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not all_user_gradient_norms:
        return

    from collections import defaultdict

    step_data = defaultdict(list)
    for entry in all_user_gradient_norms:
        user_step = entry.get("user_step")
        if user_step is not None:
            step_data[user_step].append(entry)

    if not step_data:
        return

    metrics_to_plot = []
    if getattr(args, "ablation_mode", "none") in ["lora_B", "lora_AB"]:
        metrics_to_plot.append("grad_norm/lora_B")
        if getattr(args, "ablation_mode") == "lora_AB":
            metrics_to_plot.append("grad_norm/lora_A")
    else:
        metrics_to_plot.append("grad_norm/lora_Bs_cat")
        metrics_to_plot.append("grad_norm/domix_bridge_matrix")

    plot_data = {m: {"user_steps": [], "mean": [], "std": [], "min": [], "max": []} for m in metrics_to_plot}
    for user_step in sorted(step_data.keys()):
        entries = step_data[user_step]
        for metric in metrics_to_plot:
            values = [e[metric] for e in entries if metric in e]
            if values:
                plot_data[metric]["user_steps"].append(user_step)
                plot_data[metric]["mean"].append(float(np.mean(values)))
                plot_data[metric]["std"].append(float(np.std(values)))
                plot_data[metric]["min"].append(float(np.min(values)))
                plot_data[metric]["max"].append(float(np.max(values)))

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for metric in metrics_to_plot:
        if not plot_data[metric]["user_steps"]:
            continue
        xs = plot_data[metric]["user_steps"]
        means = plot_data[metric]["mean"]
        stds = plot_data[metric]["std"]
        mins = plot_data[metric]["min"]
        maxs = plot_data[metric]["max"]

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(xs, means, "b-", linewidth=2, label="Mean", alpha=0.8)
        upper = [m + s for m, s in zip(means, stds)]
        lower = [max(0, m - s) for m, s in zip(means, stds)]
        ax.fill_between(xs, lower, upper, alpha=0.3, color="blue", label="Mean ± Std")
        ax.fill_between(xs, mins, maxs, alpha=0.15, color="gray", label="Min-Max Range")
        ax.set_xlabel("User Step")
        ax.set_ylabel("Gradient Norm")
        ax.set_title(f"{metric} (Averaged across users)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

        metric_name = metric.replace("/", "_").replace("grad_norm_", "")
        plot_path = os.path.join(output_dir, f"gradient_norm_{metric_name}_by_user_step.png")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()

    summary_data = {}
    for metric in metrics_to_plot:
        if plot_data[metric]["user_steps"]:
            summary_data[metric] = plot_data[metric]

    with open(os.path.join(output_dir, "gradient_norm_summary_by_user_step.json"), "w") as f:
        json.dump(summary_data, f, indent=2)

    # Build and save per-layer summary for layerwise plotting
    by_layer_key = lambda m: f"{m}_by_layer"
    summary_by_layer: Dict[str, Any] = {}
    for metric in metrics_to_plot:
        bl_key = by_layer_key(metric)
        for user_step in sorted(step_data.keys()):
            entries = step_data[user_step]
            layer_lists = [e[bl_key] for e in entries if bl_key in e and isinstance(e.get(bl_key), list)]
            if not layer_lists:
                continue
            num_layers = len(layer_lists[0])
            if metric not in summary_by_layer:
                summary_by_layer[metric] = {"user_steps": [], **{f"layer_{i}_mean": [] for i in range(num_layers)}, **{f"layer_{i}_std": [] for i in range(num_layers)}}
            summary_by_layer[metric]["user_steps"].append(user_step)
            for i in range(num_layers):
                values = [lst[i] for lst in layer_lists if i < len(lst)]
                summary_by_layer[metric][f"layer_{i}_mean"].append(float(np.mean(values)))
                summary_by_layer[metric][f"layer_{i}_std"].append(float(np.std(values)) if len(values) > 1 else 0.0)
    if summary_by_layer:
        with open(os.path.join(output_dir, "gradient_norm_summary_by_user_step_by_layer.json"), "w") as f:
            json.dump(summary_by_layer, f, indent=2)


def set_standard_lora_trainable(model, ablation_mode: str):
    assert ablation_mode in ("lora_B", "lora_AB")

    trainable = []
    for name, param in model.named_parameters():
        name_lower = name.lower()
        is_lora_A = ("lora_down" in name_lower) or ("lora_a" in name_lower)
        is_lora_B = ("lora_up" in name_lower) or ("lora_b" in name_lower)
        is_lora_param = is_lora_A or is_lora_B or ("lora_" in name_lower)

        if ablation_mode == "lora_B":
            param.requires_grad = bool(is_lora_B)
        else:
            param.requires_grad = bool(is_lora_param)

        if param.requires_grad:
            trainable.append(name)
    return trainable


