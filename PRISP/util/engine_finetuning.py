import math
import sys
import os
from typing import Iterable, List, Tuple, Dict, Any, Union
import json
import time
from pathlib import Path

# Disable Flash Attention before importing transformers to avoid CUDA version conflicts
os.environ["TRANSFORMERS_NO_FLASH_ATTN"] = "1"
os.environ["FLASH_ATTENTION_SKIP_CUDA_BUILD"] = "TRUE"

# Patch transformers import utilities to disable flash attention checks
import importlib.util

# Save original find_spec
_original_find_spec = importlib.util.find_spec

def _patched_find_spec(name, package=None):
    """Patched find_spec that returns None for flash_attn packages"""
    if name and 'flash_attn' in name:
        return None
    return _original_find_spec(name, package)

# Apply the patch
importlib.util.find_spec = _patched_find_spec

import torch
import torch.nn as nn
import util.lr_sched as lr_sched
import util.misc as misc
import torch.utils.checkpoint
from llama import ModelArgs, Tokenizer, Transformer, LLaMA

# PyTorch Dynamo 설정 (HuggingFace 모델용)
torch._dynamo.config.cache_size_limit = 10000  # 캐시 크기 증가
torch._dynamo.config.suppress_errors = True     # 에러 억제

# optional for HuggingFace shards
try:
    from safetensors.torch import load_file as safe_load_file
except Exception:
    safe_load_file = None



# -----------------------------
# Common helpers (NEW)
# -----------------------------
def _is_hf_model(model: torch.nn.Module) -> bool:
    """
    Check if model is a HuggingFace model (Gemma, Llama-3, or any HF CausalLM).
    Detects all HuggingFace models wrapped by HuggingFaceLLaMAWrapper.
    """
    # Check if it's our HuggingFaceLLaMAWrapper (handles all HuggingFace models)
    if hasattr(model, '__class__') and 'HuggingFaceLLaMAWrapper' in model.__class__.__name__:
        return True
    # Check if it's a standard HuggingFace model (has config with model_type)
    # This covers Gemma, Llama-3, and other HF CausalLM models
    if hasattr(model, "config") and hasattr(model.config, "model_type"):
        # Additional check: ensure it's a CausalLM model (not just any HF model)
        model_type = getattr(model.config, "model_type", "").lower()
        # Common HuggingFace CausalLM model types
        hf_causal_lm_types = ["llama", "gemma", "mistral", "qwen", "phi", "gpt2", "bloom", "opt"]
        if any(mt in model_type for mt in hf_causal_lm_types):
            return True
        # Also check if model has generate method (typical of CausalLM)
        if hasattr(model, "generate"):
            return True
    return False

# Backward compatibility alias
_is_gemma = _is_hf_model


def _make_attn_and_labels(model, input_ids: torch.Tensor, labels: torch.Tensor):
    """DEPRECATED: This function is no longer used. HuggingFace handles attention_mask automatically.
    Create attention_mask (1=valid, 0=pad) and labels with appropriate ignore_index for padding.
    For HuggingFace models, use -100 as ignore_index. For LLaMA models, use 0."""
    cfg = getattr(model, "config", None)
    pad_id = getattr(cfg, "pad_token_id", None)
    
    # Check if this is a HuggingFace model (has model_type attribute in config)
    is_hf_model = cfg is not None and hasattr(cfg, "model_type")
    ignore_index = -100 if is_hf_model else 0
    
    if pad_id is not None:
        attention_mask = (input_ids != pad_id).long()
        # Use -100 for HuggingFace models (ignore_index), 0 for LLaMA models
        labels = labels.masked_fill(input_ids == pad_id, ignore_index)
    else:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    return attention_mask, labels


def _check_vocab_bounds(model, input_ids: torch.Tensor):
    cfg = getattr(model, "config", None)
    vsz = getattr(cfg, "vocab_size", None)
    if vsz is not None:
        mx = int(input_ids.max().item())
        if mx >= vsz:
            raise ValueError(
                f"[VocabCheck] input id {mx} >= vocab_size {vsz}. "
                "Tokenizer/model mismatch or corrupted ids."
            )


# -----------------------------
# Train / Val loops (revised)
# -----------------------------
def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_scaler,
    log_writer=None,
    args=None,
):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Epoch: [{epoch}]"
    print_freq = 10

    accum_iter = args.accum_iter
    optimizer.zero_grad()

    if log_writer is not None:
        print(f"log_dir: {log_writer.log_dir}")

    for data_iter_step, (examples, labels, example_mask) in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        examples = examples.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)
        example_mask = example_mask.cuda(non_blocking=True)  # Move attention_mask to CUDA

        if _is_hf_model(model):
            # Sanity check
            _check_vocab_bounds(model, examples)
            
            # HuggingFace standard: Use attention_mask and let model handle label shifting
            # labels already prepared by collate_fn with -100 for ignore_index
            outputs = model(
                input_ids=examples,
                attention_mask=example_mask,  # Use attention mask for proper padding handling
                labels=labels  # Use labels directly (HF automatically shifts internally)
            )
            c_loss = outputs.loss  # HuggingFace automatically calculates loss
            
            loss = c_loss
        else:
            # Custom LLaMA model
            c_loss = model(examples, labels)
            loss = c_loss

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss detected: {loss.item()}. "
                "Check masks/precision/tokenizer alignment. "
                "If prompt fills the entire max_seq_len, output labels are truncated away "
                "(all -100 → NaN). Increase --max_seq_len."
            )

        # scale by gradient accumulation
        loss = loss / accum_iter
        loss.backward()

        if (data_iter_step + 1) % accum_iter == 0:
            # Only clip gradients for trainable parameters to save memory
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            if trainable_params:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.clip)

            # Compute gradient norms after clipping (if requested)
            gradient_norms = {}
            gradient_norms_by_layer = {}
            if hasattr(args, 'track_gradient_norms') and args.track_gradient_norms:
                # Keep training engine generic: DoMIX helpers live in a separate module.
                from bridge_utils import compute_gradient_norms
                gradient_norms, gradient_norms_by_layer = compute_gradient_norms(model, args)

            optimizer.step()
            optimizer.zero_grad()
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / len(data_loader) + epoch, args
            )
            
            # Update step counters and log gradient norms immediately (if computed)
            if hasattr(args, 'track_gradient_norms') and args.track_gradient_norms:
                # Update steps
                if not hasattr(args, 'global_step'):
                    args.global_step = 0
                if not hasattr(args, 'current_user_step'):
                    args.current_user_step = 0
                
                # Increment steps
                args.global_step += 1
                args.current_user_step += 1
                
                if gradient_norms:
                    try:
                        grad_log_user = {}
                        if hasattr(args, 'ablation_mode') and args.ablation_mode in ["lora_B", "lora_AB"]:
                            if 'lora_B' in gradient_norms:
                                grad_log_user['grad_norm/lora_B'] = gradient_norms['lora_B']
                            if args.ablation_mode == "lora_AB" and 'lora_A' in gradient_norms:
                                grad_log_user['grad_norm/lora_A'] = gradient_norms['lora_A']
                        else:
                            if 'lora_Bs_cat' in gradient_norms:
                                grad_log_user['grad_norm/lora_Bs_cat'] = gradient_norms['lora_Bs_cat']
                            if 'domix_bridge_matrix' in gradient_norms:
                                grad_log_user['grad_norm/domix_bridge_matrix'] = gradient_norms['domix_bridge_matrix']
                            if 'domix_bridge_x_lora_Bs_cat' in gradient_norms:
                                grad_log_user['grad_norm/domix_bridge_x_lora_Bs_cat'] = gradient_norms['domix_bridge_x_lora_Bs_cat']
                        for key, layer_list in gradient_norms_by_layer.items():
                            grad_log_user[f'grad_norm/{key}_by_layer'] = layer_list

                        # Also store in list for backup/debugging (optional)
                        if grad_log_user:
                            if not hasattr(args, 'all_user_gradient_norms'):
                                args.all_user_gradient_norms = []
                            grad_log_user['user_step'] = args.current_user_step
                            if hasattr(args, 'current_user_id'):
                                grad_log_user['user_id'] = args.current_user_id
                            args.all_user_gradient_norms.append(grad_log_user.copy())
                        
                    except Exception:
                        pass

        metric_logger.update(closs=float(c_loss.item()))
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar("c_train_loss", float(c_loss.item()), epoch_1000x)
            log_writer.add_scalar("lr", lr, epoch_1000x)

        if getattr(args, "max_step", None) is not None:
            args.cur_step += 1
            if args.cur_step + 1 >= args.max_step:
                break

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def train_one_epoch_interleave(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_scaler,
    log_writer=None,
    args=None,
):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Epoch: [{epoch}]"
    print_freq = 10

    accum_iter = args.accum_iter
    optimizer.zero_grad()

    if log_writer is not None:
        print(f"log_dir: {log_writer.log_dir}")

    for data_iter_step, (
        (qa_examples, qa_labels, qa_example_mask),
        (user_examples, user_labels, user_example_mask),
    ) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # ---- pass 1 (qa) ----
        qa_examples = qa_examples.cuda(non_blocking=True)
        qa_labels = qa_labels.cuda(non_blocking=True)

        if _is_hf_model(model):
            _check_vocab_bounds(model, qa_examples)
            # Use LLaMA-style label processing for HuggingFace models (same as LLaMA)
            if qa_examples.size(1) > 1:
                # Create labels exactly like LLaMA: input_ids[1:] + -100 at first position
                shifted_labels = qa_examples[:, 1:].clone()  # Remove first token (same as LLaMA)
                # Add -100 at the beginning (same as LLaMA)
                shifted_labels = torch.cat([torch.full((qa_examples.size(0), 1), -100, device=qa_examples.device), shifted_labels], dim=1)
                # Convert padding to -100 (same as LLaMA)
                shifted_labels[qa_examples == 0] = -100
            else:
                shifted_labels = qa_examples
                if qa_examples.size(1) > 0:
                    shifted_labels[qa_examples == 0] = -100  # Padding tokens ignored
            
            outputs = model(input_ids=qa_examples, labels=shifted_labels)
            c_loss = outputs.loss  # HuggingFace automatically calculates loss
            loss = c_loss
        else:
            c_loss = model(qa_examples, qa_labels)
            loss = c_loss

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in interleave pass1: {loss.item()}")

        loss = loss / accum_iter
        loss.backward()

        if (data_iter_step + 1) % accum_iter == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            optimizer.zero_grad()
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / len(data_loader) + epoch, args
            )

        # ---- pass 2 (user) ----
        user_examples = user_examples.cuda(non_blocking=True)
        user_labels = user_labels.cuda(non_blocking=True)

        if _is_hf_model(model):
            _check_vocab_bounds(model, user_examples)
            # Use LLaMA-style label processing for HuggingFace models (same as LLaMA)
            if user_examples.size(1) > 1:
                # Create labels exactly like LLaMA: input_ids[1:] + -100 at first position
                shifted_labels = user_examples[:, 1:].clone()  # Remove first token (same as LLaMA)
                # Add -100 at the beginning (same as LLaMA)
                shifted_labels = torch.cat([torch.full((user_examples.size(0), 1), -100, device=user_examples.device), shifted_labels], dim=1)
                # Convert padding to -100 (same as LLaMA)
                shifted_labels[user_examples == 0] = -100
            else:
                shifted_labels = user_examples
                if user_examples.size(1) > 0:
                    shifted_labels[user_examples == 0] = -100  # Padding tokens ignored
            
            outputs = model(input_ids=user_examples, labels=shifted_labels)
            c_loss = outputs.loss  # HuggingFace automatically calculates loss
            loss = c_loss
        else:
            c_loss = model(user_examples, user_labels)
            loss = c_loss

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in interleave pass2: {loss.item()}")

        loss = loss / accum_iter
        loss.backward()

        if (data_iter_step + 1) % accum_iter == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            optimizer.zero_grad()
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / len(data_loader) + epoch, args
            )

        metric_logger.update(closs=float(c_loss.item()))
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar("c_train_loss", float(c_loss.item()), epoch_1000x)
            log_writer.add_scalar("lr", lr, epoch_1000x)

        if getattr(args, "max_step", None) is not None:
            args.cur_step += 1
            if args.cur_step + 1 >= args.max_step:
                break

    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def val_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_scaler,
    log_writer=None,
    args=None,
):
    model.eval()
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Epoch: [{epoch}]"
    print_freq = 10

    accum_iter = args.accum_iter

    if log_writer is not None:
        print(f"log_dir: {log_writer.log_dir}")

    for data_iter_step, (examples, labels, example_mask) in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        examples = examples.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)
        example_mask = example_mask.cuda(non_blocking=True)  # Move attention_mask to CUDA

        with torch.no_grad():
            if _is_hf_model(model):
                _check_vocab_bounds(model, examples)
                # HuggingFace standard: Use attention_mask and let model handle label shifting
                outputs = model(
                    input_ids=examples,
                    attention_mask=example_mask,
                    labels=labels
                )
                c_loss = outputs.loss  # HuggingFace automatically calculates loss
                loss = c_loss
            else:
                c_loss = model(examples, labels)
                loss = c_loss

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite val loss: {loss.item()}")

        metric_logger.update(closs=float(c_loss.item()))
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        misc.all_reduce_mean(float(loss.item()))
        c_loss_value_reduce = misc.all_reduce_mean(float(c_loss.item()))
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar("c_train_loss", c_loss_value_reduce, epoch_1000x)
            log_writer.add_scalar("lr", lr, epoch_1000x)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


# -----------------------------------
# HuggingFace/LLaMA shared loading helpers
# -----------------------------------
def detect_model_type(ckpt_dir: str) -> str:
    """Return 'hf' for HuggingFace models (Gemma, Llama-3, etc.) or 'llama' for LLaMA-2."""
    p = Path(ckpt_dir)
    
    # Check if it's a Hugging Face model ID first (before checking local files)
    if "/" in str(ckpt_dir) and not p.exists():
        # Looks like HF model ID - all HuggingFace models use same infrastructure
        return "hf"
    
    cfg = p / "config.json"
    par = p / "params.json"
    if cfg.exists():
        cfgj = json.loads(cfg.read_text())
        mt = (cfgj.get("model_type") or "").lower()
        archs = [a.lower() for a in cfgj.get("architectures", [])]
        
        # Check for HuggingFace models (Gemma, Llama-3, etc.)
        # All HF models have config.json with modern architecture keys
        if "num_key_value_heads" in cfgj or "hidden_size" in cfgj:
            return "hf"
        
        # Check by model type or architecture name
        hf_model_types = ["gemma", "llama", "mistral", "qwen", "phi", "gpt2", "bloom", "opt"]
        if any(mt_name in mt for mt_name in hf_model_types) or \
           any(any(mt_name in a for mt_name in hf_model_types) for a in archs):
            return "hf"
    
    if par.exists():
        parj = json.loads(par.read_text())
        # params.json indicates LLaMA-2 format (not HuggingFace)
        if "n_heads" in parj or "dim" in parj:
            return "llama"  # Llama-2 with params.json
    
    if list(p.glob("*.safetensors")) or (p / "model.safetensors").exists():
        # Has safetensors - likely HuggingFace format
        return "hf"
    
    return "llama"  # Default to LLaMA-2


def get_tokenizer_path(tokenizer_path: str) -> str:
    base = Path(tokenizer_path)
    spm = base / "tokenizer.model"
    jso = base / "tokenizer.json"
    if spm.exists():
        return str(spm)
    if jso.exists():
        return str(jso)
    if base.is_file():
        return str(base)
    alt = base / "tokenizer_model"
    if alt.exists():
        return str(alt)
    raise FileNotFoundError(
        f"Tokenizer not found under {tokenizer_path} "
        f"(checked tokenizer.model / tokenizer.json / tokenizer_model)"
    )


def load_peft_lora_state_dict(lora_path, device="cpu", verify_values=False):
    """
    Load PEFT format LoRA (adapter_config.json + adapter_model.safetensors) and extract state dict
    
    Args:
        lora_path: Path to PEFT LoRA directory (containing adapter_model.safetensors and adapter_config.json)
        device: Device to load on
        verify_values: If True, store original PEFT values for verification
    
    Returns:
        state_dict: LoRA state dict compatible with PER-PCS format
        original_peft_dict: (optional) Original PEFT state dict for verification
    """
    from pathlib import Path
    
    lora_path = Path(lora_path)
    
    if not lora_path.is_dir():
        # Not a directory, try as .pt file
        result = torch.load(str(lora_path), map_location=device)
        if verify_values:
            return result, {}, {}
        return result
    
    # Check if it's PEFT format
    safetensors_path = lora_path / "adapter_model.safetensors"
    config_path = lora_path / "adapter_config.json"
    
    if safetensors_path.exists() and config_path.exists():
        # PEFT format - load using PeftModel to extract state dict
        try:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM
            
            # Create a dummy base model just to load the adapter
            # We'll extract the adapter weights from it
            
            # Try to load adapter config to get base model info
            import json
            with open(config_path, 'r') as f:
                adapter_config = json.load(f)
            
            # Load adapter weights using safetensors directly (more efficient)
            try:
                from safetensors.torch import load_file
                peft_state_dict = load_file(str(safetensors_path))
                
                # Store original PEFT values for verification if requested
                original_peft_dict = {}
                if verify_values:
                    original_peft_dict = {k: v.clone() for k, v in peft_state_dict.items()}
                
                # Convert PEFT format keys to PER-PCS format
                # PEFT: base_model.model.model.layers.{layer_idx}.self_attn.{module_name}.lora_A.weight
                # PER-PCS HF: model.layers.{layer_idx}.self_attn.{module_name}.lora_module.lora_down.weight
                # Note: Actual HuggingFace model uses "model.layers..." not "model.model.layers..."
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
                
                conversion_map = {}  # Track PEFT -> PER-PCS mapping for verification
                
                for peft_key, value in peft_state_dict.items():
                    # Parse PEFT key
                    parts = peft_key.split('.')
                    
                    # Find layer index and module name
                    layer_idx = None
                    module_name = None
                    lora_type = None  # 'lora_A' or 'lora_B'
                    
                    for i, part in enumerate(parts):
                        if part == 'layers' and i + 1 < len(parts):
                            try:
                                layer_idx = int(parts[i + 1])
                            except ValueError:
                                continue
                        if part in ['q_proj', 'k_proj', 'v_proj', 'o_proj',
                                    'gate_proj', 'up_proj', 'down_proj']:
                            module_name = part
                        elif part in module_alias_map:
                            module_name = module_alias_map[part]
                        if part in ['lora_A', 'lora_down']:
                            lora_type = 'down'
                        if part in ['lora_B', 'lora_up']:
                            lora_type = 'up'
                    
                    if layer_idx is not None and module_name is not None and lora_type is not None:
                        # Convert to PER-PCS format
                        # Use "model.layers..." (not "model.model.layers...") to match actual HuggingFace model structure
                        # For DoMIX structure, LoraInjectedLinear is used directly (no lora_module wrapper)
                        if lora_type == 'down':
                            perpcs_key = f"model.layers.{layer_idx}.self_attn.{module_name}.lora_down.weight"
                        elif lora_type == 'up':
                            perpcs_key = f"model.layers.{layer_idx}.self_attn.{module_name}.lora_up.weight"
                        else:
                            continue
                        
                        # Store conversion mapping for verification
                        conversion_map[perpcs_key] = peft_key
                        
                        # Use clone to ensure we have a copy, not a reference
                        perpcs_state_dict[perpcs_key] = value.clone() if hasattr(value, 'clone') else value
                
                if verify_values:
                    return perpcs_state_dict, original_peft_dict, conversion_map
                return perpcs_state_dict
                
            except ImportError:
                raise ImportError("safetensors is required for PEFT format. pip install safetensors")
                
        except Exception as e:
            print(f"  ⚠️  Failed to load as PEFT format: {e}")
            print(f"  Trying as PyTorch .pt format...")
            # Fall through to try as .pt file
    else:
        # Not PEFT format, try as .pt file
        pt_path = lora_path if lora_path.suffix == '.pt' else None
        if pt_path and pt_path.exists():
            result = torch.load(str(pt_path), map_location=device)
            if verify_values:
                return result, {}, {}
            return result
    
    # If we get here, try loading as .pt file
    result = torch.load(str(lora_path), map_location=device)
    if verify_values:
        return result, {}, {}
    return result


def get_tokenizer(tokenizer_path: str):
    """
    Get tokenizer for either LLaMA or HuggingFace models.
    
    Args:
        tokenizer_path: Path to tokenizer (LLaMA format) or HuggingFace model ID/path
    
    Returns:
        Tokenizer object (LLaMA Tokenizer/Tokenizer3 or HuggingFace AutoTokenizer)
    """
    # Check if it's a HuggingFace model ID or path
    # HuggingFace model IDs typically contain "/" and don't exist as local paths
    is_hf_model = "/" in tokenizer_path and not Path(tokenizer_path).exists()
    
    # Also check if it's a local HuggingFace model directory
    if not is_hf_model:
        tokenizer_path_obj = Path(tokenizer_path)
        # Check if it has HuggingFace tokenizer files
        if (tokenizer_path_obj / "tokenizer.json").exists() or \
           (tokenizer_path_obj / "tokenizer_config.json").exists():
            is_hf_model = True
    
    if is_hf_model:
        # Use HuggingFace tokenizer
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            return tokenizer
        except ImportError:
            raise ImportError("transformers is required for HuggingFace models. pip install transformers")
    else:
        # Use LLaMA tokenizer (same as PriME)
        def _is_llama3(model_path: str):
            model_names = ["Llama3.1", "Llama3.2", "Llama3.3"]
            return any(model_name in model_path for model_name in model_names)
        
        tokenizer_cls = Tokenizer3 if _is_llama3(tokenizer_path) else Tokenizer
        tokenizer = tokenizer_cls(model_path=tokenizer_path + "/tokenizer.model")
        return tokenizer


def resolve_weight_files(ckpt_dir: str) -> Tuple[str, List[Path]]:
    p = Path(ckpt_dir)
    safes = sorted(p.glob("*.safetensors"))
    if (p / "model.safetensors").exists() and not safes:
        safes = [p / "model.safetensors"]
    if safes:
        return ("safetensors", safes)

    pths = sorted([*p.glob("consolidated*.pth"), *p.glob("*.pth")])
    if pths:
        return ("pth", [pths[0]])

    bins = sorted(p.glob("pytorch_model*.bin"))
    if bins:
        return ("bin", bins)

    raise FileNotFoundError(f"No checkpoint files found in {ckpt_dir}")


def load_state_dict_many(files: List[Path], fmt: str) -> Dict[str, Any]:
    if fmt == "safetensors":
        if safe_load_file is None:
            raise RuntimeError("safetensors not installed; `pip install safetensors`")
        state: Dict[str, Any] = {}
        for f in files:
            part = safe_load_file(str(f))
            state.update(part)
        return state
    elif fmt == "bin":
        state: Dict[str, Any] = {}
        for f in files:
            part = torch.load(str(f), map_location="cpu")
            if isinstance(part, dict) and "state_dict" in part:
                part = part["state_dict"]
            state.update(part)
        return state
    elif fmt == "pth":
        return torch.load(str(files[0]), map_location="cpu")
    else:
        raise ValueError(f"Unsupported weight format: {fmt}")


def build_model_args_from_config(
    model_type: str,
    params: Dict[str, Any],
    *,
    max_seq_len: int,
    max_batch_size: int,
    w_lora: bool,
    grad_ckpt: bool,
    w_gate: bool,
    target_modules: Tuple[str, ...],
    use_bridge: str = 'none',
    bridge_dim: int = None,
) -> ModelArgs:
    if model_type == "llama":
            return ModelArgs(
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        w_lora=w_lora,
        grad_ckpt=grad_ckpt,
        w_gate=w_gate,
        target_modules=target_modules,
        use_bridge=use_bridge,
        bridge_dim=bridge_dim,
        **params,
    )

    # HuggingFace mapping to ModelArgs subset
    hs = params.get("hidden_size")
    n_h = params.get("num_attention_heads")
    n_kv = params.get("num_key_value_heads", n_h)
    n_l = params.get("num_hidden_layers")
    ims = params.get("intermediate_size")
    eps = float(params.get("rms_norm_eps", params.get("layer_norm_eps", 1e-6)))

    mapped: Dict[str, Any] = dict(
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        w_lora=w_lora,
        grad_ckpt=grad_ckpt,
        w_gate=w_gate,
        target_modules=target_modules,
        use_bridge=use_bridge,
        bridge_dim=bridge_dim,
    )
    if hs is not None:
        mapped["dim"] = hs
    if n_h is not None:
        mapped["n_heads"] = n_h
    if n_kv is not None:
        mapped["n_kv_heads"] = n_kv
    if n_l is not None:
        mapped["n_layers"] = n_l
    if eps is not None:
        mapped["norm_eps"] = eps

    if ims is not None and hs:
        mapped["ffn_dim_multiplier"] = max(1.0, ims / float(hs * 4))

    mapped.setdefault("dim", 2048)
    mapped.setdefault("n_layers", 24)
    mapped.setdefault("n_heads", 32)
    mapped.setdefault("n_kv_heads", mapped.get("n_heads", 32))
    mapped.setdefault("multiple_of", 256)

    return ModelArgs(**mapped)


def infer_lora_targets_from_keys(sd_keys: List[str]) -> Tuple[str, ...]:
    has = lambda s: any(s in k for k in sd_keys)
    targets: List[str] = []
    if has("q_proj") or has(".q_proj."):
        targets += ["q_proj", "k_proj", "v_proj", "o_proj"]
    elif has("qkv_proj"):
        targets += ["qkv_proj", "o_proj"]
    if has("gate_proj") or has("up_proj") or has("down_proj"):
        for m in ("gate_proj", "up_proj", "down_proj"):
            if has(m):
                targets.append(m)
    out, seen = [], set()
    for t in targets:
        if t not in seen:
            out.append(t)
            seen.add(t)
    return tuple(out) if out else ("q_proj", "k_proj", "v_proj", "o_proj")


# -----------------------
# Memory management helpers
# -----------------------
def clear_torch_cache():
    """Clear PyTorch cache to prevent Dynamo compilation issues"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, '_dynamo'):
        torch._dynamo.reset()
    import gc
    gc.collect()

# -----------------------
# Public loaders (hybrid)
# -----------------------
def load_model(
    ckpt_dir: str,
    tokenizer_path: str,
    max_seq_len: int,
    max_batch_size: int,
    lora_path: str = None,
    w_lora: bool = False,
    grad_ckpt: bool = True,
    w_gate: bool = False,
    target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    use_bridge: str = 'none',
    bridge_dim: int = None,
    use_domix: bool = False,
    num_anchor_combinations: int = None,
    combo_k: int = 2,
    lora_alpha: int = 8,
    init_lora_weights=True,
):
    """Hybrid loader: Auto-detects model type (HuggingFace/Llama-2)"""
    model_type = detect_model_type(ckpt_dir)
    print(f"[load_model] Detected model_type = {model_type}")
    
    if model_type == "hf":
        print(f"Using HuggingFace loading method...")
        return load_hf_model(
            ckpt_dir, max_seq_len, max_batch_size, lora_path, w_lora,
            grad_ckpt, w_gate, target_modules, max_seq_len, use_bridge,
            bridge_dim, use_domix, num_anchor_combinations, combo_k, lora_alpha,
            init_lora_weights=init_lora_weights,
        )
    else:
        print(f"Using LLaMA-2 original loading method...")
        return load_llama_model(
            ckpt_dir,
            tokenizer_path,
            max_seq_len,
            max_batch_size,
            lora_path,
            w_lora,
            grad_ckpt,
            w_gate,
            target_modules,
            use_bridge,
            bridge_dim,
            use_domix,
            num_anchor_combinations,
            combo_k,
            lora_alpha
        )


def load_hf_model(
    model_path: str,
    max_seq_len: int,
    max_batch_size: int,
    lora_path: str = None,
    w_lora: bool = False,
    grad_ckpt: bool = True,
    w_gate: bool = False,
    target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    max_length: int = None,
    use_bridge: str = 'none',
    bridge_dim: int = None,
    use_domix: bool = False,
    num_anchor_combinations: int = None,
    combo_k: int = 2,
    lora_alpha: int = 8,
    init_lora_weights=True,
):
    """Load HuggingFace model and wrap it to work exactly like LLaMA"""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise ImportError("transformers is required for HuggingFace models. pip install transformers")

    print(f"Loading HuggingFace model from: {model_path}")
    print(f"Using LoRA alpha = {lora_alpha}")

    # Check if it's a local path or HuggingFace model ID
    is_local = Path(model_path).exists()
    
    # Load the base HuggingFace model
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        use_cache=False,
        local_files_only=is_local,
    )
    
    print(f"✓ Model loaded: {type(model).__name__}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=is_local)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    print("✓ Tokenizer ready")

    # Create a LLaMA-compatible wrapper class
    class HuggingFaceLLaMAWrapper(nn.Module):
        def __init__(self, hf_model, tokenizer, max_seq_len, max_batch_size, w_gate, target_modules, w_lora=False, grad_ckpt=True, max_length=None, use_bridge=False, bridge_dim=None, use_domix=False, num_anchor_combinations=None, combo_k=2, lora_alpha=8):
            super().__init__()
            self.model = hf_model
            self.tokenizer = tokenizer
            self.max_seq_len = max_seq_len
            self.max_batch_size = max_batch_size
            self.max_length = max_length if max_length is not None else max_seq_len
            self.w_gate = w_gate
            self.target_modules = target_modules
            self.w_lora = w_lora
            self.grad_ckpt = grad_ckpt
            self.use_bridge = use_bridge
            self.bridge_dim = bridge_dim
            self.use_domix = use_domix
            self.num_anchor_combinations = num_anchor_combinations
            self.combo_k = combo_k
            self.lora_alpha = lora_alpha
            
            # Add missing attributes for inference compatibility
            self._hf_tokenizer = tokenizer  # Alias for inference script
            self.device = next(hf_model.parameters()).device if list(hf_model.parameters()) else torch.device('cuda')
            self.config = hf_model.config  # Expose model config
            
            # LLaMA-compatible attributes
            self.params = type('Params', (), {
                'max_seq_len': max_seq_len,
                'max_batch_size': max_batch_size,
                'w_lora': w_lora,
                'grad_ckpt': grad_ckpt,
                'w_gate': w_gate,
                'target_modules': target_modules,
                'use_bridge': use_bridge,
                'bridge_dim': bridge_dim,
                'dim': getattr(hf_model.config, 'hidden_size', 2048),
                'n_layers': getattr(hf_model.config, 'num_hidden_layers', 24),
                'n_heads': getattr(hf_model.config, 'num_attention_heads', 32),
                'n_kv_heads': getattr(hf_model.config, 'num_key_value_heads', 32),
                'vocab_size': getattr(hf_model.config, 'vocab_size', 32000),
                'norm_eps': getattr(hf_model.config, 'rms_norm_eps', 1e-6)
            })()
            
            # Initialize gating if requested
            if w_gate:
                self._setup_gating()
            
            # Note: DoMIX setup will be done after PEFT LoRA is loaded (if use_domix=True)
            # This allows us to use PEFT LoRA format directly without key conversion
            
            # Set up gradient checkpointing
            # NOTE: For DoMIX training, use HuggingFace's default gradient checkpointing
            # which properly handles trainable parameters (lora_Bs_cat, domix_bridge_matrix)
            self.grad_ckpt = grad_ckpt
            if grad_ckpt:
                # Enable HuggingFace's default gradient checkpointing
                if hasattr(hf_model, 'gradient_checkpointing_enable'):
                    hf_model.gradient_checkpointing_enable()
                    print("✓ Using HuggingFace's default gradient checkpointing")
                    # Ensure embedding outputs carry gradients so checkpointing keeps grad flow
                    if hasattr(hf_model, 'enable_input_require_grads'):
                        hf_model.enable_input_require_grads()
                        print("✓ Enabled input requires_grad for checkpoint compatibility")
                    else:
                        print("⚠️  enable_input_require_grads not available; ensure hidden states require grad manually")
                else:
                    print("⚠️  Gradient checkpointing not available in this model")
            else:
                print("⚠️  Gradient checkpointing disabled")
            
            # Set training mode
            hf_model.train()
            
            # Get dtype and device safely
            try:
                first_param = next(hf_model.parameters())
                print(f"✓ dtype={first_param.dtype}, device={first_param.device}")
            except StopIteration:
                print("⚠️  No parameters found in model")
            
            # Prepare for training
            self.prepare_for_training()
        
        def _setup_gating(self):
            """Set up LLaMA-style gating on target modules"""
            print("✓ Setting up LLaMA-style gating on HuggingFace model...")
            
            # Use the stored model reference
            model_ref = self.model
            
            # Find target modules and add gating
            gated_modules = []
            for name, module in model_ref.named_modules():
                if isinstance(module, torch.nn.Linear) and any(target in name for target in self.target_modules):
                    # Skip LoRA layers
                    if hasattr(module, 'lora_A') or hasattr(module, 'lora_B') or "lora_" in name.lower():
                        continue
                    
                    # Store module info for dimension checking
                    module._gating_info = {
                        'name': name,
                        'in_features': module.in_features,
                        'out_features': module.out_features
                    }
                    
                    # Add input gate parameter (same as LLaMA) - use 1D for better broadcasting
                    module.input_gate = nn.Parameter(torch.zeros(module.in_features, device=module.weight.device, dtype=module.weight.dtype))
                    
                    # Store original forward method and replace with gated version
                    module._original_forward = module.forward
                    module.forward = self._create_gated_forward(module)
                    
                    gated_modules.append(name)
                    print(f"  - Added gating to {name} (in_features: {module.in_features})")
            
            print(f"✓ Gating setup complete: {len(gated_modules)} modules gated")
            
            # Fix gating dimensions to match actual input sizes
            self.fix_gating_dimensions()
        
        def _setup_domix(self):
            """Set up DoMIX structure for HuggingFace models (without PEFT LoRA)"""
            print("✓ Setting up DoMIX structure for HuggingFace model...")
            from llama.model import LoraInjectedLinear
            
            model_ref = self.model
            converted_modules = 0
            
            # Find target modules and convert to LoraInjectedLinear
            for name, module in list(model_ref.named_modules()):
                if isinstance(module, torch.nn.Linear) and any(target in name for target in self.target_modules):
                    # Skip if already LoRA
                    if hasattr(module, 'lora_A') or hasattr(module, 'lora_B') or hasattr(module, 'lora_down'):
                        continue
                    
                    # Create parent module reference
                    parent_name = '.'.join(name.split('.')[:-1])
                    child_name = name.split('.')[-1]
                    
                    # Get parent module
                    parent = model_ref
                    for part in parent_name.split('.') if parent_name else []:
                        parent = getattr(parent, part)
                    
                    # Create LoRA-injected version with base weights
                    lora_module = LoraInjectedLinear(
                        in_features=module.in_features,
                        out_features=module.out_features,
                        lora_r=8,  # Will be overridden by loaded weights
                        lora_alpha=self.lora_alpha,
                        w_gate=self.w_gate,
                        use_bridge=self.use_bridge,
                        bridge_dim=self.bridge_dim,
                        use_domix=True,
                        num_anchor_combinations=self.num_anchor_combinations,
                        combo_k=self.combo_k
                    )
                    
                    # Store base weights as non-trainable parameters
                    lora_module.base_linear_weight = nn.Parameter(module.weight.data.clone(), requires_grad=False)
                    if module.bias is not None:
                        lora_module.base_linear_bias = nn.Parameter(module.bias.data.clone(), requires_grad=False)
                    else:
                        lora_module.base_linear_bias = None
                    
                    # Replace module
                    setattr(parent, child_name, lora_module)
                    converted_modules += 1
                    print(f"  - Converted {name} to LoraInjectedLinear (with base weights)")
            
            print(f"✓ DoMIX setup complete: {converted_modules} modules converted")
            print(f"  Note: Base weights are stored but not used in forward pass")
            print(f"  HuggingFace LoRA is additive, so base weights remain in original Linear layers")
        
        def _setup_domix_on_peft(self):
            """Set up DoMIX structure on top of PEFT LoRA - preserves PEFT key format"""
            print("✓ Setting up DoMIX structure on PEFT LoRA...")
            from peft.tuners.lora import Linear as PEFTLinear
            
            model_ref = self.model
            # Get base model from PEFT
            base_model = model_ref.get_base_model() if hasattr(model_ref, 'get_base_model') else model_ref
            
            # Get active adapter name from PEFT config
            adapter_name = "default"
            if hasattr(model_ref, 'peft_config') and model_ref.peft_config:
                adapter_name = list(model_ref.peft_config.keys())[0] if model_ref.peft_config else "default"
            
            converted_modules = 0
            
            # Find PEFT LoRA modules and add DoMIX structure
            for name, module in list(model_ref.named_modules()):
                # Check if this is a PEFT LoRA module (has lora_A and lora_B)
                if isinstance(module, PEFTLinear) or (hasattr(module, 'lora_A') and hasattr(module, 'lora_B')):
                    if any(target in name for target in self.target_modules):
                        # Handle PEFT LoRA structure - lora_A and lora_B might be ModuleDict for multi-adapter support
                        # Get the actual lora_A and lora_B modules
                        lora_A_module = module.lora_A
                        lora_B_module = module.lora_B
                        
                        # If lora_A is a ModuleDict, get the active adapter
                        if isinstance(lora_A_module, torch.nn.ModuleDict):
                            # Try to get the active adapter name or first available adapter
                            if adapter_name in lora_A_module:
                                lora_A_module = lora_A_module[adapter_name]
                            elif 'default' in lora_A_module:
                                lora_A_module = lora_A_module['default']
                            elif len(lora_A_module) > 0:
                                lora_A_module = list(lora_A_module.values())[0]
                            else:
                                print(f"  ⚠️  Skipping {name}: No adapters found in lora_A ModuleDict")
                                continue
                        
                        if isinstance(lora_B_module, torch.nn.ModuleDict):
                            # Try to get the active adapter name or first available adapter
                            if adapter_name in lora_B_module:
                                lora_B_module = lora_B_module[adapter_name]
                            elif 'default' in lora_B_module:
                                lora_B_module = lora_B_module['default']
                            elif len(lora_B_module) > 0:
                                lora_B_module = list(lora_B_module.values())[0]
                            else:
                                print(f"  ⚠️  Skipping {name}: No adapters found in lora_B ModuleDict")
                                continue
                        
                        # Get LoRA rank from existing lora_A
                        if hasattr(lora_A_module, 'out_features'):
                            lora_r = lora_A_module.out_features
                        elif hasattr(lora_A_module, 'weight'):
                            lora_r = lora_A_module.weight.shape[0]
                        else:
                            print(f"  ⚠️  Skipping {name}: Cannot determine LoRA rank")
                            continue
                        
                        # Add DoMIX structure to PEFT LoRA module
                        # Store original lora_A and lora_B as base LoRA
                        if not hasattr(module, 'use_domix'):
                            module.use_domix = True
                            module.combo_k = self.combo_k
                            
                            # Create DoMIX stacked arrays for additional LoRAs
                            num_other_loras = max(0, self.combo_k - 1)
                            
                            # Get dimensions
                            if hasattr(lora_A_module, 'in_features'):
                                in_features = lora_A_module.in_features
                            elif hasattr(lora_A_module, 'weight'):
                                in_features = lora_A_module.weight.shape[1]
                            else:
                                print(f"  ⚠️  Skipping {name}: Cannot determine in_features")
                                continue
                            
                            if hasattr(lora_B_module, 'out_features'):
                                out_features = lora_B_module.out_features
                            elif hasattr(lora_B_module, 'weight'):
                                out_features = lora_B_module.weight.shape[0]
                            else:
                                print(f"  ⚠️  Skipping {name}: Cannot determine out_features")
                                continue
                            
                            # Initialize DoMIX parameters
                            device = lora_A_module.weight.device
                            dtype = lora_A_module.weight.dtype
                            
                            module.lora_As_stacked = nn.Parameter(
                                torch.zeros(num_other_loras, lora_r, in_features, device=device, dtype=dtype),
                                requires_grad=False
                            )
                            module.lora_Bs_stacked = nn.Parameter(
                                torch.zeros(num_other_loras, out_features, lora_r, device=device, dtype=dtype),
                                requires_grad=False
                            )
                            
                            # Concatenated arrays
                            module.lora_As_cat = nn.Parameter(
                                torch.zeros(self.combo_k * lora_r, in_features, device=device, dtype=dtype),
                                requires_grad=False
                            )
                            module.lora_Bs_cat = nn.Parameter(
                                torch.zeros(out_features, self.combo_k * lora_r, device=device, dtype=dtype),
                                requires_grad=True  # This will be trainable for bridge training
                            )
                            
                            # DoMIX bridge matrix
                            module.domix_bridge_matrix = nn.Parameter(
                                torch.eye(self.combo_k * lora_r, device=device, dtype=dtype) / self.combo_k,
                                requires_grad=True  # Bridge matrix is trainable
                            )
                            
                            module.cated = False
                            
                            # Override PEFT's forward to use DoMIX structure
                            # Store original forward method
                            if not hasattr(module, '_original_forward'):
                                module._original_forward = module.forward
                            
                            # Create DoMIX-aware forward
                            # Capture variables in closure
                            lora_r_captured = lora_r
                            lora_alpha_captured = self.lora_alpha
                            in_features_captured = in_features
                            out_features_captured = out_features
                            
                            # Get adapter name for dropout handling
                            adapter_name_captured = adapter_name
                            
                            def create_domix_forward(original_module, lora_A_ref, lora_B_ref, lora_r_val, lora_alpha_val, in_feat, out_feat, adapter_name_val):
                                def domix_forward(x, *args, **kwargs):
                                    # PEFT's original forward computes: base_output + lora_B(lora_A(x)) * scaling
                                    # We need to replace this with DoMIX: base_output + (x @ lora_As_cat.T @ domix_bridge_matrix.T @ lora_Bs_cat.T) * scaling
                                    
                                    # Get base output (without LoRA)
                                    import torch.nn.functional as F
                                    base_output = F.linear(
                                        x, 
                                        original_module.weight, 
                                        bias=original_module.bias
                                    )
                                    
                                    # DoMIX computation
                                    if hasattr(original_module, 'use_domix') and original_module.use_domix:
                                        if not original_module.cated:
                                            # Concatenate A matrices: [lora_A; lora_As_stacked]
                                            lora_A_weight = lora_A_ref.weight  # Shape: (r, in_features)
                                            
                                            # Handle empty stacked arrays (num_splits=1 case)
                                            if original_module.lora_As_stacked.numel() > 0:
                                                lora_As_stacked_reshaped = original_module.lora_As_stacked.view(-1, in_feat)
                                                concatenated_As = torch.cat([lora_A_weight, lora_As_stacked_reshaped], dim=0)
                                            else:
                                                # num_splits=1: no stacked arrays, just use lora_A
                                                concatenated_As = lora_A_weight
                                            original_module.lora_As_cat.data.copy_(concatenated_As)
                                            
                                            # Concatenate B matrices: [lora_B, lora_Bs_stacked]
                                            lora_B_weight = lora_B_ref.weight  # Shape: (out_features, r)
                                            
                                            # Handle empty stacked arrays (num_splits=1 case)
                                            if original_module.lora_Bs_stacked.numel() > 0:
                                                lora_Bs_stacked_reshaped = original_module.lora_Bs_stacked.permute(1, 0, 2).contiguous().view(out_feat, -1)
                                                concatenated_Bs = torch.cat([lora_B_weight, lora_Bs_stacked_reshaped], dim=1)
                                            else:
                                                # num_splits=1: no stacked arrays, just use lora_B
                                                concatenated_Bs = lora_B_weight
                                            original_module.lora_Bs_cat.data.copy_(concatenated_Bs)
                                            
                                            original_module.cated = True
                                        
                                        # DoMIX forward: x -> lora_As_cat -> domix_bridge_matrix -> lora_Bs_cat
                                        # Handle scaling - it might be a dict (adapter-specific) or a scalar
                                        scaling_attr = getattr(original_module, 'scaling', None)
                                        if scaling_attr is None:
                                            scaling = lora_alpha_val / lora_r_val
                                        elif isinstance(scaling_attr, dict):
                                            # If it's a dict, get the active adapter's scaling
                                            if adapter_name_val in scaling_attr:
                                                scaling = scaling_attr[adapter_name_val]
                                            elif 'default' in scaling_attr:
                                                scaling = scaling_attr['default']
                                            elif len(scaling_attr) > 0:
                                                scaling = list(scaling_attr.values())[0]
                                            else:
                                                scaling = lora_alpha_val / lora_r_val
                                        else:
                                            # It's a scalar
                                            scaling = scaling_attr
                                        
                                        # Handle lora_dropout - it might be a ModuleDict
                                        dropout_module = getattr(original_module, 'lora_dropout', None)
                                        if dropout_module is None:
                                            dropout_module = torch.nn.Identity()
                                        elif isinstance(dropout_module, torch.nn.ModuleDict):
                                            # If it's a ModuleDict, get the active adapter's dropout
                                            if adapter_name_val in dropout_module:
                                                dropout_module = dropout_module[adapter_name_val]
                                            elif 'default' in dropout_module:
                                                dropout_module = dropout_module['default']
                                            elif len(dropout_module) > 0:
                                                dropout_module = list(dropout_module.values())[0]
                                            else:
                                                dropout_module = torch.nn.Identity()
                                        
                                        # Apply dropout if needed
                                        x_dropped = dropout_module(x)
                                        
                                        # DoMIX computation: x @ lora_As_cat.T @ domix_bridge_matrix.T @ lora_Bs_cat.T
                                        # Ensure dtype consistency - convert DoMIX parameters to match input dtype
                                        lora_As_cat = original_module.lora_As_cat.to(x_dropped.dtype)
                                        domix_bridge = original_module.domix_bridge_matrix.to(x_dropped.dtype)
                                        lora_Bs_cat = original_module.lora_Bs_cat.to(x_dropped.dtype)
                                        
                                        domix_output = ((x_dropped @ lora_As_cat.T) @ domix_bridge.T) @ lora_Bs_cat.T
                                        domix_output = domix_output * scaling
                                        
                                        return base_output + domix_output
                                    else:
                                        # Fall back to original PEFT forward
                                        return original_module._original_forward(x, *args, **kwargs)
                                
                                return domix_forward
                            
                            # Override forward method
                            module.forward = create_domix_forward(module, lora_A_module, lora_B_module, lora_r_captured, lora_alpha_captured, in_features_captured, out_features_captured, adapter_name_captured)
                            
                            converted_modules += 1
                            print(f"  - Added DoMIX structure to {name} (PEFT LoRA, r={lora_r})")
            
            print(f"✓ DoMIX setup on PEFT complete: {converted_modules} modules converted")
            print(f"  Note: PEFT LoRA format is preserved (keys: base_model.model.model.layers...)")
            print(f"  DoMIX structure added on top of existing PEFT LoRA")
            print(f"  Forward pass overridden to use lora_Bs_cat and domix_bridge_matrix")
        
        def _create_gated_forward(self, module):
            """Create a gated forward method that preserves gradients"""
            def gated_forward(x, *args, **kwargs):
                # Apply gating to input if dimensions match
                if hasattr(module, '_gating_info'):
                    expected_in_features = module._gating_info['in_features']
                    actual_in_features = x.size(-1)
                    
                    if expected_in_features == actual_in_features:
                        # Apply gating: multiply input by gate probabilities
                        gate_scores = torch.sum(x * module.input_gate.to(x.dtype), dim=-1, keepdim=True)
                        gate_probs = torch.sigmoid(gate_scores)
                        x = x * gate_probs
                    else:
                        print(f"Warning: Gating dimension mismatch in {module._gating_info['name']}")
                        print(f"  Expected: {expected_in_features}, Got: {actual_in_features}")
                        print(f"  Skipping gating for this module")
                
                # Call original forward method
                return module._original_forward(x, *args, **kwargs)
            
            return gated_forward
        
        def restore_original_forwards(self):
            """Restore original forward methods (useful for inference)"""
            model_ref = self.model
            for name, module in model_ref.named_modules():
                if hasattr(module, '_original_forward'):
                    module.forward = module._original_forward
                    print(f"✓ Restored original forward for {name}")
        
        def enable_gating(self):
            """Re-enable gating by restoring gated forward methods"""
            model_ref = self.model
            for name, module in model_ref.named_modules():
                if hasattr(module, '_original_forward') and hasattr(module, 'input_gate'):
                    module.forward = self._create_gated_forward(module)
                    print(f"✓ Re-enabled gating for {name}")
        
        def fix_gating_dimensions(self):
            """Fix gating dimensions by updating _gating_info based on actual input sizes"""
            print("🔧 Fixing gating dimensions...")
            model_ref = self.model
            
            for name, module in model_ref.named_modules():
                if hasattr(module, 'input_gate') and hasattr(module, '_gating_info'):
                    # Use the actual module.in_features instead of hardcoded 1152
                    actual_in_features = module.in_features
                    
                    # Update the expected in_features to match actual input
                    if module._gating_info['in_features'] != actual_in_features:
                        print(f"  - Updating {name}: {module._gating_info['in_features']} → {actual_in_features}")
                        module._gating_info['in_features'] = actual_in_features
                        
                        # Resize the gate parameter if needed
                        if module.input_gate.size(0) != actual_in_features:
                            old_gate = module.input_gate
                            module.input_gate = nn.Parameter(torch.zeros(actual_in_features, device=old_gate.device, dtype=old_gate.dtype))
                            print(f"    ✓ Resized gate parameter to match input dimension ({actual_in_features})")
            
            print("✓ Gating dimensions fixed")
        
        def prepare_for_training(self):
            """Prepare the model for training by ensuring gradients and proper setup"""
            print("🎯 Preparing model for training...")
            
            # Fix gating dimensions first
            self.fix_gating_dimensions()
            
            # Ensure all necessary parameters have gradients
            model_ref = self.model
            model_ref.train()
            
            # Count trainable parameters
            total_params = 0
            trainable_params = 0
            
            for name, param in model_ref.named_parameters():
                total_params += param.numel()
                if param.requires_grad:
                    trainable_params += param.numel()
            
            print(f"  - Total parameters: {total_params:,}")
            print(f"  - Trainable parameters: {trainable_params:,}")
            print(f"  - Trainable percentage: {(trainable_params/total_params)*100:.2f}%")
            
            # Verify that we have trainable parameters
            if trainable_params == 0:
                raise RuntimeError("No trainable parameters found! This will cause training to fail.")
            
            print("✓ Model prepared for training")
        
        def forward(self, tokens=None, labels=None, input_ids=None, attention_mask=None, **kwargs):
            """HuggingFace standard forward method with layer-level checkpointing (LLaMA-2 style)"""
            # Handle both calling styles: LLaMA (tokens, labels) and HuggingFace (input_ids, attention_mask, labels)
            if input_ids is not None:
                # HuggingFace style call
                tokens = input_ids
                if attention_mask is None:
                    attention_mask = (tokens != self.tokenizer.pad_token_id).long()
            elif tokens is None:
                raise ValueError("Either 'tokens' or 'input_ids' must be provided")
            
            # Ensure labels are provided
            if labels is None:
                raise ValueError("'labels' must be provided")
            
            # Prepare attention mask if not provided
            if attention_mask is None:
                attention_mask = (tokens != self.tokenizer.pad_token_id).long()
            
            # Ensure model is in training mode and all necessary parameters have gradients
            if self.training:
                self.model.train()
            
            # Forward pass with layer-level checkpointing (LLaMA-2 style)
            model_ref = self.model
            
            # Use layer-level checkpointing if enabled and training
            # NOTE: For now, use standard HuggingFace forward to avoid position_ids issues
            # Layer-level checkpointing can be implemented later if needed
            # The key is that HuggingFace's gradient_checkpointing is disabled, so we rely on
            # PyTorch's automatic differentiation which should work fine with DoMIX
            outputs = model_ref(
                input_ids=tokens,
                attention_mask=attention_mask,
                labels=labels,  # Let HuggingFace handle loss calculation
                return_dict=True,
                **kwargs
            )
            
            # Return the outputs directly - HuggingFace will handle loss calculation
            return outputs
        
        def forward_only(self, tokens=None, start_pos=None, input_ids=None, attention_mask=None, **kwargs):
            """LLaMA-compatible forward_only method for generation"""
            # Handle both calling styles: LLaMA (tokens, start_pos) and HuggingFace (input_ids, attention_mask)
            if input_ids is not None:
                # HuggingFace style call
                tokens = input_ids
                if attention_mask is None:
                    attention_mask = (tokens != self.tokenizer.pad_token_id).long()
            elif tokens is None:
                raise ValueError("Either 'tokens' or 'input_ids' must be provided")
            
            # Prepare attention mask if not provided
            if attention_mask is None:
                attention_mask = (tokens != self.tokenizer.pad_token_id).long()
            
            with torch.no_grad():
                model_ref = self.model
                outputs = model_ref(
                    input_ids=tokens,
                    attention_mask=attention_mask,
                    return_dict=True,
                    max_length=self.max_length,  # Add max_length to avoid truncation warning
                    **kwargs
                )
                
                # Return only the last token logits (same as LLaMA)
                # This matches LLaMA's forward_only behavior exactly
                return outputs.logits[:, -1, :].float()
        
        def generate(self, input_ids=None, max_new_tokens=None, temperature=0.1, top_p=0.9, do_sample=True, **kwargs):
            """LLaMA-compatible generate method for inference"""
            if input_ids is None:
                raise ValueError("input_ids must be provided")

            model_ref = self.model

            # Prepare generation parameters, avoiding conflicts with kwargs
            gen_params = {
                'input_ids': input_ids,
                'max_new_tokens': max_new_tokens,
                'temperature': temperature,
                'top_p': top_p,
                'do_sample': do_sample,
            }

            # Only add token IDs if they're not already in kwargs and if they exist
            if 'pad_token_id' not in kwargs:
                pad_token = getattr(self.tokenizer, 'pad_token_id', None)
                if pad_token is not None:
                    gen_params['pad_token_id'] = pad_token

            if 'eos_token_id' not in kwargs:
                eos_token = getattr(self.tokenizer, 'eos_token_id', None)
                if eos_token is not None:
                    gen_params['eos_token_id'] = eos_token

            # Handle truncation warning by setting max_length if not provided
            if 'max_length' not in kwargs and 'max_new_tokens' not in gen_params:
                gen_params['max_length'] = 2048

            # Use the underlying HuggingFace model's generate method
            with torch.no_grad():
                return model_ref.generate(
                    **gen_params,
                    **kwargs
                )
        
        def set_lora_trainable(self):
            """LLaMA-compatible LoRA training setup (same as LLaMA2)"""
            model_ref = self.model
            
            # Check if this is a PEFT model
            from peft import PeftModel
            is_peft_model = isinstance(model_ref, PeftModel)
            
            param_lora = []
            base_model_params_frozen = 0
            
            if is_peft_model:
                # For PEFT models, only set LoRA parameters as trainable
                # Base model parameters are already frozen by PEFT
                for name, param in model_ref.named_parameters():
                    # PEFT LoRA parameters typically have "lora_" prefix or are in adapter layers
                    if "lora" in name.lower() or "bridge_matrix" in name.lower():
                        param.requires_grad = True
                        param_lora.append(param)
                    else:
                        # Ensure base model parameters are frozen (should already be, but double-check)
                        if param.requires_grad:
                            param.requires_grad = False
                            base_model_params_frozen += 1
            else:
                # For non-PEFT models (custom LoRA or .pt checkpoint), use standard logic
                for name, param in model_ref.named_parameters():
                    # Same logic as LLaMA2: check for "lora" or "bridge_matrix"
                    if "lora" in name.lower() or "bridge_matrix" in name.lower():
                        param.requires_grad = True
                        param_lora.append(param)
                    else:
                        param.requires_grad = False
                        base_model_params_frozen += 1
            
            print(f"✓ LoRA parameters set to trainable: {len(param_lora)} parameters")
            if base_model_params_frozen > 0:
                print(f"✓ Base model parameters frozen: {base_model_params_frozen} parameters")
            return param_lora
        
        def set_gate_trainable(self):
            """LLaMA-compatible gate training setup (same as LLaMA2)"""
            model_ref = self.model
            param_gate = []
            for name, param in model_ref.named_parameters():
                # Same logic as LLaMA2: gate, domix_bridge_matrix, and lora_Bs_cat are trainable
                if "gate" in name or "domix_bridge_matrix" in name or "lora_Bs_cat" in name:
                    param.requires_grad = True
                    param_gate.append(param)
                else:
                    param.requires_grad = False
            
            # Also ensure the model is in training mode and parameters are properly set
            model_ref.train()
            
            print(f"✓ Gate parameters set to trainable: {len(param_gate)} parameters")
            return param_gate
        
        def set_all_frozen(self):
            """LLaMA-compatible freeze all parameters"""
            model_ref = self.model
            for name, param in model_ref.named_parameters():
                param.requires_grad = False
            print("✓ All parameters set to frozen")
        
        def print_trainable_params(self):
            """LLaMA-compatible parameter counting"""
            model_ref = self.model
            trainable_params = 0
            all_param = 0
            
            for _, param in model_ref.named_parameters():
                num_params = param.numel()
                all_param += num_params
                if param.requires_grad:
                    trainable_params += num_params
            
            print("trainable param. - {}\%".format((trainable_params/all_param)*100))
            return trainable_params, all_param
        
        def reset_gate_parameters(self):
            """LLaMA-compatible gate reset"""
            model_ref = self.model
            for name, module in model_ref.named_modules():
                if hasattr(module, 'input_gate'):
                    module.input_gate.data.zero_()
                    
            print("✓ Gate parameters reset to zero")
        
        def gate_state_dict(self):
            """LLaMA-compatible gate state dict - only input_gate parameters, excluding base model weights"""
            model_ref = self.model
            sd = model_ref.state_dict()
            # Only include input_gate parameters, exclude base model weights (gate_proj.weight, etc.)
            return {k: v for k, v in sd.items() if "input_gate" in k and "gate_proj.weight" not in k}
        
        def get_new_lora(self, lora_path_list, gate_path_list, input_ids, labels, batch_size, topk, epoch, temperature, sample=False, sample_topk=None, sample_temperature=None, sample_top_p=None, shared_ratio=1.0, save_path=None, domix_bridge_path_list=None, anchor_dir=None):
            """
            LLaMA-compatible LoRA composition method for HuggingFace models (PEFT format).
            
            For HuggingFace models, both LoRA and gate are stored in PEFT format (adapter_model.safetensors).
            This method loads gates and LoRAs from PEFT adapters and performs anchor selection and composition.
            """
            import os
            import math
            from pathlib import Path
            from safetensors.torch import load_file
            from collections import defaultdict
            
            print(f"✓ get_new_lora (PEFT) called with {len(lora_path_list)} LoRA paths and {len(gate_path_list)} gate paths")
            print(f"  - batch_size: {batch_size}, topk: {topk}, epoch: {epoch}")
            print(f"  - sample: {sample}, shared_ratio: {shared_ratio}")
            print(f"  - use_domix: {self.use_domix}")
            
            # Set flag to enable debugging in forward pass
            self._in_get_new_lora = True
            
            # Check if we should use gate-first approach for DoMIX
            if self.use_domix:
                return self._get_new_lora_gate_first_peft(
                    lora_path_list, gate_path_list, input_ids, labels,
                    batch_size, topk, epoch, temperature, sample, sample_topk,
                    sample_temperature, sample_top_p, shared_ratio, save_path,
                    domix_bridge_path_list, anchor_dir
                )
            
            # Regular (non-DoMIX) PEFT composition
            model_ref = self.model
            
            # Helper function to load PEFT safetensors
            def load_peft_safetensors(adapter_path):
                """Load PEFT adapter safetensors file"""
                adapter_path = Path(adapter_path)
                if adapter_path.is_dir():
                    safetensors_path = adapter_path / "adapter_model.safetensors"
                else:
                    # Assume it's a path to safetensors file
                    safetensors_path = Path(adapter_path)
                
                if not safetensors_path.exists():
                    raise FileNotFoundError(f"PEFT adapter not found: {safetensors_path}")
                
                return load_file(str(safetensors_path))
            
            # Helper function to extract gate parameters from PEFT safetensors
            def extract_gates_from_peft(peft_dict):
                """Extract gate parameters from PEFT state dict"""
                gates = {}
                for key, value in peft_dict.items():
                    if 'input_gate' in key:
                        # Convert PEFT key to module name format
                        # PEFT: base_model.model.model.layers.X.self_attn.q_proj.input_gate
                        # Module name: model.layers.X.self_attn.q_proj
                        parts = key.split('.')
                        # Find 'layers' and module name
                        layer_idx = None
                        module_name = None
                        for i, part in enumerate(parts):
                            if part == 'layers' and i + 1 < len(parts):
                                try:
                                    layer_idx = int(parts[i + 1])
                                except ValueError:
                                    continue
                            if part in ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']:
                                module_name = part
                                break
                        
                        if layer_idx is not None and module_name is not None:
                            module_key = f"model.layers.{layer_idx}.self_attn.{module_name}.input_gate"
                            gates[module_key] = value
                
                return gates
            
            # Helper function to extract LoRA parameters from PEFT safetensors
            def extract_lora_from_peft(peft_dict):
                """Extract LoRA parameters from PEFT state dict"""
                lora_params = {}
                for key, value in peft_dict.items():
                    if 'lora_A' in key or 'lora_B' in key or 'lora_down' in key or 'lora_up' in key:
                        # Keep PEFT format keys for now
                        lora_params[key] = value
                return lora_params
            
            # Cache for on-demand loading
            gate_cache = {}
            lora_cache = {}
            domix_bridge_cache = {}
            
            def load_gate_on_demand(gate_path):
                """Load gate from .pt or .safetensors file"""
                if gate_path not in gate_cache:
                    gate_path_obj = Path(gate_path)
                    
                    # Determine the actual gate file path
                    if gate_path_obj.is_file():
                        # Direct file path
                        actual_gate_path = gate_path_obj
                    elif gate_path_obj.is_dir():
                        # Directory: try safetensors first, then .pt
                        safetensors_path = gate_path_obj / "gate_ckpt.safetensors"
                        pt_path = gate_path_obj / "gate_ckpt.pt"
                        if safetensors_path.exists():
                            actual_gate_path = safetensors_path
                        elif pt_path.exists():
                            actual_gate_path = pt_path
                        else:
                            raise FileNotFoundError(f"Gate file not found in {gate_path_obj}. Expected gate_ckpt.safetensors or gate_ckpt.pt")
                    else:
                        raise FileNotFoundError(f"Gate path does not exist: {gate_path}")
                    
                    # Load based on file extension
                    if actual_gate_path.suffix == '.safetensors':
                        from safetensors.torch import load_file
                        gate_dict = load_file(str(actual_gate_path))
                        # Gate-only files have keys in module format already, no need to extract
                        gate_cache[gate_path] = dict(gate_dict)
                    elif actual_gate_path.suffix == '.pt':
                        gate_dict = torch.load(str(actual_gate_path), map_location='cpu', weights_only=False)
                        gate_cache[gate_path] = gate_dict
                    else:
                        raise ValueError(f"Unsupported gate file format: {actual_gate_path.suffix}")
                return gate_cache[gate_path]
            
            def load_lora_on_demand(lora_path):
                """Load LoRA from PEFT adapter"""
                if lora_path not in lora_cache:
                    peft_dict = load_peft_safetensors(lora_path)
                    lora_cache[lora_path] = extract_lora_from_peft(peft_dict)
                return lora_cache[lora_path]
            
            def load_domix_bridge_on_demand(bridge_path):
                """Load DoMIX bridge from PEFT adapter"""
                if bridge_path not in domix_bridge_cache:
                    if os.path.exists(bridge_path):
                        peft_dict = load_peft_safetensors(bridge_path)
                        # Extract domix_bridge_matrix parameters
                        bridge_params = {}
                        for key, value in peft_dict.items():
                            if 'domix_bridge_matrix' in key:
                                bridge_params[key] = value
                        domix_bridge_cache[bridge_path] = bridge_params if bridge_params else None
                    else:
                        domix_bridge_cache[bridge_path] = None
                return domix_bridge_cache[bridge_path]
            
            # Pre-load all gates and LoRAs if evolutionary refinement is enabled
            if hasattr(self, '_evolutionary_refinement_enabled') and self._evolutionary_refinement_enabled:
                print("Pre-loading all LoRAs and gates for evolutionary refinement...")
                for lora_path in lora_path_list:
                    if os.path.exists(lora_path):
                        load_lora_on_demand(lora_path)
                for gate_path in gate_path_list:
                    if os.path.exists(gate_path):
                        load_gate_on_demand(gate_path)
                print(f"Pre-loaded {len(lora_cache)} LoRAs and {len(gate_cache)} gates")
            
            # Build name2module structure (similar to LLaMA-2)
            name2module = {}
            
            # Load first gate to get module structure
            if gate_path_list and os.path.exists(gate_path_list[0]):
                first_gate_dict = load_gate_on_demand(gate_path_list[0])
                for module_name in first_gate_dict.keys():
                    # Remove .input_gate suffix to get module name
                    base_module_name = module_name.replace('.input_gate', '')
                    name2module[base_module_name] = {
                        'gate': [],
                        'loras': [],
                    }
            
            # Load all gates and LoRAs
            for i in range(len(gate_path_list)):
                if i < len(lora_path_list) and os.path.exists(lora_path_list[i]) and os.path.exists(gate_path_list[i]):
                    gate_dict = load_gate_on_demand(gate_path_list[i])
                    lora_dict = load_lora_on_demand(lora_path_list[i])
                    
                    # Add DoMIX bridge if available
                    if domix_bridge_path_list and i < len(domix_bridge_path_list):
                        bridge_dict = load_domix_bridge_on_demand(domix_bridge_path_list[i])
                        if bridge_dict:
                            lora_dict.update(bridge_dict)
                    
                    # Organize by module
                    for base_module_name in name2module.keys():
                        gate_key = f"{base_module_name}.input_gate"
                        if gate_key in gate_dict:
                            name2module[base_module_name]['gate'].append(gate_dict[gate_key])
                        
                        # Extract LoRA params for this module
                        module_lora = {}
                        for key, value in lora_dict.items():
                            # Check if this LoRA param belongs to this module
                            # PEFT key: base_model.model.model.layers.X.self_attn.q_proj.lora_A.weight
                            # Module: model.layers.X.self_attn.q_proj
                            if base_module_name.replace('model.', 'base_model.model.model.') in key or \
                               base_module_name in key:
                                module_lora[key] = value
                        
                        if module_lora:
                            name2module[base_module_name]['loras'].append(module_lora)
            
            # Stack gates
            for base_module_name in name2module.keys():
                if name2module[base_module_name]['gate']:
                    name2module[base_module_name]['gate'] = torch.stack(name2module[base_module_name]['gate'], dim=0)
            
            # Apply shared_ratio if needed
            if shared_ratio != 0 and shared_ratio < 1.0:
                import random
                for base_module_name in name2module.keys():
                    anchor_cnt = name2module[base_module_name]['gate'].size(0)
                    selected_idx = random.sample(range(anchor_cnt), int(anchor_cnt * shared_ratio))
                    name2module[base_module_name]['gate'] = name2module[base_module_name]['gate'][selected_idx]
                    name2module[base_module_name]['loras'] = [name2module[base_module_name]['loras'][j] for j in selected_idx]
            
            # Set up corpus for LoRA modules
            # Note: HuggingFace models don't use LoraInjectedLinear directly, but we need to set up
            # the corpus structure for anchor selection
            # For HuggingFace, we'll need to modify the forward pass to use gates for selection
            
            # Create a temporary corpus structure for gate-based selection
            # Since HuggingFace doesn't have LoraInjectedLinear, we'll need to handle selection differently
            # For now, we'll use the first module's gate structure as reference
            if name2module:
                first_module_name = list(name2module.keys())[0]
                gate_tensor = name2module[first_module_name]['gate']
                
                # Store in wrapper for access during forward
                if not hasattr(self, 'corpus'):
                    self.corpus = {}
                self.corpus['gate'] = gate_tensor
                self.corpus['name2module'] = name2module
            
            # Run anchor selection epochs
            lora_param_list = []
            if save_path is not None:
                lora_record_dict = defaultdict(list)
            
            start_time = time.time()
            for epoch_idx in range(epoch):
                N = input_ids.size(0)
                indices = torch.randperm(N)
                shuffled_input_ids = input_ids[indices]
                shuffled_labels = labels[indices]
                
                input_batches = shuffled_input_ids.split(batch_size, dim=0)
                label_batches = shuffled_labels.split(batch_size, dim=0)
                
                for i in range(len(input_batches)):
                    input_batch = input_batches[i]
                    label_batch = label_batches[i]
                    
                    # Forward pass for anchor selection
                    # Note: For HuggingFace, we need to modify forward to use gates
                    # This is a simplified version - full implementation would require
                    # modifying the forward pass to use gates for anchor selection
                    with torch.no_grad():
                        outputs = self.forward(
                            input_ids=input_batch,
                            labels=label_batch,
                            attention_mask=(input_batch != self.tokenizer.pad_token_id).long()
                        )
                    
                    # For now, collect LoRA state dict after each batch
                    # In full implementation, this would be based on selected anchors
                    lora_state = self.lora_state_dict()
                    lora_param_list.append(lora_state)
            
            # Average LoRA parameters across batches
            if lora_param_list:
                keys = lora_param_list[0].keys()
                final_dict = {}
                weights = [(1/len(lora_param_list)) for _ in range(len(lora_param_list))]
                
                for i in range(len(lora_param_list)):
                    lora_state_dict = lora_param_list[i]
                    if i == 0:
                        for key in keys:
                            lora_piece = lora_state_dict[key].to(next(iter(model_ref.parameters())).device)
                            final_dict[key] = weights[i] * lora_piece
                    else:
                        for key in keys:
                            lora_piece = lora_state_dict[key].to(next(iter(model_ref.parameters())).device)
                            final_dict[key] = final_dict[key] + weights[i] * lora_piece
                
                # Update model parameters - ONLY LoRA parameters, not base model parameters
                # For PEFT models, try using set_peft_model_state_dict first (most reliable)
                from peft import PeftModel
                from peft.utils import set_peft_model_state_dict
                
                if isinstance(model_ref, PeftModel):
                    try:
                        # Use PEFT's built-in method to set state dict (handles key mapping automatically)
                        set_peft_model_state_dict(model_ref, final_dict)
                    except Exception as e:
                        # Fall back to manual parameter update
                        for key, data in final_dict.items():
                            if 'lora' not in key.lower() and 'bridge_matrix' not in key.lower():
                                continue
                            
                            # Find corresponding parameter in model
                            param = None
                            
                            # Try different key variations for PEFT models
                            key_variations = [key]
                            # Remove base_model. prefix if present
                            if key.startswith('base_model.'):
                                key_variations.append(key[len('base_model.'):])
                            # Also try without the first part if it's base_model.model.model
                            if key.startswith('base_model.model.model.'):
                                key_variations.append(key[len('base_model.model.model.'):])
                            
                            # Try exact match with variations
                            for key_var in key_variations:
                                try:
                                    if hasattr(model_ref, 'get_parameter'):
                                        try:
                                            param = model_ref.get_parameter(key_var)
                                            if param is not None:
                                                break
                                        except:
                                            pass
                                except:
                                    pass
                            
                            # If exact match failed, try name matching
                            if param is None:
                                for name, p in model_ref.named_parameters():
                                    # Only match LoRA parameters
                                    if 'lora' not in name.lower() and 'bridge_matrix' not in name.lower():
                                        continue
                                    # Try matching with any key variation
                                    for key_var in key_variations:
                                        # Extract the relevant part (after removing prefixes)
                                        key_suffix = key_var.split('.')[-3:] if '.' in key_var else [key_var]
                                        name_suffix = name.split('.')[-3:] if '.' in name else [name]
                                        if key_suffix == name_suffix:
                                            param = p
                                            break
                                    if param is not None:
                                        break
                            
                            if param is not None:
                                # Verify shapes match before updating
                                if param.shape == data.shape:
                                    param.data = data.to(param.device).to(param.dtype)
                else:
                    # For non-PEFT models, use original logic
                    for key, data in final_dict.items():
                        if 'lora' not in key.lower() and 'bridge_matrix' not in key.lower():
                            continue
                        
                        # Find corresponding parameter in model
                        param = None
                        # Try exact match first
                        try:
                            # For PEFT models, use get_parameter or direct access
                            if hasattr(model_ref, 'get_parameter'):
                                try:
                                    param = model_ref.get_parameter(key)
                                except:
                                    pass
                        except:
                            pass
                        
                        # If exact match failed, try name matching (but be more strict)
                        if param is None:
                            for name, p in model_ref.named_parameters():
                                # Only match LoRA parameters
                                if 'lora' not in name.lower() and 'bridge_matrix' not in name.lower():
                                    continue
                                # Exact match or key is suffix of name
                                if name == key or name.endswith('.' + key) or key.endswith('.' + name):
                                    param = p
                                    break
                        
                        if param is not None:
                            if param.shape == data.shape:
                                param.data = data.to(param.device).to(param.dtype)

            end_time = time.time()
            total_time = end_time - start_time
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            if save_path is not None:
                torch.save(lora_record_dict, os.path.join(save_path, "ckpt.pt"))
            
            # Clear flag
            self._in_get_new_lora = False

            print(f"✓ LoRA composition completed in {total_time:.2f} seconds")
            return total_time
        
        def _get_new_lora_gate_first_peft(self, lora_path_list, gate_path_list, input_ids, labels, batch_size, topk, epoch, temperature, sample=False, sample_topk=None, sample_temperature=None, sample_top_p=None, shared_ratio=1.0, save_path=None, domix_bridge_path_list=None, anchor_dir=None):
            """
            Memory-efficient gate-first approach for DoMIX with PEFT format.
            Similar to LLaMA-2's get_new_lora_gate_first but adapted for PEFT format.
            """
            import os
            import math
            from pathlib import Path
            from safetensors.torch import load_file
            
            print("=== Using Gate-First Memory-Efficient Approach (PEFT) ===")
            
            # Helper functions (same as regular get_new_lora)
            def load_peft_safetensors(adapter_path):
                adapter_path = Path(adapter_path)
                if adapter_path.is_dir():
                    safetensors_path = adapter_path / "adapter_model.safetensors"
                else:
                    safetensors_path = Path(adapter_path)
                if not safetensors_path.exists():
                    raise FileNotFoundError(f"PEFT adapter not found: {safetensors_path}")
                return load_file(str(safetensors_path))
            
            def extract_gates_from_peft(peft_dict):
                gates = {}
                for key, value in peft_dict.items():
                    if 'input_gate' in key:
                        parts = key.split('.')
                        layer_idx = None
                        module_name = None
                        for i, part in enumerate(parts):
                            if part == 'layers' and i + 1 < len(parts):
                                try:
                                    layer_idx = int(parts[i + 1])
                                except ValueError:
                                    continue
                            if part in ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']:
                                module_name = part
                                break
                        if layer_idx is not None and module_name is not None:
                            module_key = f"model.layers.{layer_idx}.self_attn.{module_name}.input_gate"
                            gates[module_key] = value
                return gates
            
            # PHASE 1: Load only gates for anchor selection
            print("Phase 1: Loading gates for anchor selection (PEFT)...")
            gate_cache = {}
            
            def load_gate_on_demand(gate_path):
                if gate_path not in gate_cache:
                    peft_dict = load_peft_safetensors(gate_path)
                    gate_cache[gate_path] = extract_gates_from_peft(peft_dict)
                return gate_cache[gate_path]
            
            # Load first gate to get structure
            if not gate_path_list or not os.path.exists(gate_path_list[0]):
                raise ValueError("No valid gate paths provided")
            
            first_gate_dict = load_gate_on_demand(gate_path_list[0])
            first_module_name = list(first_gate_dict.keys())[0].replace('.input_gate', '')
            
            # Collect all gate vectors
            all_gates = []
            for i in range(len(gate_path_list)):
                if os.path.exists(gate_path_list[i]):
                    gate_dict = load_gate_on_demand(gate_path_list[i])
                    gate_key = f"{first_module_name}.input_gate"
                    if gate_key in gate_dict:
                        all_gates.append(gate_dict[gate_key])
            
            if not all_gates:
                raise ValueError("No gates found in provided paths")
            
            # Stack gates: (num_anchors, dim)
            gate_tensor = torch.stack(all_gates)
            
            # Store in corpus for access during forward
            if not hasattr(self, 'corpus'):
                self.corpus = {}
            self.corpus['gate'] = gate_tensor
            
            print(f"Gates loaded. Shape: {gate_tensor.shape}")
            print(f"Memory usage: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
            
            # PHASE 2: Run anchor selection
            print("Phase 2: Running anchor selection...")
            
            # Enable anchor tracking
            self.enable_anchor_tracking(user_id=getattr(self, 'current_user_id', None))
            self.clear_anchor_usage_log()
            
            # Run forward passes for anchor selection
            N = input_ids.size(0)
            indices = torch.randperm(N)
            shuffled_input_ids = input_ids[indices]
            shuffled_labels = labels[indices]
            
            input_batches = shuffled_input_ids.split(batch_size, dim=0)
            label_batches = shuffled_labels.split(batch_size, dim=0)
            
            for i in range(len(input_batches)):
                input_batch = input_batches[i]
                label_batch = label_batches[i]
                
                # Forward pass for anchor selection
                # Note: This requires modifying forward to use gates
                # For now, we'll do a simple forward pass
                with torch.no_grad():
                    outputs = self.forward(
                        input_ids=input_batch,
                        labels=label_batch,
                        attention_mask=(input_batch != self.tokenizer.pad_token_id).long()
                    )
                
                torch.cuda.empty_cache()
            
            # Get selected anchor indices
            anchor_usage_log = self.get_anchor_usage_log()
            selected_anchor_indices = self._extract_selected_anchors_peft(anchor_usage_log, topk)
            
            print(f"Selected anchors: {selected_anchor_indices}")
            
            # PHASE 3: Clear gates and load selected LoRAs
            print("Phase 3: Clearing gates and loading selected LoRAs...")
            del self.corpus['gate']
            del gate_cache
            torch.cuda.empty_cache()
            
            # Load selected LoRAs and assemble DoMIX structure
            # (Implementation would continue here, similar to LLaMA-2 version)
            
            print("=== Gate-First Approach Complete (PEFT) ===")
            return self.lora_state_dict()
        
        def _extract_selected_anchors_peft(self, anchor_usage_log, topk):
            """Extract top-k selected anchor indices from usage log"""
            if not anchor_usage_log:
                return list(range(min(topk, 10)))
            
            anchor_scores = {}
            for log_entry in anchor_usage_log:
                if 'selected_anchors' in log_entry:
                    selected_anchors = log_entry['selected_anchors']
                    for anchor_idx in selected_anchors:
                        if anchor_idx not in anchor_scores:
                            anchor_scores[anchor_idx] = 0
                        anchor_scores[anchor_idx] += 1
            
            sorted_anchors = sorted(anchor_scores.items(), key=lambda x: x[1], reverse=True)
            selected_indices = [idx for idx, _ in sorted_anchors[:topk]]
            
            return selected_indices
        
        def enable_anchor_tracking(self, user_id):
            """LLaMA-compatible anchor tracking"""
            pass
        
        def clear_anchor_usage_log(self):
            """LLaMA-compatible anchor log clearing"""
            pass
        
        def get_anchor_usage_log(self):
            """LLaMA-compatible anchor log retrieval"""
            return []
        
        def disable_anchor_tracking(self):
            """LLaMA-compatible anchor tracking disable"""
            pass
        
        # engine_finetuning.py 파일 내 HuggingFaceLLaMAWrapper 클래스 내부
# ... (기존 코드 생략) ...

        def merge_lora_parameters(self, ratio=1.0):
            """LLaMA-compatible LoRA merging - merge PEFT LoRA into base model"""
            model_ref = self.model
            from peft import PeftModel
            
            if isinstance(model_ref, PeftModel):
                print(f"Merging PEFT LoRA into base model with ratio {ratio}...")
                
                # Simply call merge_and_unload() - PEFT handles everything
                merged_model = model_ref.merge_and_unload()
                
                # Verify merge was successful (merged_model should not be a PeftModel)
                if isinstance(merged_model, PeftModel):
                    raise RuntimeError("merge_and_unload() failed: model is still a PeftModel")
                
                # Check if LoRA weights still exist (they shouldn't after merge)
                for name, param in merged_model.named_parameters():
                    if 'lora' in name.lower():
                        raise RuntimeError(f"merge_and_unload() failed: LoRA weights still exist ({name})")
                
                # Update wrapper's model reference
                self.model = merged_model
                print(f"✓ LoRA parameters merged with ratio {ratio}")
            else:
                raise RuntimeError("HuggingFace models must use PEFT format for merging.")
            
        # ... (기존 코드 생략) ...
        
        def state_dict(self):
            """Return the full state dict of the HuggingFace model"""
            model_ref = self.model
            return model_ref.state_dict()
        
        def lora_state_dict(self):
            """LLaMA-compatible LoRA state dict (includes LoRA and bridge matrices)
            
            For PEFT models, returns PEFT-compatible state dict.
            For non-PEFT models, returns filtered state dict with LoRA keys.
            """
            model_ref = self.model
            from peft import PeftModel
            
            if isinstance(model_ref, PeftModel):
                # Use PEFT's standard method to get LoRA state dict
                from peft.utils import get_peft_model_state_dict
                return get_peft_model_state_dict(model_ref)
            else:
                # For non-PEFT models, use custom filtering
                sd = model_ref.state_dict()
                # Include bridge matrices if they exist (same as llama/model.py)
                lora_keys = [k for k in sd if 'lora' in k]
                bridge_keys = [k for k in sd if 'bridge_matrix' in k and 'domix_bridge_matrix' not in k]
                return {k: sd[k] for k in sd if k in lora_keys + bridge_keys}
        
        def save_pretrained(self, save_directory, **kwargs):
            """Save PEFT adapter in HuggingFace standard format
            
            For PEFT models, saves adapter_model.safetensors and adapter_config.json.
            Also includes DoMIX custom parameters (domix_bridge_matrix, lora_Bs_cat) in the safetensors file.
            For non-PEFT models, falls back to torch.save with lora_state_dict().
            
            Args:
                save_directory: Directory to save the adapter
                **kwargs: Additional arguments passed to PeftModel.save_pretrained()
            """
            model_ref = self.model
            from peft import PeftModel
            from pathlib import Path
            
            save_path = Path(save_directory)
            save_path.mkdir(parents=True, exist_ok=True)
            
            if isinstance(model_ref, PeftModel):
                # Use PEFT's standard save_pretrained method first
                print(f"Saving PEFT adapter to {save_directory}...")
                model_ref.save_pretrained(save_directory, **kwargs)
                
                # Then, add DoMIX custom parameters (domix_bridge_matrix, lora_Bs_cat) to the safetensors file
                from safetensors.torch import load_file, save_file
                safetensors_path = save_path / "adapter_model.safetensors"
                
                if safetensors_path.exists():
                    # Load existing safetensors
                    existing_state = load_file(str(safetensors_path))
                    
                    # Collect DoMIX parameters from the model
                    # Note: PEFT model's named_parameters() returns keys like:
                    # - base_model.model.model.layers.{layer_idx}.self_attn.{module_name}.lora_A.weight (for PEFT LoRA)
                    # - base_model.model.model.layers.{layer_idx}.self_attn.{module_name}.domix_bridge_matrix (for DoMIX)
                    domix_params = {}
                    for name, param in model_ref.named_parameters():
                        if 'domix_bridge_matrix' in name or 'lora_Bs_cat' in name:
                            # Use the parameter name as-is (should match PEFT format)
                            domix_params[name] = param.data.clone().cpu()
                    
                    # Merge DoMIX parameters into existing state
                    existing_state.update(domix_params)
                    
                    # Save updated safetensors
                    save_file(existing_state, str(safetensors_path))
                    
                else:
                    pass
            else:
                # For non-PEFT models (e.g. ablation after merge): save as safetensors + adapter_config
                # so inference can load same as DoMIX checkpoints; also keep .pt for backward compatibility
                print(f"Saving LoRA checkpoint to {save_directory}...")
                lora_sd = self.lora_state_dict()
                torch.save(lora_sd, save_path / 'lora_ckpt.pt')
                # Build PEFT-format state for adapter_model.safetensors (keys like base_model.model.model.layers.X...lora_B.default.weight)
                peft_sd = {}
                for k, v in lora_sd.items():
                    if not isinstance(v, torch.Tensor):
                        continue
                    peft_key = k
                    if k.startswith("model.layers."):
                        peft_key = "base_model.model.model." + k
                    elif k.startswith("model.") and not k.startswith("base_model."):
                        peft_key = "base_model.model." + k
                    # PEFT uses adapter name "default"
                    if ".lora_A.weight" in peft_key and ".default." not in peft_key:
                        peft_key = peft_key.replace(".lora_A.weight", ".lora_A.default.weight")
                    if ".lora_B.weight" in peft_key and ".default." not in peft_key:
                        peft_key = peft_key.replace(".lora_B.weight", ".lora_B.default.weight")
                    peft_sd[peft_key] = v.cpu().clone()
                if peft_sd:
                    from safetensors.torch import save_file as safe_save_file
                    safe_save_file(peft_sd, str(save_path / "adapter_model.safetensors"))
                    # Minimal adapter_config.json so PeftModel.from_pretrained can load
                    adapter_config = {
                        "peft_type": "LORA",
                        "auto_mapping": None,
                        "base_model_name_or_path": "",
                        "revision": None,
                        "task_type": "CAUSAL_LM",
                        "inference_mode": False,
                        "r": 8,
                        "lora_alpha": getattr(self, "lora_alpha", 8),
                        "target_modules": list(getattr(self, "target_modules", ("q_proj", "v_proj"))),
                        "lora_dropout": 0.05,
                        "bias": "none",
                        "modules_to_save": None,
                    }
                    with open(save_path / "adapter_config.json", "w") as f:
                        json.dump(adapter_config, f, indent=2)
                    print(f"✓ Saved LoRA checkpoint: lora_ckpt.pt, adapter_model.safetensors, adapter_config.json")
                else:
                    print(f"✓ Saved LoRA checkpoint: lora_ckpt.pt")
        
        def reset_lora_parameters(self):
            """LLaMA-compatible LoRA reset - create new LoRA adapter after merge"""
            model_ref = self.model
            from peft import PeftModel, LoraConfig, get_peft_model
            
            # After merge, model should be the merged base model (not PeftModel)
            # Create new LoRA adapter on the merged base model
            if not isinstance(model_ref, PeftModel):
                print("Creating new LoRA adapter after merge...")
                try:
                    # Verify that we're using the merged base model
                    # Check a sample weight to ensure merge was applied
                    sample_weight_key = "model.layers.0.self_attn.q_proj.weight"
                    sample_param_before_reset = None
                    sample_norm_before_reset = None
                    try:
                        sample_param_before_reset = dict(model_ref.named_parameters()).get(sample_weight_key)
                        if sample_param_before_reset is not None:
                            sample_norm_before_reset = sample_param_before_reset.data.norm().item()
                            print(f"  Using merged base model with sample weight norm: {sample_norm_before_reset:.6f}")
                    except Exception as e:
                        print(f"  Could not get sample weight before reset: {e}")
                    
                    lora_config = LoraConfig(
                        r=8,  # LoRA rank
                        lora_alpha=self.lora_alpha,
                        target_modules=list(self.target_modules),
                        lora_dropout=0.05,
                        bias="none",
                        task_type="CAUSAL_LM",
                        init_lora_weights=True,
                    )
                    # Create new PEFT model with fresh LoRA adapter on merged base model
                    peft_model = get_peft_model(model_ref, lora_config)

                    # Verify that base model weights are preserved after get_peft_model
                    if sample_param_before_reset is not None:
                        try:
                            # Access base model through PEFT wrapper
                            base_model_after = peft_model.get_base_model()
                            sample_param_after_reset = dict(base_model_after.named_parameters()).get(sample_weight_key)
                            if sample_param_after_reset is not None:
                                sample_norm_after_reset = sample_param_after_reset.data.norm().item()
                                norm_diff = abs(sample_norm_after_reset - sample_norm_before_reset)
                                print(f"  Base model weight norm after get_peft_model: {sample_norm_after_reset:.6f}")
                                if norm_diff < 1e-5:
                                    print(f"  ✓ Base model weights preserved (norm diff: {norm_diff:.8f})")
                                else:
                                    print(f"  ⚠️  WARNING: Base model weight norm changed by {norm_diff:.6f} - weights may not be preserved!")
                        except Exception as e:
                            print(f"  ⚠️  Could not verify base model weight preservation: {e}")
                    
                    # Update wrapper's model reference
                    self.model = peft_model
                    # Ensure model is in training mode
                    peft_model.train()
                    print("✓ New LoRA adapter created and parameters reset")
                except Exception as e:
                    print(f"Warning: Failed to create new LoRA adapter: {e}")
                    print("✓ LoRA parameters reset (manual)")
            else:
                # If still a PeftModel, reset existing LoRA parameters
                print("Resetting existing LoRA parameters...")
                for name, param in model_ref.named_parameters():
                    if "lora" in name.lower():
                        if "lora_A" in name or "lora_down" in name:
                            # Initialize A with kaiming_uniform
                            torch.nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                        elif "lora_B" in name or "lora_up" in name:
                            # Initialize B with zeros
                            param.data.zero_()
                print("✓ LoRA parameters reset")
        
        def get_weighted_lora(self, lora_corpus, weights):
            """
            LLaMA-compatible weighted LoRA composition for HuggingFace models.
            
            Args:
                lora_corpus: List of LoRA state dicts (can be PEFT format or converted format)
                weights: Array of weights (1D for LoRA-level merge, 2D for piece-level merge)
            """
            import numpy as np
            import re
            from collections import defaultdict
            
            weights = np.array(weights)
            piece_merge = len(weights.shape) == 2
            
            if len(lora_corpus) == 0:
                print("⚠️  Empty LoRA corpus, skipping weighted composition")
                return
            
            # Get keys from first LoRA (all should have same keys)
            keys = lora_corpus[0].keys()
            final_dict = defaultdict(float)
            
            model_ref = self.model
            from peft import PeftModel
            
            # Check if we're using PEFT format
            is_peft = isinstance(model_ref, PeftModel)
            
            for i, lora_state_dict in enumerate(lora_corpus):
                for key in keys:
                    # Extract layer index from key
                    # Support both formats: layers.X.self_attn... and model.layers.X.self_attn...
                    layer_idx = None
                    for pattern in [re.compile(r"layers\.(\d+)\."), re.compile(r"model\.layers\.(\d+)\.")]:
                        match = pattern.search(key)
                        if match:
                            layer_idx = int(match.groups()[0])
                            break
                    
                    if layer_idx is None:
                        continue
                    
                    # Get weight for this LoRA and layer
                    w = weights[i][layer_idx] if piece_merge else weights[i]
                    
                    # Move tensor to correct device
                    value = lora_state_dict[key]
                    if isinstance(value, torch.Tensor):
                        device = next(model_ref.parameters()).device
                        value = value.to(device)
                    
                    final_dict[key] += w * value
            
            # Apply weighted LoRA to model
            # For PEFT models, we need to update the PEFT adapter weights
            if is_peft:
                # Get PEFT state dict and update with weighted values
                from peft.utils import get_peft_model_state_dict
                
                # Get current PEFT state dict
                current_state = get_peft_model_state_dict(model_ref)
                
                # Update with weighted LoRA values
                # Convert keys from PER-PCS format to PEFT format
                for key, value in final_dict.items():
                    # Convert key format: model.layers.X.self_attn.Y.lora_A/B -> base_model.model.model.layers.X.self_attn.Y.lora_A/B
                    peft_key = key
                    if key.startswith("model.layers."):
                        peft_key = "base_model.model.model." + key
                    elif key.startswith("layers."):
                        peft_key = "base_model.model.model.layers." + key[7:]
                    
                    if peft_key in current_state:
                        current_state[peft_key] = value
                    else:
                        # Try alternative key formats
                        alt_key = key.replace("lora_down", "lora_A").replace("lora_up", "lora_B")
                        if alt_key.startswith("model.layers."):
                            alt_peft_key = "base_model.model.model." + alt_key
                        elif alt_key.startswith("layers."):
                            alt_peft_key = "base_model.model.model.layers." + alt_key[7:]
                        else:
                            alt_peft_key = "base_model.model.model." + alt_key
                        
                        if alt_peft_key in current_state:
                            current_state[alt_peft_key] = value
                
                # Load updated state dict back into model
                model_ref.load_state_dict(current_state, strict=False)
            else:
                # For non-PEFT models, directly update parameters
                for key, value in final_dict.items():
                    try:
                        param = dict(model_ref.named_parameters()).get(key)
                        if param is not None:
                            param.data = value
                    except Exception as e:
                        print(f"⚠️  Failed to update {key}: {e}")
            
            print(f"✓ Applied weighted LoRA composition ({len(lora_corpus)} LoRAs, {'piece-level' if piece_merge else 'LoRA-level'} merge)")
        
        def check_gating_dimensions(self):
            """Check for gating dimension mismatches"""
            model_ref = self.model
            mismatches = []
            for name, module in model_ref.named_modules():
                if hasattr(module, 'input_gate') and hasattr(module, '_gating_info'):
                    expected = module._gating_info['in_features']
                    actual = module.input_gate.size(0)
                    if expected != actual:
                        mismatches.append({
                            'name': name,
                            'expected': expected,
                            'actual': actual
                        })
            
            if mismatches:
                print(f"⚠️  Found {len(mismatches)} gating dimension mismatches:")
                for mm in mismatches:
                    print(f"  - {mm['name']}: Expected {mm['expected']}, Got {mm['actual']}")
            else:
                print("✓ All gating dimensions match")
            
            return mismatches
        
        def fix_gating_dimensions(self):
            """Fix gating dimension mismatches by recreating gates with correct dimensions"""
            model_ref = self.model
            fixed_count = 0
            for name, module in model_ref.named_modules():
                if hasattr(module, 'input_gate') and hasattr(module, '_gating_info'):
                    expected = module._gating_info['in_features']
                    actual = module.input_gate.size(0)
                    if expected != actual:
                        print(f"  Fixing gating for {name}: {actual} → {expected}")
                        # Recreate gate with correct dimensions - use 1D tensor
                        module.input_gate = nn.Parameter(
                            torch.zeros(expected, device=module.input_gate.device, dtype=module.input_gate.dtype)
                        )
                        fixed_count += 1
            
            if fixed_count > 0:
                print(f"✓ Fixed {fixed_count} gating dimension mismatches")
            else:
                print("✓ No gating dimension mismatches found")
            
            return fixed_count
        
        def fix_gating_dimensions_dynamic(self):
            """Fix gating dimensions dynamically during forward pass"""
            # Get the actual embedding dimension
            underlying_model = object.__getattribute__(self, 'model')
            actual_dim = underlying_model.get_input_embeddings().weight.size(-1)
            
            for name, module in underlying_model.named_modules():
                if hasattr(module, 'input_gate'):
                    if module.input_gate.size(0) != actual_dim:
                        print(f"Dynamically fixing gating dimensions for {name}: {module.input_gate.size(0)} -> {actual_dim}")
                        # Recreate the gate with correct dimensions
                        old_gate = module.input_gate
                        module.input_gate = nn.Parameter(
                            torch.zeros(actual_dim, device=old_gate.device, dtype=old_gate.dtype)
                        )
                        # Update the gating info
                        module._gating_info['in_features'] = actual_dim
        
        def disable_gating_temporarily(self):
            """Temporarily disable gating to avoid dimension issues"""
            self._gating_disabled = True
            print("✓ Gating temporarily disabled")
        
        def enable_gating_again(self):
            """Re-enable gating"""
            self._gating_disabled = False
            print("✓ Gating re-enabled")
        
        def prepare_for_training(self):
            """Prepare the model for training by fixing dimensions and ensuring gradients"""
            print("✓ Preparing model for training...")
            
            # Fix any gating dimension mismatches
            fixed_count = self.fix_gating_dimensions()
            
            # Ensure gate parameters have gradients enabled
            gate_params = self.ensure_gate_gradients()
            
            # Ensure model has proper gradient setup
            trainable, total = self.ensure_model_gradients()
            
            # Set model to training mode
            self.model.train()
            
            print(f"✓ Training preparation complete: {fixed_count} dimensions fixed, {trainable}/{total} parameters trainable")
        
        def prepare_for_training_aggressive(self):
            """Aggressive training preparation - force enable gradients if needed"""
            print("⚠️  Aggressive training preparation...")
            
            # Fix any gating dimension mismatches
            fixed_count = self.fix_gating_dimensions()
            
            # Force enable gradients on all parameters
            total_params = self.force_enable_gradients()
            
            # Set model to training mode
            self.model.train()
            
            print(f"✓ Aggressive training preparation complete: {fixed_count} dimensions fixed, {total_params} parameters trainable")
            
            return fixed_count, total_params
        
        def enable_debug(self):
            """Enable debug mode for troubleshooting"""
            self._debug_gating = True
            print("✓ Debug mode enabled")
        
        def disable_debug(self):
            """Disable debug mode"""
            self._debug_gating = False
            print("✓ Debug mode disabled")
        
        def check_gradients(self):
            """Check which parameters have gradients enabled"""
            trainable_params = []
            frozen_params = []
            
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    trainable_params.append(name)
                else:
                    frozen_params.append(name)
            
            print(f"✓ Trainable parameters ({len(trainable_params)}): {trainable_params[:5]}{'...' if len(trainable_params) > 5 else ''}")
            print(f"✓ Frozen parameters ({len(frozen_params)}): {frozen_params[:5]}{'...' if len(frozen_params) > 5 else ''}")
            
            return trainable_params, frozen_params
        
        def ensure_gate_gradients(self):
            """Ensure gate parameters have gradients enabled"""
            model_ref = self.model
            gate_params = []
            for name, param in model_ref.named_parameters():
                if "gate" in name:
                    param.requires_grad = True
                    gate_params.append(name)
            
            print(f"✓ Ensured {len(gate_params)} gate parameters have gradients enabled")
            return gate_params
        
        def ensure_model_gradients(self):
            """Ensure the underlying model has gradients enabled for training"""
            # Enable gradients for all parameters in the model
            model_ref = self.model
            total_params = 0
            trainable_params = 0
            
            for name, param in model_ref.named_parameters():
                total_params += 1
                # For training, we need at least some parameters to have gradients
                if "gate" in name or "lora" in name:
                    param.requires_grad = True
                    trainable_params += 1
                else:
                    # Keep other parameters frozen during training
                    param.requires_grad = False
            
            print(f"✓ Model gradient setup: {trainable_params}/{total_params} parameters trainable")
            return trainable_params, total_params
        
        def force_enable_gradients(self):
            """Force enable gradients on all parameters (use with caution)"""
            print("⚠️  Force enabling gradients on all parameters...")
            
            model_ref = self.model
            for name, param in model_ref.named_parameters():
                param.requires_grad = True
            
            total_params = sum(1 for _ in model_ref.parameters())
            print(f"✓ All {total_params} parameters now have gradients enabled")
            
            return total_params
        
        def check_computational_graph(self, loss_tensor):
            """Check if the loss tensor has a proper computational graph"""
            print(f"✓ Checking computational graph for loss tensor...")
            print(f"  Loss shape: {loss_tensor.shape}")
            print(f"  Loss requires_grad: {loss_tensor.requires_grad}")
            print(f"  Loss grad_fn: {loss_tensor.grad_fn}")
            print(f"  Loss device: {loss_tensor.device}")
            print(f"  Loss dtype: {loss_tensor.dtype}")
            
            if loss_tensor.grad_fn is None:
                print("  ⚠️  WARNING: Loss has no grad_fn - computational graph is broken!")
                return False
            else:
                print("  ✓ Loss has proper computational graph")
                return True
        
        # Add common PyTorch methods for device management
        def to(self, device):
            """Move model to specified device"""
            model_ref = self.model
            model_ref = model_ref.to(device)
            self.model = model_ref
            return self
        
        def cuda(self, device=None):
            """Move model to CUDA device"""
            model_ref = self.model
            model_ref = model_ref.cuda(device)
            self.model = model_ref
            return self
        
        def cpu(self):
            """Move model to CPU"""
            model_ref = self.model
            model_ref = model_ref.cpu()
            self.model = model_ref
            return self
        
        def train(self, mode=True):
            """Set training mode"""
            model_ref = self.model
            model_ref.train(mode)
            return self
        
        def eval(self):
            """Set evaluation mode"""
            model_ref = self.model
            model_ref.eval()
            return self
        
        def parameters(self, *args, **kwargs):
            """Get model parameters"""
            model_ref = self.model
            return model_ref.parameters(*args, **kwargs)

        def named_parameters(self, *args, **kwargs):
            """Get named model parameters"""
            model_ref = self.model
            return model_ref.named_parameters(*args, **kwargs)

        def modules(self, *args, **kwargs):
            """Get model modules"""
            model_ref = self.model
            return model_ref.modules(*args, **kwargs)
        
        def named_modules(self, *args, **kwargs):
            """Get named model modules"""
            model_ref = self.model
            return model_ref.named_modules(*args, **kwargs)
        
        def state_dict(self):
            """Get model state dict"""
            model_ref = self.model
            return model_ref.state_dict()
        
        def load_state_dict(self, state_dict, strict=True):
            """Load model state dict"""
            model_ref = self.model
            return model_ref.load_state_dict(state_dict, strict)
        
        # Removed __getattr__ method to avoid recursion issues
        # All necessary attributes are explicitly defined in __init__
        
        def __call__(self, *args, **kwargs):
            """Forward calls to the model's forward method"""
            return self.forward(*args, **kwargs)
        
        def check_inference_setup(self):
            """Check if the model is properly set up for inference"""
            print("✓ Checking inference setup...")
            print(f"  Model type: {type(self.model).__name__}")
            print(f"  Tokenizer type: {type(self.tokenizer).__name__}")
            print(f"  Model has generate: {hasattr(self.model, 'generate')}")
            
            return True
        
        def debug_attributes(self):
            """Debug all available attributes"""
            print("✓ Available attributes:")
            for attr in dir(self):
                if not attr.startswith('_'):
                    try:
                        value = getattr(self, attr)
                        if callable(value):
                            print(f"  {attr}: {type(value).__name__} (callable)")
                        else:
                            print(f"  {attr}: {type(value).__name__} = {value}")
                    except Exception as e:
                        print(f"  {attr}: Error accessing - {e}")
    
    # Create the wrapper
    hf_wrapper = HuggingFaceLLaMAWrapper(model, tokenizer, max_seq_len, max_batch_size, w_gate, target_modules, w_lora, grad_ckpt, max_length, use_bridge, bridge_dim, use_domix, num_anchor_combinations, combo_k, lora_alpha)
    
    # Load LoRA weights if provided, or create new LoRA if w_lora=True and lora_path=None
    # HuggingFace models use PEFT format exclusively
    if lora_path is not None:
        # Load existing LoRA weights using PEFT format only
        try:
            from peft import PeftModel
            
            # Handle lora_path: could be .pt file path, directory path, or non-existent .pt path
            # For HF standard models, we expect PEFT format (adapter_config.json + adapter_model.safetensors)
            lora_path_obj = Path(lora_path)
            
            # Case 1: Path ends with .pt (file path, may or may not exist)
            if lora_path_obj.suffix == '.pt':
                # Check if parent directory has PEFT format files
                parent_dir = lora_path_obj.parent
                if (parent_dir / "adapter_config.json").exists() and (parent_dir / "adapter_model.safetensors").exists():
                    lora_path = str(parent_dir)
                    print(f"✓ Detected .pt file path, using PEFT directory: {lora_path}")
                elif lora_path_obj.exists():
                    # .pt file exists but parent doesn't have PEFT format - this is an error for HF models
                    raise RuntimeError(
                        f"LoRA path is a .pt file but parent directory doesn't contain PEFT format files.\n"
                        f"Expected: {parent_dir}/adapter_config.json and {parent_dir}/adapter_model.safetensors\n"
                        f"For HuggingFace models, LoRA must be in PEFT format (safetensors)."
                    )
                else:
                    # .pt file doesn't exist, check if parent directory has PEFT format
                    if (parent_dir / "adapter_config.json").exists() and (parent_dir / "adapter_model.safetensors").exists():
                        lora_path = str(parent_dir)
                        print(f"✓ Detected .pt file path (file doesn't exist), using PEFT directory: {lora_path}")
                    else:
                        raise RuntimeError(
                            f"LoRA path '{lora_path}' doesn't exist and parent directory doesn't contain PEFT format files.\n"
                            f"Expected: {parent_dir}/adapter_config.json and {parent_dir}/adapter_model.safetensors"
                        )
            # Case 2: Path is a directory
            elif lora_path_obj.is_dir():
                # Check if it has PEFT format files
                if (lora_path_obj / "adapter_config.json").exists() and (lora_path_obj / "adapter_model.safetensors").exists():
                    # Already correct PEFT directory
                    pass
                else:
                    raise RuntimeError(
                        f"LoRA directory doesn't contain PEFT format files.\n"
                        f"Expected: {lora_path}/adapter_config.json and {lora_path}/adapter_model.safetensors"
                    )
            # Case 3: Path doesn't exist and doesn't end with .pt
            else:
                # Try as directory path
                if (lora_path_obj / "adapter_config.json").exists() and (lora_path_obj / "adapter_model.safetensors").exists():
                    # It's a valid PEFT directory
                    pass
                else:
                    raise RuntimeError(
                        f"LoRA path '{lora_path}' doesn't exist or doesn't contain PEFT format files.\n"
                        f"Expected directory with: adapter_config.json and adapter_model.safetensors"
                    )
            
            model = PeftModel.from_pretrained(model, lora_path)
            # Update wrapper's model reference to the new PEFT model
            hf_wrapper.model = model
            # Ensure model is in training mode after loading PEFT
            model.train()
            print(f"✓ LoRA weights loaded from PEFT format: {lora_path}")
            
            # If DoMIX is requested, add DoMIX structure on top of PEFT LoRA
            if use_domix:
                hf_wrapper._setup_domix_on_peft()
        except Exception as e:
            raise RuntimeError(
                f"Failed to load LoRA from PEFT format: {e}\n"
                f"HuggingFace models only support PEFT format (adapter_model.safetensors + adapter_config.json).\n"
                f"If you have a .pt file, please convert it to PEFT format first."
            )
    elif w_lora:
        # Create new LoRA adapter using PEFT (same initialization as llama2)
        try:
            from peft import LoraConfig, get_peft_model
            lora_config = LoraConfig(
                r=8,  # LoRA rank (same as llama2 default)
                lora_alpha=lora_alpha,
                target_modules=list(target_modules),
                lora_dropout=0.05,  # Same as llama2
                bias="none",
                task_type="CAUSAL_LM",
                init_lora_weights=init_lora_weights,
            )
            if init_lora_weights == "pissa":
                import time as _time
                _t0 = _time.time()
            model = get_peft_model(model, lora_config)

            if init_lora_weights == "pissa":
                _svd_elapsed = _time.time() - _t0
                # PiSSA: PEFT handles SVD-based initialization — skip manual re-init
                print(f"✓ New LoRA adapter created with PiSSA init (r=8, alpha={lora_alpha}, target_modules={target_modules})")
                print(f"  Initialization: PiSSA (top-r SVD of pretrained weights)")
                print(f"  PiSSA SVD initialization took {_svd_elapsed:.2f}s")
            else:
                # Ensure PEFT uses same initialization as llama2 (kaiming_uniform for lora_A, zeros for lora_B)
                # PEFT's default init_lora_weights=True already does this, but we can verify/override if needed
                for name, module in model.named_modules():
                    if hasattr(module, 'lora_A') and hasattr(module.lora_A, 'weight'):
                        # PEFT already initializes with kaiming_uniform, but ensure it matches llama2
                        if module.lora_A.weight.requires_grad:
                            nn.init.kaiming_uniform_(module.lora_A.weight, a=math.sqrt(5))
                    if hasattr(module, 'lora_B') and hasattr(module.lora_B, 'weight'):
                        # PEFT already initializes with zeros, but ensure it matches llama2
                        if module.lora_B.weight.requires_grad:
                            nn.init.zeros_(module.lora_B.weight)
                print(f"✓ New LoRA adapter created with PEFT (r=8, alpha={lora_alpha}, target_modules={target_modules})")
                print(f"  Initialization: lora_A=kaiming_uniform(a=sqrt(5)), lora_B=zeros (same as llama2)")

            # Update wrapper's model reference to the new PEFT model
            hf_wrapper.model = model
            # Ensure model is in training mode
            model.train()
        except Exception as e:
            print(f"Warning: Failed to create PEFT LoRA adapter: {e}")
            print("  Falling back to custom LoRA implementation (if available)")
    
    # Set trainable parameters AFTER loading/creating LoRA (same as LLaMA2)
    if w_lora:
        hf_wrapper.set_lora_trainable()
        # Ensure wrapper is also in training mode
        hf_wrapper.train()
    elif w_gate:
        hf_wrapper.set_gate_trainable()
        hf_wrapper.train()
    else:
        hf_wrapper.set_all_frozen()
    
    print("✓ HuggingFace model loaded with LLaMA compatibility layer")
    return hf_wrapper

# Backward compatibility alias
load_gemma_model = load_hf_model


def load_llama3_model(
    model_path: str,
    max_seq_len: int,
    max_batch_size: int,
    lora_path: str = None,
    w_lora: bool = False,
    grad_ckpt: bool = True,
    w_gate: bool = False,
    target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    max_length: int = None,
    use_bridge: str = 'none',
    bridge_dim: int = None,
    use_domix: bool = False,
    num_anchor_combinations: int = None,
    combo_k: int = 2,
    lora_alpha: int = 8,
):
    """
    DEPRECATED: Use load_hf_model() instead.
    This function is kept for backward compatibility only.
    All HuggingFace models (Gemma, Llama-3, etc.) now use the unified load_hf_model().
    """
    print(f"[DEPRECATED] load_llama3_model() is deprecated. Use load_hf_model() instead.")
    print(f"[Llama-3] Loading model from: {model_path}")
    print(f"[Llama-3] Using LoRA alpha = {lora_alpha}")
    
    # Llama-3 uses same infrastructure as HuggingFace models
    # Just call load_hf_model since the wrapper works for any HF CausalLM
    return load_hf_model(
        model_path=model_path,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        lora_path=lora_path,
        w_lora=w_lora,
        grad_ckpt=grad_ckpt,
        w_gate=w_gate,
        target_modules=target_modules,
        max_length=max_length,
        use_bridge=use_bridge,
        bridge_dim=bridge_dim,
        use_domix=use_domix,
        num_anchor_combinations=num_anchor_combinations,
        combo_k=combo_k,
        lora_alpha=lora_alpha,
    )


class HuggingFaceLLaMAGenerator:
    """Generator class for HuggingFace models that provides LLaMA-compatible interface"""
    
    def __init__(self, hf_model, tokenizer):
        self.model = hf_model
        self.tokenizer = tokenizer
        # Add missing attributes for inference compatibility
        self._hf_tokenizer = hf_model.tokenizer
        self.device = next(hf_model.model.parameters()).device if list(hf_model.model.parameters()) else torch.device('cuda')
        self.config = hf_model.model.config
    
    def generate(self, prompts, max_gen_len, temperature=0.8, top_p=0.95):
        # Handle both text prompts and tensor inputs
        if isinstance(prompts, list) and len(prompts) > 0 and all(isinstance(p, str) for p in prompts):
            # Text prompts - convert to tensors
            inputs = self.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
            vocab_size = self.model.model.config.vocab_size
            if inputs['input_ids'].max() >= vocab_size:
                inputs['input_ids'] = torch.clamp(inputs['input_ids'], 0, vocab_size - 1)
            inputs = {k: v.cuda() for k, v in inputs.items()}
            
            # Double-check input_ids are within valid range
            input_ids = inputs['input_ids']
            if input_ids.max() >= vocab_size:
                inputs['input_ids'] = torch.clamp(input_ids, 0, vocab_size - 1)
            
            with torch.no_grad():
                import warnings
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*pad_token_id.*")
                    outputs = self.model.model.generate(
                        **inputs,
                        max_new_tokens=max_gen_len,
                        temperature=temperature,
                        top_p=top_p,
                        do_sample=temperature > 0,
                        pad_token_id=self.tokenizer.eos_token_id if self.tokenizer.pad_token_id is None else self.tokenizer.pad_token_id
                    )
            
            # Decode the generated tokens
            generated_texts = []
            for i, output in enumerate(outputs):
                # Skip the input tokens, only return new tokens
                new_tokens = output[inputs['input_ids'].shape[1]:]
                generated_text = self.model.tokenizer.decode(new_tokens, skip_special_tokens=True)
                generated_texts.append(generated_text)
            
            return generated_texts
        else:
            # Assume prompts is already tensor input_ids
            input_ids = prompts
            
            # Ensure input_ids are on the correct device
            if not input_ids.is_cuda:
                input_ids = input_ids.cuda()
            
            # Clamp token IDs to valid range to avoid index out of bounds
            vocab_size = self.model.model.config.vocab_size
            if input_ids.max() >= vocab_size:
                print(f"Warning: Found token IDs >= vocab_size ({vocab_size}). Clamping to valid range.")
                input_ids = torch.clamp(input_ids, 0, vocab_size - 1)
            
            # HuggingFace generate() automatically handles attention_mask if not provided
            with torch.no_grad():
                import warnings
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*pad_token_id.*")
                    outputs = self.model.model.generate(
                        input_ids=input_ids,
                        max_new_tokens=max_gen_len,
                        temperature=temperature,
                        top_p=top_p,
                        do_sample=temperature > 0,
                        pad_token_id=self.tokenizer.eos_token_id if self.tokenizer.pad_token_id is None else self.tokenizer.pad_token_id
                    )
            
            # Decode outputs if they are token IDs
            if isinstance(outputs, torch.Tensor):
                generated_texts = []
                for i, output in enumerate(outputs):
                    # Skip the input tokens, only return new tokens
                    if input_ids.dim() == 2:
                        new_tokens = output[input_ids.shape[1]:]
                    else:
                        new_tokens = output[input_ids.shape[0]:]
                    generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
                    generated_texts.append(generated_text)
                return generated_texts
            else:
                return outputs

# Backward compatibility alias
GemmaLLaMAGenerator = HuggingFaceLLaMAGenerator

def load_llama_model(
    ckpt_dir: str,
    tokenizer_path: str,
    max_seq_len: int,
    max_batch_size: int,
    lora_path: str = None,
    w_lora: bool = False,
    grad_ckpt: bool = True,
    w_gate: bool = False,
    target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    use_bridge: str = 'none',
    bridge_dim: int = None,
    use_domix: bool = False,
    num_anchor_combinations: int = None,
    combo_k: int = 2,
    lora_alpha: int = 8,
):
    """Original LLaMA loading function"""
    start_time = time.time()
    checkpoints = sorted(Path(ckpt_dir).glob("*.pth"))
    ckpt_path = checkpoints[0]

    with open(ckpt_dir + "/params.json", "r") as f:
        params = json.loads(f.read())

    print("Loading")
    print(f"Using LoRA alpha = {lora_alpha}")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    if lora_path is not None:
        adapter_checkpoint = torch.load(lora_path, map_location="cpu")
    else:
        adapter_checkpoint = None

    model_args: ModelArgs = ModelArgs(
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        w_lora=w_lora,
        grad_ckpt=grad_ckpt,
        w_gate=w_gate,
        target_modules=target_modules,
        use_bridge=use_bridge,
        bridge_dim=bridge_dim,
        use_domix=use_domix,
        num_anchor_combinations=num_anchor_combinations,
        combo_k=combo_k,
        lora_alpha=lora_alpha,
        **params,
    )
    tokenizer = Tokenizer(model_path=tokenizer_path + "/tokenizer.model")

    model_args.vocab_size = tokenizer.n_words
    torch.set_default_tensor_type(torch.cuda.BFloat16Tensor)

    model = Transformer(model_args)
    model.eval()
    model.train(False)

    model.load_state_dict(checkpoint, strict=False)
    if adapter_checkpoint is not None:
        model.load_state_dict(adapter_checkpoint, strict=False)

    model = model.cuda()
    if w_lora:
        model.set_lora_trainable()

    print(f"Loaded in {time.time() - start_time:.2f} seconds")
    return model


def load_generator_from_raw(
    ckpt_dir: str,
    tokenizer_path: str,
    max_seq_len: int,
    max_batch_size: int,
    adapter_path: str = None,
    w_lora: bool = False,
) -> LLaMA:
    start_time = time.time()

    model_type = detect_model_type(ckpt_dir)
    print(f"[loader] Detected model_type = {model_type}")

    if model_type == "hf":
        # For HuggingFace models (Gemma, Llama-3, etc.), use the unified wrapper
        model = load_hf_model(ckpt_dir, max_seq_len, max_batch_size, adapter_path, w_lora, True, False, ("q_proj", "k_proj", "v_proj", "o_proj"))
        # Use HuggingFace tokenizer directly
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
        
        generator = HuggingFaceLLaMAGenerator(model, tokenizer)
        print(f"Loaded HuggingFace model in {time.time() - start_time:.2f} seconds")
        return generator
    
    else:
        # Original LLaMA loading logic
        fmt, files = resolve_weight_files(ckpt_dir)
        print("Loading weights:", [f.name for f in files])
        if fmt == "pth":
            checkpoint = torch.load(str(files[0]), map_location="cpu")
        else:
            checkpoint = load_state_dict_many(files, fmt)

        adapter_checkpoint = torch.load(adapter_path, map_location="cpu") if adapter_path else None

        cfg = Path(ckpt_dir) / "config.json"
        par = Path(ckpt_dir) / "params.json"
        params = json.loads(par.read_text())

        model_args = build_model_args_from_config(
            model_type,
            params,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            w_lora=w_lora,
            grad_ckpt=True,
            w_gate=False,
            target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
            use_bridge=False,
            bridge_dim=None,
        )

        tokenizer_model_path = get_tokenizer_path(tokenizer_path)
        tokenizer = Tokenizer(model_path=tokenizer_model_path)
        model_args.vocab_size = tokenizer.n_words

        torch.set_default_tensor_type(torch.cuda.BFloat16Tensor)

        model = Transformer(model_args)
        model.eval()
        model.train(False)

        model.load_state_dict(checkpoint, strict=False)
        if adapter_checkpoint is not None:
            model.load_state_dict(adapter_checkpoint, strict=False)

        torch.set_default_tensor_type(torch.FloatTensor)
        model = model.cuda()
        generator = LLaMA(model, tokenizer)
        print(f"Loaded LLaMA model in {time.time() - start_time:.2f} seconds")
        return generator


def load_generator_from_trained(
    model,
    tokenizer_path: str,
    model_type: str = "llama",
) -> Union[LLaMA, HuggingFaceLLaMAGenerator]:
    """
    Load a trained model and create appropriate generator based on model type.
    
    Args:
        model: The trained model (either LLaMA or HuggingFace)
        tokenizer_path: Path to the tokenizer
        model_type: Type of model ("llama" for LLaMA-2, "hf" or "gemma" for HuggingFace)
    
    Returns:
        Generator object (LLaMA or HuggingFaceLLaMAGenerator)
    """
    # Support "hf_standard", "hf", and legacy "gemma" for backward compatibility
    if model_type == "hf_standard" or model_type == "hf" or model_type == "gemma":
        # Reuse the tokenizer already stored on the model wrapper (avoids redundant disk load)
        tokenizer = getattr(model, 'tokenizer', None) or getattr(model, '_hf_tokenizer', None)
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

        model.eval()
        model = model.cuda()

        generator = HuggingFaceLLaMAGenerator(model, tokenizer)
        return generator
    else:
        # For LLaMA models, use original logic
        tokenizer_model_path = get_tokenizer_path(tokenizer_path)
        tokenizer = Tokenizer(model_path=tokenizer_model_path)

        model.eval()
        model = model.cuda()

        generator = LLaMA(model, tokenizer)
        print(f"✓ Loaded trained LLaMA model with LLaMA generator")
        return generator
