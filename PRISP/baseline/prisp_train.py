import sys
import os
_PRISP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PRISP_ROOT, 'util'))
sys.path.insert(0, _PRISP_ROOT)

# Disable Flash Attention BEFORE any imports to avoid CUDA version conflicts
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

import argparse
import datetime
import json
import logging
import time
from pathlib import Path
from functools import partial

# Suppress "Setting pad_token_id to eos_token_id for open-end generation" during inference
logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)

import numpy as np

from utils import name2taskid

import torch
import torch.backends.cudnn as cudnn
from engine_finetuning import train_one_epoch, load_model, load_generator_from_trained
from data_util import (
    InstructionDataset,
    collate_fn,
    process_train_data_from_history,
    process_profile_test_data,
    process_test_data,
)
from bridge_utils import (
    load_n_loras_and_concat_auto,
    load_n_loras_and_concat_peft,
    load_n_loras_and_concat,
    initialize_domix_bridge_diagonal_uniform,
    set_domix_trainable,
    init_adapter_from_loras,
    set_standard_lora_trainable,
    cache_lora_weights,
    clear_lora_cache,
)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_flash_sdp(True)
from tqdm import trange, tqdm


def get_args_parser():
    parser = argparse.ArgumentParser("DoMIX Bridge Training", add_help=False)
    parser.add_argument(
        "--batch_size",
        default=16,
        type=int,
        help="Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus",
    )
    parser.add_argument("--epochs", default=5, type=int)
    parser.add_argument("--warmup_epochs", default=0, type=int)

    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)",
    )

    # Model parameters
    parser.add_argument("--model_type", default="llama", type=str, choices=["llama", "hf_standard"], help="type of model to use: 'llama' (legacy LLaMA-2) or 'hf_standard' (Gemma/LLaMA-3/Qwen/etc.)")
    parser.add_argument("--llama_model_path", default=None, type=str, help="path of llama-2 model")
    parser.add_argument("--tokenizer_path", default=None, type=str, help="path of llama-2 model tokenizer")
    parser.add_argument("--hf_model_path", default="google/gemma-2b", type=str, help="path or hub id of HF standard model (Gemma/LLaMA-3/Qwen/etc.)")
    
    parser.add_argument("--task_name", default="movie_tagging", type=str, metavar="MODEL", help="name of the task")

    parser.add_argument("--max_seq_len", type=int, default=3000, metavar="LENGTH", help="the maximum sequence length")
    
    parser.add_argument("--w_lora", type=bool, default=True, help="use lora or not")
    parser.add_argument("--lora_alpha", type=int, default=8, help="lora alpha parameter for scaling")

    # Base LoRA merge options
    parser.add_argument("--merge_base_lora", default=False, action='store_true', help="merge base LoRA checkpoint into model before bridge training")
    parser.add_argument("--base_lora_ckpt", type=str, default=None, help="path to base LoRA checkpoint to merge (directory for PEFT format, or .pt file path)")

    # LoRA checkpoint paths and splits
    parser.add_argument('--num_splits', type=int, default=2, help='number of LoRA splits to combine (2 = combine 2 LoRAs, 3 = combine 3 LoRAs, etc.)')
    parser.add_argument("--lora_ckpt_dir", type=str, default=None, help="directory containing LoRA checkpoints (auto-set based on task_name if not provided)")
    
    # DoMIX bridge training options
    parser.add_argument("--train_bridge_only", default=False, action='store_true', help="train only bridge matrix, freeze lora_Bs_cat")

    # Optimizer parameters
    parser.add_argument("--weight_decay", type=float, default=0.01, help="weight decay")

    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate (absolute lr)")
    parser.add_argument("--clip", type=float, default=0.3, help="gradient clipping")

    parser.add_argument(
        "--min_lr", type=float, default=0.0, metavar="LR", help="lower lr bound for cyclic schedulers that hit 0"
    )

    # Dataset parameters
    parser.add_argument("--output_dir", default="./output/domix_bridge", help="path where to save, empty for no saving")

    parser.add_argument("--log_dir", default="./output", help="path where to tensorboard log")
    parser.add_argument("--device", default="cuda", help="device to use for training / testing")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--grad_ckpt", type=bool, default=True, help="whether to user gradient checkpoint, recommend TRUE!!")

    parser.add_argument(
        "--pin_mem",
        action="store_true",
        help="Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.",
    )

    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)

    # generation hyperparameters
    parser.add_argument("--top_p", type=float, default=0.9, help="top_p")
    parser.add_argument("--temperature", type=float, default=0.1, help="temperature")
    parser.add_argument("--max_gen_len", type=int, default=10, help="top_p")

    parser.add_argument("--k_list", type=list, default=[1], help="top_p")
    parser.add_argument("--recent_k", type=int, default=50, help="number of recent items from user profile to use for training")
    parser.add_argument(
        "--oppu",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="If true, use only recent_k items without history for training (OPPU-only).",
    )
    parser.add_argument('--infer', default=False, action=argparse.BooleanOptionalAction, help='skip training and run inference only')

    # Bridge initialization options
    parser.add_argument(
        "--bridge_init_scale",
        type=str,
        default="num_splits",
        choices=["num_splits", "num_splits_x_rank"],
        help=(
            "How to compute the bridge diagonal init value:\n"
            "  - num_splits: 1 / num_splits (default)\n"
            "  - num_splits_x_rank: 1 / (num_splits * rank)"
        ),
    )

    # Ablation options
    parser.add_argument(
        "--ablation_mode",
        type=str,
        default="none",
        choices=["none", "lora_B", "lora_AB", "pissa", "lora_ga"],
        help=(
            "Ablation setting:\n"
            "  - none: default DoMIX bridge training (domix_bridge_matrix + lora_Bs_cat, A frozen)\n"
            "  - lora_B: standard LoRA-style training, only B-side trainable, A frozen, no DoMIX\n"
            "  - lora_AB: standard LoRA-style training, A and B both trainable, no DoMIX\n"
            "  - pissa: PiSSA (Principal Singular values and Singular vectors Adaptation) — "
            "LoRA A/B initialized from top-r SVD of pretrained weights, both trainable, no DoMIX\n"
            "  - lora_ga: LoRA-GA (arXiv:2407.05000) — per-user gradient SVD init: "
            "A=V[1:r]^T·ζ, B=U[r+1:2r]·ζ, η=α/√r, W reparameterized to W0-η·B·A, both trainable, no DoMIX"
        ),
    )

    return parser

 

# NOTE: Legacy helper functions (`_legacy_*`) were removed.
# The actively used implementations live in `data_util.py` and `bridge_utils.py`.

def main(args):
    torch.set_default_device('cuda')

    print("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))

    # Load user profile text map (used for training prompts and profile inference)
    with open(f'./data/{args.task_name}/profile-id2text.json', 'r') as f:
        all_profile = json.load(f)

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True
    

    # Check if all LoRA checkpoint files exist (skip if empty - for ablation mode with new LoRA init)
    if args.lora_ckpt_paths:
        print("\n" + "="*80)
        print("CHECKING LORA CHECKPOINTS")
        print("="*80)
        missing_checkpoints = []
        for i, lora_path in enumerate(args.lora_ckpt_paths):
            if os.path.exists(lora_path):
                print(f"✓ Found LoRA {i}: {lora_path}")
            else:
                print(f"✗ Missing LoRA {i}: {lora_path}")
                missing_checkpoints.append(lora_path)
        
        if missing_checkpoints:
            print("\n" + "="*80)
            print("ERROR: Missing LoRA checkpoint files!")
            print("="*80)
            print(f"Expected {args.num_splits} LoRA checkpoints in: {args.lora_ckpt_dir}")
            print(f"Missing {len(missing_checkpoints)} checkpoint(s):")
            for path in missing_checkpoints:
                print(f"  - {path}")
            print("\nPlease run split LoRA training first with the same --num_splits argument:")
            print(f"  python task_split_lora_train.py --task_name {args.task_name} --num_splits {args.num_splits}")
            return
        print("="*80 + "\n")
    else:
        print("\n" + "="*80)
        print("NO LORA CHECKPOINTS PROVIDED")
        print("="*80)
        print("ℹ️  Will initialize new LoRA adapter for each user (ablation mode)")
        print("="*80 + "\n")
    
    with open(args.train_data_path, 'r') as f:
        train_user_data = json.load(f)
    
    # Decide whether we are running standard LoRA ablation or full DoMIX
    is_ablation = args.ablation_mode in ["lora_B", "lora_AB", "pissa", "lora_ga"]
    
    if is_ablation:
        print("\n" + "="*80)
        print(f"LOADING BASE MODEL FOR STANDARD LoRA ABLATION (mode={args.ablation_mode})")
        print("="*80)
        
        # For ablation: do NOT use DoMIX; load model WITHOUT LoRA first, then load LoRA with shape checking
        # This avoids PEFT's automatic loading which fails on shape mismatch
        
        if args.model_type == "hf_standard":
            model = load_model(
                ckpt_dir=args.hf_model_path,
                tokenizer_path=args.hf_model_path,
                max_seq_len=args.max_seq_len,
                max_batch_size=args.batch_size,
                lora_path=None,  # Don't load LoRA here - will load manually with shape checking
                w_lora=args.w_lora,
                grad_ckpt=args.grad_ckpt,
                # In ablation, we want to match the common Q/V-only LoRA adapters used in this repo.
                # Passing target_modules here ensures PEFT does NOT create K/O LoRA params that would
                # otherwise become trainable in lora_B/lora_AB modes.
                target_modules=("q_proj", "v_proj"),
                init_lora_weights="pissa" if args.ablation_mode == "pissa" else True,  # lora_ga uses standard init then overwrites
                lora_alpha=args.lora_alpha,
                use_domix=False,  # no DoMIX
            )
        else:
            model = load_model(
                ckpt_dir=args.llama_model_path,
                tokenizer_path=args.tokenizer_path,
                max_seq_len=args.max_seq_len,
                max_batch_size=args.batch_size,
                lora_path=None,  # Don't load LoRA here - will load manually with shape checking
                w_lora=args.w_lora,
                grad_ckpt=args.grad_ckpt,
                # Keep ablation consistent across model types: Q/V-only LoRA.
                target_modules=("q_proj", "v_proj"),
                lora_alpha=args.lora_alpha,
                use_domix=False,  # no DoMIX
            )
        
        model.to(device)
        
        # Merge base LoRA if requested (before loading other LoRAs)
        if args.merge_base_lora and args.base_lora_ckpt:
            print("\n" + "="*80)
            print("MERGING BASE LoRA INTO MODEL")
            print("="*80)
            print(f"Base LoRA path: {args.base_lora_ckpt}")
            
            # Load base LoRA using PEFT or standard format
            if args.model_type == "hf_standard":
                # For HF models, load base LoRA using PEFT
                from peft import PeftModel
                model_ref = model.model if hasattr(model, 'model') else model
                
                # Load base LoRA as PEFT adapter
                base_lora_path = args.base_lora_ckpt
                # Handle .pt file path by checking parent directory
                base_lora_path_obj = Path(base_lora_path)
                if base_lora_path_obj.suffix == '.pt':
                    # Check if parent directory has PEFT format files
                    parent_dir = base_lora_path_obj.parent
                    if (parent_dir / "adapter_config.json").exists() and (parent_dir / "adapter_model.safetensors").exists():
                        base_lora_path = str(parent_dir)
                        print(f"✓ Detected .pt file path, using PEFT directory: {base_lora_path}")
                
                # (1) If we have an existing PEFT adapter (e.g. empty adapter from lora_path=None), unload it first to get pure base.
                if isinstance(model_ref, PeftModel):
                    print("⚠️  Model already has PEFT adapter. Unloading existing (empty) adapter to get base model...")
                    model_ref = model_ref.merge_and_unload()  # Unload empty adapter → pure base; capture returned base model
                    if hasattr(model, 'model'):
                        model.model = model_ref
                    else:
                        model = model_ref
                    model_ref = model.model if hasattr(model, 'model') else model

                # (2) Load base LoRA as new PEFT adapter and merge it into base (this is the actual "base LoRA merge").
                model_ref.to(device)
                model_ref = PeftModel.from_pretrained(model_ref, base_lora_path)
                model_ref.to(device)
                if hasattr(model, 'model'):
                    model.model = model_ref
                else:
                    model = model_ref

                model_ref = model_ref.merge_and_unload()  # Merge base LoRA into base → capture returned merged base model
                if hasattr(model, 'model'):
                    model.model = model_ref
                else:
                    model = model_ref
                # Ensure model is on correct device after merge
                model.to(device)
                print(f"✓ Base LoRA merged into model (model is now base model)")
            else:
                # For LLaMA-2 models, use standard loading
                print("⚠️  Base LoRA merging for LLaMA-2 models not yet implemented in ablation mode")
        
        # Load and merge LoRAs with shape checking (handles shape mismatches gracefully)
        if args.lora_ckpt_paths:
            model = init_adapter_from_loras(model, args.lora_ckpt_paths, device, average=True)
        else:
            # No LoRA checkpoints provided - will initialize new LoRA adapter for each user
            print("ℹ️  No LoRA checkpoints provided - will initialize new LoRA adapter for each user")
            # Store base model for later use (each user will get a new LoRA on top)
            # After merge_base_lora (if used), model should already be base model (not PeftModel)
            model_ref = model.model if hasattr(model, 'model') else model
            from peft import PeftModel
            # If still PeftModel (merge_base_lora not used), get base model
            if isinstance(model_ref, PeftModel):
                base_model_for_lora = model_ref.get_base_model()
            else:
                # Already base model (after merge_base_lora)
                base_model_for_lora = model_ref
            # Ensure base model is on correct device
            base_model_for_lora.to(device)
            model._base_model_for_new_lora = base_model_for_lora

        # Cache PiSSA-initialized LoRA weights so we don't recompute SVD for every user
        if args.ablation_mode == "pissa":
            from peft import PeftModel as _PeftModel
            _peft_ref = model.model if hasattr(model, 'model') else model
            if isinstance(_peft_ref, _PeftModel):
                model._pissa_lora_state_dict = {
                    k: v.clone() for k, v in _peft_ref.state_dict().items()
                    if "lora_" in k
                }
                print(f"✓ Cached PiSSA LoRA weights ({len(model._pissa_lora_state_dict)} tensors) for per-user reuse")

        # Set LoRA trainability for ablation (PiSSA/LoRA-GA train both A and B, same as lora_AB)
        trainable_mode = "lora_AB" if args.ablation_mode in ["pissa", "lora_ga"] else args.ablation_mode
        trainable_params = set_standard_lora_trainable(model, trainable_mode)
    else:
        # Full DoMIX path (original behavior)
        print("\n" + "="*80)
        print("LOADING BASE MODEL WITH DOMIX STRUCTURE")
        print("="*80)
        
        # Determine bridge diagonal value based on bridge_init_scale
        if args.bridge_init_scale == "num_splits_x_rank":
            lora_rank = 8  # LoRA rank used throughout the codebase
            bridge_diagonal_value = 1.0 / max(1, args.num_splits * lora_rank)
        else:
            bridge_diagonal_value = 1.0 / max(1, args.num_splits)
        
        if args.model_type == "hf_standard":
            # When merge_base_lora: load base only, then merge base LoRA, then load lora_ckpt_dir (first LoRA) on top.
            # Otherwise: load first LoRA and add DoMIX structure.
            first_lora_path = args.lora_ckpt_paths[0] if args.lora_ckpt_paths else None
            load_lora_path = None if (args.merge_base_lora and args.base_lora_ckpt) else first_lora_path

            model = load_model(
                ckpt_dir=args.hf_model_path,
                tokenizer_path=args.hf_model_path,
                max_seq_len=args.max_seq_len,
                max_batch_size=args.batch_size,
                lora_path=load_lora_path,  # None when merge_base_lora (base + empty LoRA), else first LoRA
                w_lora=args.w_lora,
                grad_ckpt=args.grad_ckpt,
                lora_alpha=args.lora_alpha,
                use_domix=True,  # This will trigger _setup_domix_on_peft() after PEFT LoRA is loaded
                num_anchor_combinations=1,  # We have 1 combination of n LoRAs
                combo_k=args.num_splits,  # We have num_splits LoRAs total
            )
            
            model.to(device)
            if load_lora_path:
                print(f"\n✓ Loaded base model with PEFT LoRA and DoMIX structure (combo_k={args.num_splits})")
            else:
                print(f"\n✓ Loaded base model with empty LoRA and DoMIX structure (combo_k={args.num_splits})")

            # Merge base LoRA if requested: merge empty LoRA → base, load base_lora and merge, then load lora_ckpt_dir and set up DoMIX
            if args.merge_base_lora and args.base_lora_ckpt:
                print("\n" + "="*80)
                print("MERGING BASE LoRA INTO MODEL")
                print("="*80)
                print(f"Base LoRA path: {args.base_lora_ckpt}")

                from peft import PeftModel
                model_ref = model.model if hasattr(model, 'model') else model

                # Merge current adapter (empty LoRA from load_model(lora_path=None)) to get base
                if isinstance(model_ref, PeftModel):
                    model.merge_lora_parameters(ratio=1.0)
                    model_ref = model.model if hasattr(model, 'model') else model

                # Handle .pt file path for base LoRA
                base_lora_path = args.base_lora_ckpt
                base_lora_path_obj = Path(base_lora_path)
                if base_lora_path_obj.suffix == '.pt':
                    parent_dir = base_lora_path_obj.parent
                    if (parent_dir / "adapter_config.json").exists() and (parent_dir / "adapter_model.safetensors").exists():
                        base_lora_path = str(parent_dir)
                        print(f"✓ Detected .pt file path, using PEFT directory: {base_lora_path}")

                # Load base LoRA and merge into base
                model_ref = PeftModel.from_pretrained(model_ref, base_lora_path)
                if hasattr(model, 'model'):
                    model.model = model_ref
                else:
                    model = model_ref
                model.merge_lora_parameters(ratio=1.0)
                print(f"✓ Base LoRA merged into model")
                model_ref = model.model if hasattr(model, 'model') else model

                # Load lora_ckpt_dir (first LoRA) on merged model and set up DoMIX
                if first_lora_path:
                    first_lora_path_obj = Path(first_lora_path)
                    if first_lora_path_obj.suffix == '.pt':
                        parent_dir = first_lora_path_obj.parent
                        if (parent_dir / "adapter_config.json").exists() and (parent_dir / "adapter_model.safetensors").exists():
                            first_lora_path = str(parent_dir)
                    model_ref = PeftModel.from_pretrained(model_ref, first_lora_path)
                    if hasattr(model, 'model'):
                        model.model = model_ref
                    else:
                        model = model_ref
                    model._setup_domix_on_peft()
                    print("✓ First LoRA (lora_ckpt_dir) loaded on merged base and DoMIX structure set up")
            
            # Load remaining LoRAs into DoMIX structure (if num_splits > 1)
            if len(args.lora_ckpt_paths) > 1:
                model = load_n_loras_and_concat_peft(model, args.lora_ckpt_paths, device, verify_values=True)
            else:
                print("✓ Using single LoRA (no concatenation needed)")
        else:
            # Legacy LLaMA-2: use original method
            model = load_model(
                ckpt_dir=args.llama_model_path,
                tokenizer_path=args.tokenizer_path,
                max_seq_len=args.max_seq_len,
                max_batch_size=args.batch_size,
                lora_path=None,
                w_lora=args.w_lora,
                grad_ckpt=args.grad_ckpt,
                lora_alpha=args.lora_alpha,
                use_domix=True,
                num_anchor_combinations=1,  # We have 1 combination of n LoRAs
                combo_k=args.num_splits,  # We have num_splits LoRAs total
            )
            
            model.to(device)
            print(f"\n✓ Loaded base model with DoMIX structure (combo_k={args.num_splits})")
            
            # Load and concatenate the n LoRAs (with verification enabled)
            model = load_n_loras_and_concat(model, args.lora_ckpt_paths, device, verify_values=True)
        
        # Initialize DoMIX bridge as diagonal uniform
        model = initialize_domix_bridge_diagonal_uniform(model, device, bridge_diagonal_value)
        
        # Set trainability: based on train_bridge_only flag
        trainable_params = set_domix_trainable(model, args)
    
    model.print_trainable_params()

    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)

    out_dir = args.output_dir
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    # Create output subdirectory for inference results
    output_subdir = os.path.join(out_dir, 'output')
    Path(output_subdir).mkdir(parents=True, exist_ok=True)

    if not args.infer:
        # Train with target user history - per user personalization
        print("\n" + "="*80)
        print("TRAINING DOMIX BRIDGE WITH TARGET USER HISTORY (PER-USER PERSONALIZATION)")
        print("="*80)
        
        for user_idx, user in tqdm(enumerate(train_user_data), total=len(train_user_data), desc="Training per-user"):
            print(f"\n{'='*80}")
            print(f"Training for User {user['user_id']} ({user_idx+1}/{len(train_user_data)})")
            print(f"{'='*80}")
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Reset LoRA parameters for each user
            if is_ablation:
                # For ablation: reload LoRAs and set trainability
                if args.lora_ckpt_paths:
                    # Reload checkpoint weights directly into the existing PeftModel adapter.
                    # Do NOT strip the PeftModel wrapper — init_adapter_from_loras overwrites
                    # lora_A/lora_B tensors in-place via load_state_dict(strict=False), which
                    # is sufficient to reset each user's starting point to the checkpoint weights.
                    # Stripping the wrapper would remove all LoRA params from the model, causing
                    # init_adapter_from_loras to find no matching keys → empty optimizer → crash.
                    model = init_adapter_from_loras(model, args.lora_ckpt_paths, device, average=True)
                else:
                    # No LoRA checkpoints: initialize new LoRA adapter for each user
                    # Each user gets a fresh LoRA adapter on top of the base model (with base LoRA merged if --merge_base_lora was used)
                    from peft import LoraConfig, get_peft_model, PeftModel
                    
                    # Get base model (stored after merge_base_lora, or from current model)
                    # This ensures each user starts from the same base model (with base LoRA merged)
                    if hasattr(model, '_base_model_for_new_lora'):
                        base_model = model._base_model_for_new_lora
                    else:
                        # Fallback: get base model from current model
                        model_ref = model.model if hasattr(model, 'model') else model
                        if isinstance(model_ref, PeftModel):
                            base_model = model_ref.get_base_model()
                        else:
                            base_model = model_ref
                    
                    # Ensure we have the actual base model (not PEFT wrapper)
                    if isinstance(base_model, PeftModel):
                        base_model = base_model.get_base_model()
                    
                    # Ensure base model is on correct device before creating new LoRA
                    base_model.to(device)
                    
                    # Create new LoRA adapter for this user
                    # For PiSSA: reuse cached SVD weights instead of recomputing
                    use_cached_pissa = (args.ablation_mode == "pissa" and hasattr(model, '_pissa_lora_state_dict'))
                    lora_config = LoraConfig(
                        r=8,
                        lora_alpha=args.lora_alpha,
                        target_modules=["q_proj", "v_proj"],
                        lora_dropout=0.05,
                        bias="none",
                        task_type="CAUSAL_LM",
                        init_lora_weights=True,  # Standard init; PiSSA/LoRA-GA weights loaded below
                    )
                    peft_model = get_peft_model(base_model, lora_config)
                    if use_cached_pissa:
                        peft_model.load_state_dict(model._pissa_lora_state_dict, strict=False)
                        print(f"  Loaded cached PiSSA LoRA weights (SVD computed once at startup)")
                    elif args.ablation_mode == "lora_ga":
                        # LoRA-GA: per-user gradient-based SVD initialization
                        # Each user gets LoRA A initialized from SVD of gradients on their own data
                        import time as _time
                        from peft.tuners.lora.layer import Linear as _LoraLinear
                        _t0 = _time.time()

                        # Build calibration batch from this user's data
                        _calib_data = process_train_data_from_history([user], args, all_profile, args.recent_k)
                        _tok_path = args.hf_model_path if args.model_type == "hf_standard" else args.tokenizer_path
                        _calib_dataset = InstructionDataset(
                            data_list=_calib_data, tokenizer_path=_tok_path,
                            max_tokens=args.max_seq_len, model_type=args.model_type,
                        )
                        _calib_loader = torch.utils.data.DataLoader(
                            _calib_dataset,
                            batch_size=min(args.batch_size, len(_calib_dataset)),
                            collate_fn=partial(collate_fn, max_length=args.max_seq_len, model_type=args.model_type),
                        )

                        # Enable gradients for base weights of LoRA target modules
                        _base_weights = {}
                        for _name, _module in peft_model.named_modules():
                            if isinstance(_module, _LoraLinear):
                                _base = _module.get_base_layer()
                                _base.weight.requires_grad_(True)
                                _base_weights[_name] = _base.weight

                        # Forward + backward on one calibration batch
                        _t_grad = _time.time()
                        peft_model.train()
                        peft_model.zero_grad()
                        for _examples, _labels, _mask in _calib_loader:
                            _examples = _examples.to(device)
                            _labels = _labels.to(device)
                            _mask = _mask.to(device)
                            _outputs = peft_model(input_ids=_examples, attention_mask=_mask, labels=_labels)
                            _calib_loss = _outputs.loss.item()
                            _outputs.loss.backward()
                            print(f"  LoRA-GA calibration loss (base model): {_calib_loss:.4f}")
                            break  # one batch is sufficient
                        _t_grad_elapsed = _time.time() - _t_grad

                        # SVD of base weight gradients → initialize LoRA A and B
                        # LoRA-GA (arXiv:2407.05000) Algorithm 1:
                        #   G = U S V^T
                        #   ζ = ⁴√(d_out) / √γ   (stability scaling, γ = lora_alpha)
                        #   A ← V[1:r]^T · ζ      (top-r right singular vectors)
                        #   B ← U[r+1:2r] · ζ     (next-r left singular vectors)
                        #   η = α / √r             (LoRA-GA scaling, not α/r)
                        #   W ← W - η·B·A          (preserve pretrained output)
                        import math
                        _gamma = float(args.lora_alpha)
                        _r_val = lora_config.r
                        _eta = _gamma / math.sqrt(_r_val)  # LoRA-GA scaling: α / √r
                        _t_svd = _time.time()
                        _n_init = 0
                        _base_weight_backups = {}  # Save original base weights for restoration after training
                        for _name, _module in peft_model.named_modules():
                            if isinstance(_module, _LoraLinear) and _name in _base_weights:
                                _grad = _base_weights[_name].grad
                                if _grad is None:
                                    continue
                                G = _grad.data.float()
                                _U, _S, _Vh = torch.linalg.svd(G, full_matrices=False)

                                _adapter = _module.active_adapter
                                if isinstance(_adapter, list):
                                    _adapter = _adapter[0]

                                _lora_A_w = _module.lora_A[_adapter].weight  # (r, d_in)
                                _lora_B_w = _module.lora_B[_adapter].weight  # (d_out, r)
                                _r = _lora_A_w.shape[0]
                                _d_out = _lora_B_w.shape[0]

                                # LoRA-GA scaling: ζ = ⁴√(d_out) / √γ
                                _zeta = (_d_out ** 0.25) / math.sqrt(_gamma)

                                # A = V[1:r]^T · ζ    (top-r right singular vectors, scaled)
                                _lora_A_w.data = (_Vh[:_r, :] * _zeta).contiguous().to(_lora_A_w.dtype)
                                # B = U[r+1:2r] · ζ   (next-r left singular vectors, scaled)
                                _lora_B_w.data = (_U[:, _r:2*_r] * _zeta).contiguous().to(_lora_B_w.dtype)

                                # Override PEFT scaling: α/√r instead of α/r
                                _module.scaling[_adapter] = _eta

                                # Base weight reparameterization: W = W0 - η·B·A
                                # So initial forward (W + η·BA)x = W0·x (preserves pretrained output)
                                _base = _module.get_base_layer()
                                _base_weight_backups[_name] = _base.weight.data.clone()
                                _BA = _lora_B_w.data.float() @ _lora_A_w.data.float()
                                _base.weight.data -= (_eta * _BA).to(_base.weight.dtype)

                                _n_init += 1
                        _t_svd_elapsed = _time.time() - _t_svd

                        # Store backups and config on model for save-time conversion
                        peft_model._lora_ga_base_weight_backups = _base_weight_backups
                        peft_model._lora_ga_r = _r_val
                        peft_model._lora_ga_eta = _eta

                        # Restore: disable gradients for base weights
                        for _w in _base_weights.values():
                            _w.requires_grad_(False)
                        peft_model.zero_grad()

                        print(f"  LoRA-GA: initialized {_n_init} modules, η={_eta:.4f} (total={_time.time() - _t0:.2f}s, data={_t_grad - _t0:.2f}s, grad={_t_grad_elapsed:.2f}s, svd={_t_svd_elapsed:.2f}s)")

                        # Verify: first forward after reparameterization should match base model
                        peft_model.eval()
                        with torch.no_grad():
                            for _v_ex, _v_lb, _v_mk in _calib_loader:
                                _v_out = peft_model(input_ids=_v_ex.to(device), attention_mask=_v_mk.to(device), labels=_v_lb.to(device))
                                print(f"  LoRA-GA verify: post-init loss={_v_out.loss.item():.4f} (should match base model loss)")
                                break
                        peft_model.train()

                        del _calib_data, _calib_dataset, _calib_loader, _base_weights

                    # Update model reference (explicitly delete old adapter to free memory)
                    if hasattr(model, 'model'):
                        old_peft_model = model.model
                        model.model = peft_model
                        del old_peft_model
                    else:
                        model = peft_model
                    model.to(device)

                    print(f"✓ Initialized new LoRA adapter for user {user['user_id']} (on base model with base LoRA merged)")
                
                # PiSSA/LoRA-GA train both A and B, same as lora_AB
                trainable_mode = "lora_AB" if args.ablation_mode in ["pissa", "lora_ga"] else args.ablation_mode
                trainable_params = set_standard_lora_trainable(model, trainable_mode)
            else:
                # For DoMIX: reload LoRAs, initialize bridge, and set trainability
                model = load_n_loras_and_concat_auto(model, args.lora_ckpt_paths, device, args.model_type)
                model = initialize_domix_bridge_diagonal_uniform(model, device, bridge_diagonal_value)
                trainable_params = set_domix_trainable(model, args)
            
            # following timm: set wd as 0 for bias and norm layers
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr, betas=(0.9,0.95), weight_decay=args.weight_decay)


            print(f"\nStart training for {args.epochs} epochs")
            start_time = time.time()

            # Process training data and build dataset once per user (reused across epochs)
            data_list = process_train_data_from_history([user], args, all_profile, args.recent_k)

            if args.model_type == "hf_standard":
                tokenizer_for_dataset = args.hf_model_path
            else:
                tokenizer_for_dataset = args.tokenizer_path

            dataset_train = InstructionDataset(
                data_list=data_list, tokenizer_path=tokenizer_for_dataset, max_tokens=args.max_seq_len, model_type=args.model_type
            )

            log_writer = None

            for epoch in trange(args.epochs, desc=f"Epoch"):
                # Only reshuffle each epoch
                indices = torch.randperm(len(dataset_train)).cpu().numpy()
                sampler = torch.utils.data.SubsetRandomSampler(indices)

                data_loader_train = torch.utils.data.DataLoader(
                    dataset_train,
                    sampler=sampler,
                    batch_size=args.batch_size,
                    drop_last=False,
                    collate_fn=partial(collate_fn, max_length=args.max_seq_len, model_type=args.model_type),
                )

                train_stats = train_one_epoch(
                    model, data_loader_train, optimizer, device, epoch, None, log_writer=log_writer, args=args
                )

                # Clean up epoch-level objects to free memory
                del sampler, data_loader_train
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                log_stats = {
                    **{f"train_{k}": v for k, v in train_stats.items()},
                    "epoch": epoch,
                    "user_id": user['user_id'],
                }
                
                # training loss를 더 명확한 이름으로 추가
                if 'closs' in train_stats:
                    log_stats['training_loss'] = train_stats['closs']
                    log_stats['learning_rate'] = train_stats.get('lr', 0.0)

                # Save user-specific log
                if args.output_dir:
                    user_log_dir = os.path.join(out_dir, f"user_{user['user_id']}")
                    Path(user_log_dir).mkdir(parents=True, exist_ok=True)
                    
                    if log_writer is not None:
                        log_writer.flush()
                    with open(os.path.join(user_log_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                        f.write(json.dumps(log_stats) + "\n")

            # LoRA-GA: save init weights alongside adapter so inference can
            # re-apply the base weight reparameterization exactly.
            # Training: W_eff = (W0 - η·B_init·A_init) + η·B_trained·A_trained
            # At inference we need to:
            #   1. Load base W0
            #   2. Apply reparameterization: W = W0 - η·B_init·A_init (from saved init file)
            #   3. Load trained adapter with η scaling
            #   4. Forward: (W0 - η·B_init·A_init) + η·B_trained·A_trained ← exact match
            if args.ablation_mode == "lora_ga":
                _peft_ref = model.model if hasattr(model, 'model') else model
                if hasattr(_peft_ref, '_lora_ga_base_weight_backups'):
                    from peft.tuners.lora.layer import Linear as _LoraLinear
                    _eta = _peft_ref._lora_ga_eta
                    _r_val = _peft_ref._lora_ga_r
                    # Collect init A,B weights for saving
                    _init_state = {}
                    for _name, _module in _peft_ref.named_modules():
                        if isinstance(_module, _LoraLinear) and _name in _peft_ref._lora_ga_base_weight_backups:
                            _adapter = _module.active_adapter
                            if isinstance(_adapter, list):
                                _adapter = _adapter[0]
                            # Compute B_init·A_init from backup: W0 - W_reparam = η·B_init·A_init
                            _W0 = _peft_ref._lora_ga_base_weight_backups[_name]
                            _W_reparam = _module.get_base_layer().weight.data
                            _init_state[_name] = (_W0.float() - _W_reparam.float()) / _eta  # B_init @ A_init
                    # Store init info to save alongside checkpoint
                    _peft_ref._lora_ga_save_info = {
                        "eta": _eta,
                        "r": _r_val,
                        "init_BA": _init_state,  # {module_name: B_init @ A_init tensor}
                    }

            # Save per-user checkpoint
            # For HuggingFace standard models, use PEFT format (adapter_model.safetensors, adapter_config.json)
            # For legacy LLaMA-2 models, use .pt format (backward compatibility)
            user_checkpoint_dir = os.path.join(out_dir, f"user_{user['user_id']}")
            Path(user_checkpoint_dir).mkdir(parents=True, exist_ok=True)

            if args.model_type == "hf_standard":
                # Use HuggingFace PEFT standard save_pretrained method
                model.save_pretrained(user_checkpoint_dir)
                # LoRA-GA: save init info for base weight reparameterization at inference
                _peft_ref = model.model if hasattr(model, 'model') else model
                if hasattr(_peft_ref, '_lora_ga_save_info'):
                    _ga_save_path = os.path.join(user_checkpoint_dir, 'lora_ga_init.pt')
                    torch.save(_peft_ref._lora_ga_save_info, _ga_save_path)
                    del _peft_ref._lora_ga_save_info
                    print(f"\n✓ Saved LoRA-GA checkpoint (PEFT adapter + init reparameterization) to: {user_checkpoint_dir}")
                else:
                    print(f"\n✓ Saved DoMIX bridge checkpoint (PEFT format) to: {user_checkpoint_dir}")
                if args.train_bridge_only:
                    print("  → Includes: domix_bridge_matrix only (in adapter_model.safetensors)")
                elif args.ablation_mode == "lora_ga":
                    print("  → Includes: adapter_model.safetensors + lora_ga_init.pt")
                else:
                    print("  → Includes: domix_bridge_matrix, lora_Bs_cat (in adapter_model.safetensors)")
            else:
                # Legacy LLaMA-2: save as .pt file
                checkpoint_path = os.path.join(user_checkpoint_dir, 'domix_bridge_ckpt.pt')
                torch.save(model.lora_state_dict(), checkpoint_path)
                print(f"\n✓ Saved DoMIX bridge checkpoint to: {checkpoint_path}")
                if args.train_bridge_only:
                    print("  → Includes: domix_bridge_matrix only")
                else:
                    print("  → Includes: domix_bridge_matrix, lora_Bs_cat")

            total_time = time.time() - start_time
            total_time_str = str(datetime.timedelta(seconds=int(total_time)))
            print(f"Training time for user {user['user_id']}: {total_time_str}")

            # LoRA-GA: restore original W0 for the next user (pre-save block merged into base)
            if args.ablation_mode == "lora_ga":
                _peft_ref = model.model if hasattr(model, 'model') else model
                if hasattr(_peft_ref, '_lora_ga_base_weight_backups'):
                    from peft.tuners.lora.layer import Linear as _LoraLinear
                    for _name, _module in _peft_ref.named_modules():
                        if isinstance(_module, _LoraLinear) and _name in _peft_ref._lora_ga_base_weight_backups:
                            _base = _module.get_base_layer()
                            _base.weight.data = _peft_ref._lora_ga_base_weight_backups[_name]
                    del _peft_ref._lora_ga_base_weight_backups
                    if hasattr(_peft_ref, '_lora_ga_r'):
                        del _peft_ref._lora_ga_r
                    if hasattr(_peft_ref, '_lora_ga_eta'):
                        del _peft_ref._lora_ga_eta
                    print(f"  LoRA-GA: restored original base weights for next user")

            # Clean up user-level objects to prevent memory accumulation
            del optimizer, data_list, dataset_train
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Prepare test data
    with open(args.test_data_path, 'r') as f:
        test_data = json.load(f)
    
    # Inference stage - per user
    print("\n" + "="*80)
    print("STARTING INFERENCE (PER-USER)")
    print("="*80 + "\n")
    
    # Check if this is a HuggingFace standard model or legacy LLaMA model
    is_hf_standard = hasattr(model, 'config') and hasattr(model.config, 'model_type')
    
    # Group test data by user_id
    test_users_dict = {}
    for test_user in test_data:
        user_id = test_user['user_id']
        if user_id not in test_users_dict:
            test_users_dict[user_id] = []
        test_users_dict[user_id].append(test_user)
    
    print(f"Found {len(test_users_dict)} test users")

    # Cache LoRA weights in memory to avoid repeated disk I/O per user
    if args.lora_ckpt_paths:
        cache_lora_weights(args.lora_ckpt_paths, device)

    # Process each test user separately
    name_list = ['NP'] + args.k_list
    pred_all_per_setting = [[] for _ in range(len(name_list))]
    pred_all_profile_per_setting = [[] for _ in range(len(name_list))]

    for user_id, test_user_list in tqdm(test_users_dict.items(), desc="Processing test users"):
        print(f"\n{'='*80}")
        print(f"Inference for User {user_id}")
        print(f"{'='*80}")
        
        # Load this user's checkpoint
        # Support both PEFT format (directory with adapter_model.safetensors) and .pt format
        user_checkpoint_dir = os.path.join(out_dir, f"user_{user_id}")
        user_checkpoint_path_pt = os.path.join(user_checkpoint_dir, 'domix_bridge_ckpt.pt')
        user_checkpoint_path_peft = os.path.join(user_checkpoint_dir, 'adapter_model.safetensors')
        
        checkpoint_exists = False
        if is_ablation:
            # Ablation mode: load standard LoRA checkpoint (no DoMIX)
            if args.model_type == "hf_standard":
                if os.path.exists(user_checkpoint_path_peft):
                    checkpoint_exists = True
                    try:
                        from peft import PeftModel
                        model_ref = model.model if hasattr(model, 'model') else model
                        # Get base model
                        if isinstance(model_ref, PeftModel):
                            base_model = model_ref.get_base_model()
                        else:
                            base_model = model_ref
                        
                        # Load trained PEFT adapter
                        model_ref = PeftModel.from_pretrained(base_model, user_checkpoint_dir)

                        # LoRA-GA: re-apply base weight reparameterization
                        _ga_init_path = os.path.join(user_checkpoint_dir, 'lora_ga_init.pt')
                        if args.ablation_mode == "lora_ga" and os.path.exists(_ga_init_path):
                            from peft.tuners.lora.layer import Linear as _LoraLinear
                            _ga_info = torch.load(_ga_init_path, map_location=device)
                            _eta = _ga_info["eta"]
                            # Reparameterize base: W = W0 - η·B_init·A_init
                            for _name, _module in model_ref.named_modules():
                                if isinstance(_module, _LoraLinear) and _name in _ga_info["init_BA"]:
                                    _base = _module.get_base_layer()
                                    _BA_init = _ga_info["init_BA"][_name].to(_base.weight.device)
                                    _base.weight.data -= (_eta * _BA_init).to(_base.weight.dtype)
                                    # Override scaling to η = α/√r (same as training)
                                    _adapter = _module.active_adapter
                                    if isinstance(_adapter, list):
                                        _adapter = _adapter[0]
                                    _module.scaling[_adapter] = _eta
                            print(f"  LoRA-GA: re-applied base weight reparameterization (η={_eta:.4f})")
                            # Store backup for cleanup after this user's inference
                            model_ref._lora_ga_inference_init = _ga_info

                        if hasattr(model, 'model'):
                            model.model = model_ref
                        else:
                            model = model_ref
                        print(f"✓ Loaded trained PEFT adapter (ablation mode) for user {user_id}")
                    except Exception as e:
                        print(f"⚠️ Failed to load PEFT checkpoint: {e}")
                        import traceback
                        traceback.print_exc()
                        checkpoint_exists = False
                elif os.path.exists(user_checkpoint_path_pt):
                    checkpoint_exists = True
                    # For .pt format in ablation mode, load LoRA weights
                    checkpoint = torch.load(user_checkpoint_path_pt, map_location=device)
                    model.load_state_dict(checkpoint, strict=False)
                    print(f"✓ Loaded .pt checkpoint (ablation mode) for user {user_id}")
            else:
                # Legacy LLaMA-2: use .pt format
                if os.path.exists(user_checkpoint_path_pt):
                    checkpoint_exists = True
                    checkpoint = torch.load(user_checkpoint_path_pt, map_location=device)
                    model.load_state_dict(checkpoint, strict=False)
                    print(f"✓ Loaded checkpoint (ablation mode) for user {user_id}")
            
            if not checkpoint_exists:
                # No checkpoint: reload LoRAs into the existing PeftModel adapter.
                # Same fix as per-user training reset: do NOT strip the PeftModel wrapper.
                if args.lora_ckpt_paths:
                    model = init_adapter_from_loras(model, args.lora_ckpt_paths, device, average=True)
                    print(f"⚠️ No checkpoint found for user {user_id}, using merged LoRAs")
                else:
                    print(f"⚠️ No checkpoint found for user {user_id}, using initialized model")
        elif args.model_type == "hf_standard":
            # DoMIX mode: Check for PEFT format first
            if os.path.exists(user_checkpoint_path_peft):
                checkpoint_exists = True
                # Load PEFT checkpoint including trained LoRA and DoMIX custom parameters
                try:
                    from peft import PeftModel
                    from safetensors.torch import load_file
                    
                    if isinstance(model.model, PeftModel):
                        # Step 1: Load trained PEFT adapter (includes trained lora_A and lora_B)
                        # This loads the trained LoRA weights that were saved during training
                        print(f"  Loading trained PEFT adapter from: {user_checkpoint_dir}")
                        # For local paths, use PeftModel.from_pretrained to reload adapter
                        # Get base model first
                        base_model = model.model.get_base_model()
                        # Reload adapter from local path
                        model.model = PeftModel.from_pretrained(base_model, user_checkpoint_dir)
                        
                        # Step 2: Reload remaining LoRAs into DoMIX structure (if num_splits > 1)
                        # Note: load_adapter only loads the first LoRA, so we need to reload the rest
                        if len(args.lora_ckpt_paths) > 1:
                            model = load_n_loras_and_concat_auto(model, args.lora_ckpt_paths, device, args.model_type)
                        
                        # Then, load DoMIX custom parameters (domix_bridge_matrix, lora_Bs_cat) from safetensors
                        adapter_state = load_file(user_checkpoint_path_peft)
                        
                        # Filter to only DoMIX parameters
                        domix_state = {}
                        for k, v in adapter_state.items():
                            if 'domix_bridge_matrix' in k or 'lora_Bs_cat' in k:
                                domix_state[k] = v
                        
                        if domix_state:
                            # Load DoMIX parameters into the model
                            # Get model's state dict to check key format
                            model_state_dict = model.state_dict()
                            
                            # Try to match keys - PEFT format uses base_model.model.model.layers...
                            matched_keys = []
                            unmatched_keys = []
                            
                            for checkpoint_key, checkpoint_value in domix_state.items():
                                # Try exact match first
                                if checkpoint_key in model_state_dict:
                                    matched_keys.append(checkpoint_key)
                                else:
                                    # Try to find matching key in model
                                    found = False
                                    for model_key in model_state_dict.keys():
                                        # Check if checkpoint key matches model key (handle different prefixes)
                                        if checkpoint_key.endswith(model_key.split('.', 1)[-1] if '.' in model_key else model_key):
                                            # Update the key to match model's format
                                            domix_state[model_key] = checkpoint_value
                                            if checkpoint_key != model_key:
                                                del domix_state[checkpoint_key]
                                            matched_keys.append(model_key)
                                            found = True
                                            break
                                    if not found:
                                        unmatched_keys.append(checkpoint_key)
                            
                            if matched_keys:
                                model.load_state_dict(domix_state, strict=False)
                                print(f"✓ Loaded trained PEFT adapter + {len(matched_keys)} DoMIX parameters for user {user_id}")
                                if unmatched_keys:
                                    print(f"  ⚠️  {len(unmatched_keys)} DoMIX parameters could not be matched: {unmatched_keys[:3]}...")
                            else:
                                print(f"⚠️ No DoMIX parameters could be matched in model for user {user_id}")
                                print(f"    Checkpoint keys: {list(domix_state.keys())[:3]}...")
                                print(f"    Model keys (sample): {list(model_state_dict.keys())[:3]}...")
                        else:
                            print(f"✓ Loaded trained PEFT adapter for user {user_id} (no DoMIX parameters found)")
                    else:
                        # Load adapter weights from safetensors directly
                        adapter_state = load_file(user_checkpoint_path_peft)
                        # Filter to only DoMIX bridge parameters
                        domix_state = {k: v for k, v in adapter_state.items() if 'domix_bridge_matrix' in k or 'lora_Bs_cat' in k}
                        if domix_state:
                            model.load_state_dict(domix_state, strict=False)
                            print(f"✓ Loaded {len(domix_state)} DoMIX parameters from PEFT checkpoint for user {user_id}")
                        else:
                            print(f"⚠️ No DoMIX parameters found in checkpoint for user {user_id}")
                except Exception as e:
                    print(f"⚠️ Failed to load PEFT checkpoint: {e}")
                    import traceback
                    traceback.print_exc()
                    checkpoint_exists = False
            elif os.path.exists(user_checkpoint_path_pt):
                # Fall back to .pt format if PEFT doesn't exist
                checkpoint_exists = True
                model = load_n_loras_and_concat_auto(model, args.lora_ckpt_paths, device, args.model_type)
                trainable_params = set_domix_trainable(model, args)
                checkpoint = torch.load(user_checkpoint_path_pt, map_location=device)
                model.load_state_dict(checkpoint, strict=False)
                print(f"✓ Loaded .pt checkpoint for user {user_id}")
        else:
            # Legacy LLaMA-2: use .pt format
            if os.path.exists(user_checkpoint_path_pt):
                checkpoint_exists = True
                model = load_n_loras_and_concat_auto(model, args.lora_ckpt_paths, device, args.model_type)
                trainable_params = set_domix_trainable(model, args)
                checkpoint = torch.load(user_checkpoint_path_pt, map_location=device)
                model.load_state_dict(checkpoint, strict=False)
                print(f"✓ Loaded checkpoint for user {user_id}")
        
        if not checkpoint_exists and not is_ablation:
            # 체크포인트가 없는 경우에만 초기화 수행 (DoMIX mode only)
            model = load_n_loras_and_concat_auto(model, args.lora_ckpt_paths, device, args.model_type)
            model = initialize_domix_bridge_diagonal_uniform(model, device, bridge_diagonal_value)
            trainable_params = set_domix_trainable(model, args)
            print(f"⚠️ No checkpoint found for user {user_id}, using initialized model")
        
        model.eval()

        if is_hf_standard:
            generator = model
        else:
            generator = load_generator_from_trained(model, args.tokenizer_path)
        
        # -----------------------------
        # Inference: WITHOUT profile
        # -----------------------------
        test_batch_list_np, test_id_list_np, test_user_id_list_np, test_question_list_np = process_test_data(
            test_user_list, batch_size=args.batch_size, k_list=args.k_list, args=args, all_profile=all_profile
        )
        
        for setting_idx, setting in enumerate(test_batch_list_np):
            all_results = []
            with torch.no_grad():
                for batch in tqdm(setting, desc=f"Batch {setting_idx}"):
                    if is_hf_standard:
                        if isinstance(batch, list):
                            encoded = generator._hf_tokenizer(
                                batch, 
                                return_tensors="pt", 
                                padding=True, 
                                truncation=True,
                                add_special_tokens=True
                            )
                            input_ids = encoded["input_ids"].to(generator.device)
                            attention_mask = encoded["attention_mask"].to(generator.device)
                        else:
                            input_ids = batch
                            attention_mask = None
                        
                        full_sequences = generator.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=args.max_gen_len,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            do_sample=True,
                            use_cache=True,
                            pad_token_id=getattr(generator.config, 'pad_token_id', None),
                            eos_token_id=getattr(generator.config, 'eos_token_id', None)
                        )
                        
                        input_length = input_ids.shape[1]
                        new_sequences = full_sequences[:, input_length:]
                        results = [generator._hf_tokenizer.decode(seq, skip_special_tokens=True) for seq in new_sequences]
                    else:
                        results = generator.generate(batch, max_gen_len=args.max_gen_len, temperature=args.temperature, top_p=args.top_p)
                    all_results += results
                
            for i in range(len(all_results)):
                if is_hf_standard:
                    # No post-processing: keep raw generated text (trim whitespace only)
                    output = all_results[i].strip()
                else:
                    # Legacy LLaMA-2 behavior: strip the prompt from the concatenated output
                    output = all_results[i].replace(test_question_list_np[setting_idx][i], "")
                
                pred_all_per_setting[setting_idx].append({
                    "id": test_id_list_np[i],
                    "user_id": test_user_id_list_np[i],
                    "output": output,
                })
        
        # -----------------------------
        # Inference: WITH profile
        # -----------------------------
        test_batch_list_wp, test_id_list_wp, test_user_id_list_wp, test_question_list_wp = process_profile_test_data(
            test_user_list, batch_size=args.batch_size, k_list=args.k_list, args=args, all_profile=all_profile
        )
        
        for setting_idx, setting in enumerate(test_batch_list_wp):
            all_results = []
            with torch.no_grad():
                for batch in tqdm(setting, desc=f"Batch {setting_idx} with profile"):
                        if is_hf_standard:
                            if isinstance(batch, list):
                                encoded = generator._hf_tokenizer(
                                    batch, 
                                    return_tensors="pt", 
                                    padding=True, 
                                    truncation=True,
                                    add_special_tokens=True
                                )
                                input_ids = encoded["input_ids"].to(generator.device)
                                attention_mask = encoded["attention_mask"].to(generator.device)
                            else:
                                input_ids = batch
                                attention_mask = None
                            
                            full_sequences = generator.generate(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                max_new_tokens=args.max_gen_len,
                                temperature=args.temperature,
                                top_p=args.top_p,
                                do_sample=True,
                                use_cache=True,
                                pad_token_id=getattr(generator.config, 'pad_token_id', None),
                                eos_token_id=getattr(generator.config, 'eos_token_id', None)
                            )
                            
                            input_length = input_ids.shape[1]
                            new_sequences = full_sequences[:, input_length:]
                            results = [generator._hf_tokenizer.decode(seq, skip_special_tokens=True) for seq in new_sequences]
                        else:
                            results = generator.generate(batch, max_gen_len=args.max_gen_len, temperature=args.temperature, top_p=args.top_p)
                        all_results += results
                
            for i in range(len(all_results)):
                if is_hf_standard:
                    # No post-processing: keep raw generated text (trim whitespace only)
                    output = all_results[i].strip()
                else:
                    # Legacy LLaMA-2 behavior: strip the prompt from the concatenated output
                    output = all_results[i].replace(test_question_list_wp[setting_idx][i], "")
                
                pred_all_profile_per_setting[setting_idx].append({
                    "id": test_id_list_wp[i],
                    "user_id": test_user_id_list_wp[i],
                    "output": output,
                })
        
        # LoRA-GA: restore original base weights after inference for this user
        if args.ablation_mode == "lora_ga":
            _model_ref = model.model if hasattr(model, 'model') else model
            if hasattr(_model_ref, '_lora_ga_inference_init'):
                from peft.tuners.lora.layer import Linear as _LoraLinear
                _ga_info = _model_ref._lora_ga_inference_init
                _eta = _ga_info["eta"]
                for _name, _module in _model_ref.named_modules():
                    if isinstance(_module, _LoraLinear) and _name in _ga_info["init_BA"]:
                        _base = _module.get_base_layer()
                        _BA_init = _ga_info["init_BA"][_name].to(_base.weight.device)
                        # Undo: W_reparam + η·B_init·A_init = W0
                        _base.weight.data += (_eta * _BA_init).to(_base.weight.dtype)
                del _model_ref._lora_ga_inference_init

        # Clean up inference objects after each user
        del (
            test_batch_list_np, test_id_list_np, test_user_id_list_np, test_question_list_np,
            test_batch_list_wp, test_id_list_wp, test_user_id_list_wp, test_question_list_wp,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Release cached LoRA weights
    clear_lora_cache()

    # Save final outputs
    for idx, pred_all in enumerate(pred_all_per_setting):
        output_file = {
            'task': name2taskid[args.task_name],
            'golds': pred_all,
        }
        with open(os.path.join(out_dir, './output/output-task-k{}-no-profile.json'.format(name_list[idx])), 'w') as f:
            json.dump(output_file, f, indent=4)
    
    for idx, pred_all in enumerate(pred_all_profile_per_setting):
        output_file = {
            'task': name2taskid[args.task_name],
            'golds': pred_all,
        }
        with open(os.path.join(out_dir, './output/output-task-k{}-with-profile.json'.format(name_list[idx])), 'w') as f:
            json.dump(output_file, f, indent=4)


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    args.test_data_path = f"./data/{args.task_name}/test_100/user_test_100.json"
    args.train_data_path = f"./data/{args.task_name}/test_100/user_test_100.json"  # Use test users' history for training

    # Only set output_dir automatically if not specified via command line
    if not hasattr(args, "output_dir") or args.output_dir == "./output/domix_bridge":
        args.output_dir = f"./output/{args.task_name}/domix_bridge"

    # Build list of LoRA checkpoint paths based on num_splits
    args.lora_ckpt_paths = []
    if args.lora_ckpt_dir is not None:
        for i in range(args.num_splits):
            if args.num_splits == 1 and os.path.isdir(args.lora_ckpt_dir):
                safetensors_path = os.path.join(args.lora_ckpt_dir, "adapter_model.safetensors")
                if os.path.exists(safetensors_path):
                    args.lora_ckpt_paths.append(args.lora_ckpt_dir)
                    break

            lora_dir = os.path.join(args.lora_ckpt_dir, f"lora_ckpt_{i}")
            safetensors_path = os.path.join(lora_dir, "adapter_model.safetensors")
            if os.path.exists(safetensors_path):
                args.lora_ckpt_paths.append(lora_dir)
            else:
                args.lora_ckpt_paths.append(os.path.join(args.lora_ckpt_dir, f"lora_ckpt_{i}.pt"))

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)