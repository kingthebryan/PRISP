import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'util'))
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

# LongLaMP doesn't use name2taskid from utils

import torch
import torch.backends.cudnn as cudnn
from engine_finetuning import train_one_epoch, load_model, load_generator_from_trained
from data_util import (
    InstructionDataset,
    collate_fn,
)
from data_util_longlamp import (
    load_longlamp_data,
    process_longlamp_test_data,
    process_longlamp_train_data_from_history,
    process_longlamp_test_data_from_user,
    convert_longlamp_to_user_format,
    load_longlamp_profile_map,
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
    snapshot_domix_base_weights,
    restore_domix_base_weights,
    clear_domix_snapshot,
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
    parser.add_argument(
        "--batch_size_infer",
        default=None,
        type=int,
        help="Batch size for inference. If not set, defaults to --batch_size.",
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
    
    parser.add_argument("--task_name", default="generation_abstract", type=str, metavar="MODEL", 
                        choices=["generation_abstract", "topic_writing", "product_review_writing"],
                        help="name of the LongLaMP task: generation_abstract, topic_writing, product_review_writing")
    
    # LongLaMP dataset paths
    parser.add_argument("--longlamp_train_data", type=str, default=None, 
                        help="path to LongLaMP training data (JSON file, parquet file, directory, or glob pattern). If directory, automatically loads all train-*.parquet files. If None, auto-set based on task_name.")
    parser.add_argument("--longlamp_test_data", type=str, default=None,
                        help="path to LongLaMP test data (JSON file, parquet file, directory, or glob pattern). If directory, automatically loads all test-*.parquet files. If None, auto-set based on task_name.")
    # Optional: user-level (LaMP-style) JSON inputs
    parser.add_argument("--longlamp_user_train_data", type=str, default=None,
                        help="optional path to user-level LongLaMP train JSON (list of {user_id, profile, query}). If set, bypasses raw LongLaMP train loading.")
    parser.add_argument("--longlamp_user_test_data", type=str, default=None,
                        help="optional path to user-level LongLaMP test JSON (list of {user_id, profile, query}). If set, bypasses raw LongLaMP test loading.")
    parser.add_argument("--save_longlamp_user_data", default=False, action='store_true',
                        help="if set, save converted user-level JSON (from raw LongLaMP) into output_dir for reuse.")
    parser.add_argument("--longlamp_retriever", type=str, default="bm25", choices=["bm25", "contriver", "random", "rec"],
                        help="retriever type for profile selection: bm25, contriver, random, rec")
    parser.add_argument("--longlamp_num_support_profile", type=int, default=1, help="number of profile items to retrieve")
    parser.add_argument(
        "--longlamp_retrieval_pool",
        type=str,
        default="full_profile",
        choices=["full_profile", "recent_k", "prefix"],
        help=(
            "Which profile items are eligible as retrieval candidates when building prompts during "
            "history-only training. 'full_profile' (default) uses the user's entire history as the "
            "retrieval pool while limiting supervised targets to recent_k. 'recent_k' restricts both "
            "targets and retrieval pool to the last recent_k items. 'prefix' uses only items strictly "
            "before the target (temporal-style, like LaMP training)."
        ),
    )
    parser.add_argument(
        "--longlamp_align_with_lamp",
        default=False,
        action="store_true",
        help=(
            "Align LongLaMP training/inference retrieval behavior with the LaMP script: "
            "train uses prefix-only retrieval pool (no future leakage within profile) and "
            "inference uses k_list as the number of retrieved profile examples."
        ),
    )

    parser.add_argument("--max_seq_len", type=int, default=2048, metavar="LENGTH", help="the maximum sequence length")
    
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
    parser.add_argument(
        "--debug_seq_len_stats",
        default=False,
        action="store_true",
        help="Print prompt/full_prompt token length stats to diagnose max_seq_len truncation issues.",
    )
    parser.add_argument(
        "--debug_seq_len_samples",
        type=int,
        default=50,
        help="How many samples per user to tokenize for debug_seq_len_stats.",
    )

    # Inference sampling options
    parser.add_argument(
        "--max_test_users",
        type=int,
        default=None,
        help="If set, only run inference on the first N test users (useful for quick sanity checks).",
    )

    # Ablation options
    parser.add_argument(
        "--ablation_mode",
        type=str,
        default="none",
        choices=["none", "lora_B", "lora_AB"],
        help=(
            "Ablation setting:\n"
            "  - none: default DoMIX bridge training (domix_bridge_matrix + lora_Bs_cat, A frozen)\n"
            "  - lora_B: standard LoRA-style training, only B-side trainable, A frozen, no DoMIX\n"
            "  - lora_AB: standard LoRA-style training, A and B both trainable, no DoMIX"
        ),
    )

    return parser

 

# NOTE: Legacy helper functions (`_legacy_*`) were removed.
# The actively used implementations live in `data_util.py` and `bridge_utils.py`.

def main(args):
    torch.set_default_device('cuda')

    print("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))

    # Load LongLaMP data (raw or user-level)
    print("\n" + "="*80)
    print("LOADING LONGLAMP DATA")
    print("="*80)

    train_data_raw = None
    test_data_raw = None

    # If user-level JSON is provided, use it directly (LaMP-style)
    if args.longlamp_user_train_data or args.longlamp_user_test_data:
        import json as _json
        if args.longlamp_user_train_data:
            with open(args.longlamp_user_train_data, "r") as f:
                train_user_data_raw = _json.load(f)
        else:
            train_user_data_raw = None

        if args.longlamp_user_test_data:
            with open(args.longlamp_user_test_data, "r") as f:
                test_user_data_raw = _json.load(f)
        else:
            test_user_data_raw = None

        print("✓ Using user-level LongLaMP JSON input(s)")
    else:
        # Load train/test raw samples (parquet/json)
        train_data_raw = load_longlamp_data(args.longlamp_train_data, data_type='train', task_name=args.task_name)
        test_data_raw = load_longlamp_data(args.longlamp_test_data, data_type='test', task_name=args.task_name)
        print(f"✓ Loaded training data: {len(train_data_raw)} samples")
        print(f"✓ Loaded test data: {len(test_data_raw)} samples")
        train_user_data_raw = convert_longlamp_to_user_format(train_data_raw)
        test_user_data_raw = convert_longlamp_to_user_format(test_data_raw)
        print(f"✓ Converted to user-level: train={len(train_user_data_raw)} users, test={len(test_user_data_raw)} users")
        # Quick sanity stats: how often profile/history is missing
        try:
            empty_train = sum(1 for u in train_user_data_raw if not (u.get("profile") or []))
            empty_test = sum(1 for u in test_user_data_raw if not (u.get("profile") or []))
            print(f"ℹ️  User-level empty profiles: train={empty_train}/{len(train_user_data_raw)}, test={empty_test}/{len(test_user_data_raw)}")
        except Exception:
            pass

        # Optionally save user-level JSON for reuse
        if args.save_longlamp_user_data and args.output_dir:
            try:
                from pathlib import Path as _Path
                import json as _json
                _Path(args.output_dir).mkdir(parents=True, exist_ok=True)
                out_train = os.path.join(args.output_dir, f"longlamp_user_train_{args.task_name}.json")
                out_test = os.path.join(args.output_dir, f"longlamp_user_test_{args.task_name}.json")
                with open(out_train, "w") as f:
                    _json.dump(train_user_data_raw, f)
                with open(out_test, "w") as f:
                    _json.dump(test_user_data_raw, f)
                print(f"✓ Saved user-level LongLaMP JSON to: {out_train} and {out_test}")
            except Exception as e:
                print(f"⚠️ Failed to save user-level LongLaMP JSON: {e}")

    # Build a lightweight profile-text map for compatibility (used by some prompts/logging).
    # Use whichever raw data we have; if only user-level is provided, build from user-level profiles.
    if train_data_raw is not None and test_data_raw is not None:
        all_profile = load_longlamp_profile_map(train_data_raw + test_data_raw)
    else:
        # Best-effort profile text from user-level profiles
        all_profile = {}
        for u in (train_user_data_raw or []) + (test_user_data_raw or []):
            uid = str(u.get("user_id", "unknown"))
            prof = u.get("profile", []) or []
            all_profile[uid] = str(prof[:3])
    print(f"✓ Loaded profile map for {len(all_profile)} users")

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
    
    # LongLaMP user-level protocol (LaMP-style)
    #
    # For personalization benchmark, it is natural to adapt/train using each user's
    # history(profile) and then answer that user's queries.
    #
    # Here we follow the same pattern as `task_domix_bridge_train.py`:
    # train on test users' histories (profile only), then evaluate on their queries.
    train_user_data = test_user_data_raw
    print(f"✓ Using user-level (test-user) training data: {len(train_user_data)} users")
    
    # Decide whether we are running standard LoRA ablation or full DoMIX
    is_ablation = args.ablation_mode in ["lora_B", "lora_AB"]

    # Optional: align behavior with LaMP script defaults
    if getattr(args, "longlamp_align_with_lamp", False):
        # Training: retrieval candidates only from prefix (temporal-style within profile)
        args.longlamp_retrieval_pool = "prefix"
    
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
                    model_ref = model_ref.merge_and_unload()  # capture returned base model
                    if hasattr(model, 'model'):
                        model.model = model_ref
                    else:
                        model = model_ref
                    model_ref = model.model if hasattr(model, 'model') else model

                # (2) Load base LoRA as new PEFT adapter and merge it into base.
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
        
        # Set LoRA trainability for ablation
        trainable_params = set_standard_lora_trainable(model, args.ablation_mode)
    else:
        # Full DoMIX path (original behavior)
        print("\n" + "="*80)
        print("LOADING BASE MODEL WITH DOMIX STRUCTURE")
        print("="*80)
        
        # Determine bridge diagonal value based on num_splits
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
                    lora_config = LoraConfig(
                        r=8,
                        lora_alpha=args.lora_alpha,
                        target_modules=["q_proj", "v_proj"],
                        lora_dropout=0.05,
                        bias="none",
                        task_type="CAUSAL_LM",
                        init_lora_weights=True,
                    )
                    peft_model = get_peft_model(base_model, lora_config)
                    
                    # Update model reference (explicitly delete old adapter to free memory)
                    if hasattr(model, 'model'):
                        old_peft_model = model.model
                        model.model = peft_model
                        del old_peft_model
                    else:
                        model = peft_model
                    model.to(device)

                    print(f"✓ Initialized new LoRA adapter for user {user['user_id']} (on base model with base LoRA merged)")
                
                trainable_params = set_standard_lora_trainable(model, args.ablation_mode)
            else:
                # For DoMIX: reload LoRAs, initialize bridge, and set trainability
                model = load_n_loras_and_concat_auto(model, args.lora_ckpt_paths, device, args.model_type)
                model = initialize_domix_bridge_diagonal_uniform(model, device, bridge_diagonal_value)
                trainable_params = set_domix_trainable(model, args)
            
            # following timm: set wd as 0 for bias and norm layers
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr, betas=(0.9,0.95), weight_decay=args.weight_decay)


            print(f"\nStart training for {args.epochs} epochs")
            start_time = time.time()
            did_train_any_epoch = False

            # Process training data and build dataset once per user (reused across epochs)
            data_list = process_longlamp_train_data_from_history([user], args, args.recent_k)
            if not data_list:
                print(f"⚠️  No training examples could be built from profile for user {user['user_id']}. Skipping this user.")
                total_time = time.time() - start_time
                total_time_str = str(datetime.timedelta(seconds=int(total_time)))
                print(f"⚠️  Skipped training for user {user['user_id']} (no data). Time spent: {total_time_str}")
                del optimizer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            # Optional: diagnose whether max_seq_len truncation is removing label tokens.
            if getattr(args, "debug_seq_len_stats", False):
                try:
                    from transformers import AutoTokenizer
                    tok = AutoTokenizer.from_pretrained(
                        args.hf_model_path if args.model_type == "hf_standard" else args.tokenizer_path,
                        trust_remote_code=True,
                    )
                    if tok.pad_token is None:
                        tok.pad_token = tok.eos_token
                    n = min(len(data_list), int(getattr(args, "debug_seq_len_samples", 50)))
                    bad_no_label = 0
                    bad_trunc = 0
                    max_prompt = 0
                    max_full = 0
                    for ex in data_list[:n]:
                        p = ex["prompt"]
                        fp = ex["full_prompt"]
                        p_len = len(tok(p, add_special_tokens=True, truncation=False)["input_ids"])
                        fp_len = len(tok(fp, add_special_tokens=True, truncation=False)["input_ids"])
                        max_prompt = max(max_prompt, p_len)
                        max_full = max(max_full, fp_len)
                        if fp_len > args.max_seq_len:
                            bad_trunc += 1
                        if p_len >= args.max_seq_len - 1:
                            bad_no_label += 1
                    print(
                        f"[seq-len-debug][user={user['user_id']}] "
                        f"samples_checked={n} max_prompt_tokens={max_prompt} max_full_tokens={max_full} "
                        f"full_gt_max_seq_len={bad_trunc} prompt_ge_max_seq_len_minus1={bad_no_label} "
                        f"(max_seq_len={args.max_seq_len})"
                    )
                except Exception as e:
                    print(f"[seq-len-debug] failed: {e}")

            if args.model_type == "hf_standard":
                tokenizer_for_dataset = args.hf_model_path
            else:
                tokenizer_for_dataset = args.tokenizer_path

            dataset_train = InstructionDataset(
                data_list=data_list,
                tokenizer_path=tokenizer_for_dataset,
                max_tokens=args.max_seq_len,
                model_type=args.model_type,
            )
            if len(dataset_train) == 0:
                print(f"⚠️  Empty dataset for user {user['user_id']} after tokenization. Skipping this user.")
                del data_list, dataset_train, optimizer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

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
                did_train_any_epoch = True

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

            if not did_train_any_epoch:
                # No training happened (e.g., no usable profile/history). Skip saving a checkpoint.
                total_time = time.time() - start_time
                total_time_str = str(datetime.timedelta(seconds=int(total_time)))
                print(f"⚠️  Skipped training for user {user['user_id']} (no data). Time spent: {total_time_str}")
                del optimizer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            # Save per-user checkpoint
            # For HuggingFace standard models, use PEFT format (adapter_model.safetensors, adapter_config.json)
            # For legacy LLaMA-2 models, use .pt format (backward compatibility)
            user_checkpoint_dir = os.path.join(out_dir, f"user_{user['user_id']}")
            Path(user_checkpoint_dir).mkdir(parents=True, exist_ok=True)
            
            if args.model_type == "hf_standard":
                if is_ablation:
                    # Ablation: save full PEFT adapter (needed for PeftModel.from_pretrained at inference)
                    model.save_pretrained(user_checkpoint_dir)
                    print(f"\n✓ Saved LoRA checkpoint (PEFT format) to: {user_checkpoint_dir}")
                else:
                    # DoMIX: save only user-specific DoMIX parameters (much smaller than full adapter)
                    from safetensors.torch import save_file
                    domix_state = {}
                    for name, param in model.named_parameters():
                        if 'domix_bridge_matrix' in name or 'lora_Bs_cat' in name:
                            domix_state[name] = param.data.clone().contiguous().cpu()
                    save_file(domix_state, os.path.join(user_checkpoint_dir, 'adapter_model.safetensors'))
                    print(f"\n✓ Saved {len(domix_state)} DoMIX parameters to: {user_checkpoint_dir}")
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
            
            # Clean up user-level objects to prevent memory accumulation
            del optimizer, data_list, dataset_train
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Prepare test data (user-level)
    test_data = test_user_data_raw
    print(f"✓ Using user-level test data: {len(test_data)} users")
    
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
    
    total_test_users = len(test_users_dict)
    print(f"Found {total_test_users} test users")

    # Optionally subsample test users for faster debugging
    test_user_items = list(test_users_dict.items())
    if getattr(args, "max_test_users", None) is not None:
        max_n = max(0, int(args.max_test_users))
        if max_n < total_test_users:
            print(f"⚠️ Limiting inference to first {max_n} test users (out of {total_test_users})")
            test_user_items = test_user_items[:max_n]
        else:
            print(f"Using all {total_test_users} test users (requested max_test_users={max_n})")
    
    # Cache LoRA weights in memory to avoid repeated disk I/O per user
    if args.lora_ckpt_paths:
        cache_lora_weights(args.lora_ckpt_paths, device)

    # Snapshot base DoMIX weights for fast per-user reset (avoids PeftModel.from_pretrained each user)
    if not is_ablation and args.lora_ckpt_paths:
        # Ensure model has base DoMIX structure loaded before snapshotting
        model = load_n_loras_and_concat_auto(model, args.lora_ckpt_paths, device, args.model_type)
        model = initialize_domix_bridge_diagonal_uniform(model, device, bridge_diagonal_value)
        snapshot_domix_base_weights(model)

    # Process each test user separately. LongLaMP has no LaMP-style "profile" (user summary);
    # only test_batch_list_np (NP + k_list) is used.
    name_list = ['NP'] + args.k_list
    pred_all_per_setting = [[] for _ in range(len(name_list))]

    # Cache tokenizer once for inference prompt building (avoids repeated AutoTokenizer.from_pretrained per user)
    _infer_tokenizer = None
    if args.model_type == "hf_standard":
        from transformers import AutoTokenizer
        _infer_tokenizer = AutoTokenizer.from_pretrained(args.hf_model_path)
    
    for user_id, test_user_list in tqdm(test_user_items, desc="Processing test users"):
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
            # DoMIX mode: restore base weights from snapshot, then overlay user checkpoint
            restore_domix_base_weights(model)

            if os.path.exists(user_checkpoint_path_peft):
                checkpoint_exists = True
                try:
                    from safetensors.torch import load_file

                    # Load user-specific DoMIX params directly via state_dict
                    adapter_state = load_file(user_checkpoint_path_peft)
                    domix_state = {k: v for k, v in adapter_state.items()
                                   if 'domix_bridge_matrix' in k or 'lora_Bs_cat' in k}
                    if domix_state:
                        model.load_state_dict(domix_state, strict=False)
                        print(f"✓ Loaded {len(domix_state)} DoMIX parameters for user {user_id}")
                    else:
                        print(f"⚠️ No DoMIX parameters found in checkpoint for user {user_id}")
                except Exception as e:
                    print(f"⚠️ Failed to load PEFT checkpoint: {e}")
                    import traceback
                    traceback.print_exc()
                    checkpoint_exists = False
            elif os.path.exists(user_checkpoint_path_pt):
                checkpoint_exists = True
                checkpoint = torch.load(user_checkpoint_path_pt, map_location=device)
                model.load_state_dict(checkpoint, strict=False)
                print(f"✓ Loaded .pt checkpoint for user {user_id}")
        else:
            # Legacy LLaMA-2: use .pt format
            restore_domix_base_weights(model)

            if os.path.exists(user_checkpoint_path_pt):
                checkpoint_exists = True
                checkpoint = torch.load(user_checkpoint_path_pt, map_location=device)
                model.load_state_dict(checkpoint, strict=False)
                print(f"✓ Loaded checkpoint for user {user_id}")

        if not checkpoint_exists and not is_ablation:
            # No checkpoint: snapshot already has the initialized base state, just log it
            print(f"⚠️ No checkpoint found for user {user_id}, using initialized model")
        
        model.eval()

        if is_hf_standard:
            generator = model
        else:
            generator = load_generator_from_trained(model, args.tokenizer_path)
        
        # -----------------------------
        # Inference: WITHOUT profile
        # -----------------------------
        # Build inference prompts from *user-level* data (LaMP-style):
        # the user's queries are answered, optionally with history(profile) in the prompt.
        user_record = test_user_list[0] if test_user_list else None
        if user_record and user_record.get("query"):
            test_batch_list_np, test_id_list_np, test_user_id_list_np, test_question_list_np = process_longlamp_test_data_from_user(
                user_record, batch_size=args.batch_size_infer, k_list=args.k_list, args=args,
                tokenizer=_infer_tokenizer,
            )
        else:
            # Fallback: empty results
            test_batch_list_np = [[] for _ in range(len(['NP'] + args.k_list))]
            test_id_list_np = []
            test_user_id_list_np = []
            test_question_list_np = [[] for _ in range(len(['NP'] + args.k_list))]
        
        for setting_idx, setting in enumerate(test_batch_list_np):
            all_results = []
            with torch.no_grad():
                for batch in tqdm(setting, desc=f"Batch {setting_idx}"):
                    if is_hf_standard:
                        # test_batch_list_np entries are lists of prompt strings; always tokenize here.
                        encoded = generator._hf_tokenizer(
                            batch, 
                            return_tensors="pt", 
                            padding=True, 
                            truncation=True,
                            add_special_tokens=True
                        )
                        input_ids = encoded["input_ids"].to(generator.device)
                        attention_mask = encoded["attention_mask"].to(generator.device)
                        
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
        
        # Clean up inference objects after each user
        del (
            test_batch_list_np, test_id_list_np, test_user_id_list_np, test_question_list_np,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Release cached LoRA weights and snapshot
    clear_lora_cache()
    clear_domix_snapshot()

    # LongLaMP task ID mapping
    longlamp_taskid_map = {
        "generation_abstract": "generation_abstract",
        "topic_writing": "topic_writing",
        "product_review_writing": "product_review_writing",
    }
    
    # Save final outputs (LongLaMP: no separate "with-profile" summary; only NP + k_list)
    for idx, pred_all in enumerate(pred_all_per_setting):
        output_file = {
            'task': longlamp_taskid_map.get(args.task_name, args.task_name),
            'golds': pred_all,
        }
        with open(os.path.join(out_dir, './output/output-task-k{}-no-profile.json'.format(name_list[idx])), 'w') as f:
            json.dump(output_file, f, indent=4)


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    
    # LongLaMP data paths - auto-set based on task_name if not provided
    # Map task_name to directory name
    task_to_dir = {
        "generation_abstract": "abstract_generation_user",
        "product_review_writing": "product_review_user",
        "topic_writing": "topic_writing_user",
    }
    
    if not hasattr(args, 'longlamp_train_data') or not args.longlamp_train_data:
        if args.task_name in task_to_dir:
            args.longlamp_train_data = f"./data/LongLaMP/{task_to_dir[args.task_name]}"
            print(f"Auto-set training data path based on task_name '{args.task_name}': {args.longlamp_train_data} (will load all train-*.parquet files)")
        else:
            raise ValueError(f"Unknown task_name '{args.task_name}'. Please specify --longlamp_train_data manually.")
    
    if not hasattr(args, 'longlamp_test_data') or not args.longlamp_test_data:
        if args.task_name in task_to_dir:
            args.longlamp_test_data = f"./data/LongLaMP/{task_to_dir[args.task_name]}"
            print(f"Auto-set test data path based on task_name '{args.task_name}': {args.longlamp_test_data} (will load all test-*.parquet files)")
        else:
            raise ValueError(f"Unknown task_name '{args.task_name}'. Please specify --longlamp_test_data manually.")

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

    # Default inference batch size to training batch size if not explicitly set
    if args.batch_size_infer is None:
        args.batch_size_infer = args.batch_size

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)