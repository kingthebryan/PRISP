import sys
import os
_prisp_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _prisp_root)
sys.path.insert(0, os.path.join(_prisp_root, 'util'))

import argparse
import copy
import datetime
import json
import time
from pathlib import Path
from rank_bm25 import BM25Okapi
from functools import partial
import timm.optim.optim_factory as optim_factory

import numpy as np
# import timm.optim.optim_factory as optim_factory
import torch
import torch.backends.cudnn as cudnn
import util.misc as misc
from engine_finetuning import train_one_epoch, val_one_epoch, load_model, load_generator_from_raw, load_generator_from_trained
from torch.utils.data import Dataset
# from torch.utils.tensorboard import SummaryWriter
# from util.misc import NativeScalerWithGradNormCount as NativeScaler
from utils import split_batch, get_first_k_tokens, print_trainable_parameters, name2taskid
from utils import extract_citation_title, extract_option, extract_movie, extract_news_cat, extract_news_headline, extract_product_review, extract_scholarly_title, extract_tweet_paraphrasing

from llama import Tokenizer
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_flash_sdp(True)
from tqdm import trange, tqdm
import os


def load_checkpoint(checkpoint_path, model_type="llama", map_location="cuda"):
    """Load checkpoint from either .pt file (LLaMA) or PEFT directory (HF standard)"""
    if model_type == "hf_standard":
        # For HF standard models, load from PEFT adapter directory
        from safetensors.torch import load_file
        adapter_path = Path(checkpoint_path)
        if adapter_path.is_dir():
            safetensors_path = adapter_path / "adapter_model.safetensors"
        else:
            safetensors_path = Path(checkpoint_path)
        
        if not safetensors_path.exists():
            raise FileNotFoundError(f"PEFT adapter not found: {safetensors_path}")
        
        checkpoint = load_file(str(safetensors_path))
        # Convert to regular dict (safetensors returns a dict-like object)
        return dict(checkpoint)
    else:
        # For LLaMA models, load from .pt file
        return torch.load(checkpoint_path, map_location=map_location, weights_only=False)


def load_anchor_lora(model, checkpoint_path, model_type="llama"):
    """Load anchor LoRA into model. For hf_standard, creates new PEFT adapter then loads anchor LoRA parameters."""
    if model_type == "hf_standard":
        # For HF standard models: llama2처럼 동작하려면
        # 1. merge 후 base model만 남아있으므로, 새로운 PEFT 어댑터를 생성 (reset_lora_parameters)
        # 2. anchor LoRA의 파라미터를 그 어댑터에 로드
        from peft import PeftModel
        from safetensors.torch import load_file
        
        # Get the base model (merged model after merge_lora_parameters)
        model_ref = model.model if hasattr(model, 'model') else model
        
        # Ensure we have the base model (not PeftModel) after merge
        if isinstance(model_ref, PeftModel):
            print("Warning: Model is still a PeftModel after merge, getting base model...")
            model_ref = model_ref.get_base_model()
            # Update wrapper's model reference to base model
            if hasattr(model, 'model'):
                model.model = model_ref
        
        # Step 1: Create new PEFT adapter (like llama2's reset_lora_parameters)
        # This creates a fresh LoRA adapter structure with zero/random initialization
        print("Creating new PEFT adapter for anchor LoRA loading...")
        model.reset_lora_parameters()
        model_ref = model.model if hasattr(model, 'model') else model
        
        # Verify new adapter was created
        if not isinstance(model_ref, PeftModel):
            raise RuntimeError("reset_lora_parameters() failed: model is not a PeftModel after reset")
        
        # Step 2: Load anchor LoRA parameters into the newly created PEFT adapter
        adapter_path = Path(checkpoint_path)
        if adapter_path.is_dir():
            safetensors_path = adapter_path / "adapter_model.safetensors"
        else:
            safetensors_path = Path(checkpoint_path)
        
        if not safetensors_path.exists():
            raise FileNotFoundError(f"PEFT adapter not found: {safetensors_path}")
        
        print(f"Loading anchor LoRA parameters from: {safetensors_path}")
        anchor_lora_state = load_file(str(safetensors_path))
        
        # Debug: Print some keys from anchor LoRA to understand the format
        anchor_keys = list(anchor_lora_state.keys())
        print(f"  Anchor LoRA has {len(anchor_keys)} parameters")
        if anchor_keys:
            print(f"  Sample anchor LoRA keys (first 3):")
            for key in anchor_keys[:3]:
                print(f"    {key}")
        
        # Debug: Print some keys from current PEFT adapter
        current_keys = [name for name, _ in model_ref.named_parameters() if 'lora' in name.lower()]
        print(f"  Current PEFT adapter has {len(current_keys)} LoRA parameters")
        if current_keys:
            print(f"  Sample current PEFT adapter keys (first 3):")
            for key in current_keys[:3]:
                print(f"    {key}")
        
        # Extract only LoRA parameters (lora_A, lora_B, etc.) from anchor LoRA
        # Need to map keys: anchor LoRA has format like "lora_A.weight" 
        # but current PEFT adapter expects "lora_A.default.weight"
        anchor_lora_params = {}
        for key, value in anchor_lora_state.items():
            if 'lora' in key.lower():
                # Convert key format: add .default if not present
                # Anchor LoRA: base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
                # Current PEFT: base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight
                mapped_key = key
                
                # Check if .default is already in the key
                if '.default.' not in key:
                    # Add .default before .weight (for lora_A and lora_B)
                    if '.lora_A.weight' in key:
                        mapped_key = key.replace('.lora_A.weight', '.lora_A.default.weight')
                    elif '.lora_B.weight' in key:
                        mapped_key = key.replace('.lora_B.weight', '.lora_B.default.weight')
                    elif '.lora_down.weight' in key:
                        mapped_key = key.replace('.lora_down.weight', '.lora_down.default.weight')
                    elif '.lora_up.weight' in key:
                        mapped_key = key.replace('.lora_up.weight', '.lora_up.default.weight')
                
                anchor_lora_params[mapped_key] = value
        
        print(f"  Extracted {len(anchor_lora_params)} LoRA parameters from anchor LoRA (after key mapping)")
        if anchor_lora_params:
            print(f"  Sample mapped keys (first 3):")
            for i, mapped_key in enumerate(list(anchor_lora_params.keys())[:3]):
                print(f"    {mapped_key}")
        
        # Load anchor LoRA parameters into the current PEFT adapter
        missing_keys, unexpected_keys = model_ref.load_state_dict(anchor_lora_params, strict=False)
        
        if missing_keys:
            print(f"  Warning: {len(missing_keys)} keys were missing (expected, gate keys are not loaded)")
        if unexpected_keys:
            print(f"  Warning: {len(unexpected_keys)} unexpected keys (these will be ignored)")
        
        # Debug: Verify LoRA parameters were loaded
        lora_params_count = 0
        lora_norms = {}
        for name, param in model_ref.named_parameters():
            if 'lora' in name.lower():
                lora_params_count += 1
                norm_val = param.data.norm().item()
                if lora_params_count <= 3:
                    print(f"  Found LoRA param: {name}, shape: {param.shape}, norm: {norm_val:.6f}")
                # Store norm for comparison
                if 'lora_A' in name:
                    layer_name = name.split('.lora_A')[0]
                    if layer_name not in lora_norms:
                        lora_norms[layer_name] = {}
                    lora_norms[layer_name]['lora_A'] = norm_val
                elif 'lora_B' in name:
                    layer_name = name.split('.lora_B')[0]
                    if layer_name not in lora_norms:
                        lora_norms[layer_name] = {}
                    lora_norms[layer_name]['lora_B'] = norm_val
        
        print(f"  Total LoRA parameters in model: {lora_params_count}")
        
        # Verify that anchor LoRA was actually loaded (check a few sample parameters)
        if lora_norms:
            sample_layer = list(lora_norms.keys())[0]
            sample_norm_A = lora_norms[sample_layer].get('lora_A', 0)
            sample_norm_B = lora_norms[sample_layer].get('lora_B', 0)
            print(f"  Sample layer ({sample_layer}) LoRA norms - lora_A: {sample_norm_A:.6f}, lora_B: {sample_norm_B:.6f}")
            if sample_norm_A > 0.1 and sample_norm_B > 0.001:
                print(f"  ✓ Anchor LoRA parameters appear to be loaded correctly (non-zero norms)")
            else:
                print(f"  ⚠️  Warning: LoRA parameters may not be loaded correctly (very small norms)")
        
        # Ensure model is in training mode and PEFT adapter is active
        model_ref.train()
        if hasattr(model_ref, 'peft_config'):
            active_adapters = list(model_ref.peft_config.keys())
            print(f"  Active PEFT adapters: {active_adapters}")
            # Ensure default adapter is active
            if active_adapters and 'default' in active_adapters:
                print(f"  ✓ Default adapter is active")
            else:
                print(f"  ⚠️  Warning: Default adapter may not be active")
        
        # Ensure LoRA parameters are trainable (like train_anchor_PEFT.py)
        print("  Setting LoRA parameters to trainable...")
        if hasattr(model, 'set_lora_trainable'):
            model.set_lora_trainable()
        else:
            # Manual set if method doesn't exist
            for name, param in model_ref.named_parameters():
                if 'lora' in name.lower():
                    param.requires_grad = True
        
        # Verify a sample LoRA parameter to ensure it's actually loaded and non-zero
        sample_lora_b_name = None
        sample_lora_b_norm = None
        for name, param in model_ref.named_parameters():
            if 'lora_B' in name and 'q_proj' in name:
                sample_lora_b_name = name
                sample_lora_b_norm = param.data.norm().item()
                break
        
        if sample_lora_b_name:
            print(f"  Sample LoRA_B parameter ({sample_lora_b_name}) norm: {sample_lora_b_norm:.6f}")
            if sample_lora_b_norm < 0.001:
                print(f"  ⚠️  WARNING: LoRA_B parameter norm is very small, anchor LoRA may not be loaded correctly!")
        
        print(f"✓ Anchor LoRA parameters loaded into PEFT adapter: {checkpoint_path}")
    else:
        # For LLaMA models: 기존 방식대로 load_state_dict 사용
        checkpoint = load_checkpoint(checkpoint_path, model_type, map_location="cuda")
        model.load_state_dict(checkpoint, strict=False)


class InstructionDataset(Dataset):
    def __init__(self, data_list, tokenizer_path, max_tokens=2048, model_type="llama"):
        self.ann = data_list

        self.max_words = max_tokens
        self.model_type = model_type
        if model_type == "llama":
            tokenizer = Tokenizer(model_path=tokenizer_path + "/tokenizer.model")
            self.tokenizer1 = tokenizer
        elif model_type == "hf_standard":
            try:
                from transformers import AutoTokenizer
            except ImportError:
                raise ImportError("transformers is required for HF standard models. pip install transformers")
            self.tokenizer1 = AutoTokenizer.from_pretrained(tokenizer_path)
            if self.tokenizer1.pad_token is None:
                self.tokenizer1.pad_token = self.tokenizer1.eos_token
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, index):
        ann = self.ann[index]
        prompt = ann['prompt']
        example = ann['full_prompt']

        if self.model_type == "llama":
            prompt = torch.tensor(self.tokenizer1.encode(prompt, bos=True, eos=False), dtype=torch.int64)
            example = torch.tensor(self.tokenizer1.encode(example, bos=True, eos=True), dtype=torch.int64)
        elif self.model_type == "hf_standard":
            ids_prompt = self.tokenizer1.encode(prompt, return_tensors="pt")[0]
            ids_example = self.tokenizer1.encode(example, return_tensors="pt")[0]
            prompt = torch.tensor(ids_prompt, dtype=torch.int64)
            example = torch.tensor(ids_example, dtype=torch.int64)
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

        labels = copy.deepcopy(example)
        labels[: len(prompt)] = -1
        return example, labels, prompt


def collate_fn(batch, max_length=2048, model_type="llama"):
    examples, labels, prompts = zip(*batch)
    # Trim sequences to max_length
    trimmed_examples = [example[:max_length] for example in examples]
    trimmed_labels = [label[:max_length] for label in labels]
    
    # Determine the maximum sequence length after trimming but capped at max_length
    max_length = min(max([len(example) for example in trimmed_examples]), max_length)

    # Pad sequences to the determined max_length
    padded_examples = torch.stack([torch.cat((example, torch.zeros(max_length - len(example), dtype=torch.int64) - 1)) if len(example) < max_length else example for example in trimmed_examples])
    padded_labels = torch.stack([torch.cat((label, torch.zeros(max_length - len(label), dtype=torch.int64) - 1)) if len(label) < max_length else label for label in trimmed_labels])

    example_masks = padded_examples.ge(0)
    label_masks = padded_labels.ge(0)

    padded_examples[~example_masks] = 0
    # For HuggingFace models, use -100 as ignore_index for loss calculation
    # For LLaMA models, use 0
    if model_type == "hf_standard":
        padded_labels[~label_masks] = -100
    else:
        padded_labels[~label_masks] = 0

    example_masks = example_masks.float()
    label_masks = label_masks.float()

    return padded_examples, padded_labels, example_masks


def get_args_parser():
    parser = argparse.ArgumentParser("MAE pre-training", add_help=False)
    parser.add_argument(
        "--batch_size",
        default=6,
        type=int,
        help="Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus",
    )
    parser.add_argument("--epochs", default=2, type=int)
    parser.add_argument("--max_step", default=200, type=int)
    parser.add_argument("--warmup_epochs", default=0, type=int)

    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)",
    )

    # Model parameters
    parser.add_argument("--model_type", default="llama", type=str, choices=["llama", "hf_standard"], help="type of model to use: 'llama' (legacy LLaMA-2) or 'hf_standard' (Gemma/LLaMA-3/Qwen/etc.)")
    parser.add_argument("--llama_model_path", default=None, type=str, help="path of llama model")
    parser.add_argument("--tokenizer_path", default=None, type=str, help="path of llama model tokenizer")
    parser.add_argument("--hf_model_path", default="google/gemma-2b", type=str, help="path or hub id of HF standard model (Gemma/LLaMA-3/Qwen/etc.)")
    parser.add_argument("--lora_alpha", type=int, default=8, help="lora alpha parameter for scaling")

    parser.add_argument("--model", default="llama7B_lora", type=str, metavar="MODEL", help="Name of model to train")

    parser.add_argument("--max_seq_len", type=int, default=3300, metavar="LENGTH", help="the maximum sequence length")
    
    parser.add_argument("--w_lora", type=bool, default=True, help="use lora or not")
    parser.add_argument("--use_bridge", type=str, default="none", choices=['xavier', 'uniform', 'none'],
                       help="Bridge matrix initialization method: 'xavier' for xavier initialization, 'uniform' for uniform initialization, 'none' for no bridge")
    parser.add_argument("--bridge_dim", type=int, default=None, help="bridge matrix dimension (defaults to lora_r if None)")
    parser.add_argument("--train_bridge_with_gate", type=bool, default=False,
                        help="when use_bridge=True and not use_domix, also train per-module bridge_matrix with gate")
    
    # DoMIX-style LoRA concatenation
    parser.add_argument("--use_domix", type=bool, default=False, help="use DoMIX-style LoRA concatenation (overrides use_bridge)")
    parser.add_argument("--domix_bridge_diagonal_only", default=False, action='store_true', help="learn only diagonal elements of DoMIX bridge matrix (as a vector) instead of full matrix")
    parser.add_argument("--max_anchor_combinations", type=int, default=100, 
                       help="Maximum number of anchor combinations (default: 100, set to limit combinations like 50C2)")

    # Optimizer parameters
    parser.add_argument("--weight_decay", type=float, default=0, help="weight decay (default: 0.05)")

    parser.add_argument("--lr", type=float, default=2e-5, help="learning rate (absolute lr)")
    parser.add_argument("--clip", type=float, default=0.3, help="gradient clipping")

    parser.add_argument(
        "--blr",
        type=float,
        default=1e-3,
        metavar="LR",
        help="base learning rate: absolute_lr = base_lr * total_batch_size / 256",
    )
    parser.add_argument(
        "--min_lr", type=float, default=0.0, metavar="LR", help="lower lr bound for cyclic schedulers that hit 0"
    )

    parser.add_argument("--task_name", default="movie_tagging", type=str, metavar="MODEL", help="name of the task")


    # Dataset parameters
    parser.add_argument("--output_dir", default="./output/movie_tagging/Anchor_PEFT/gate", help="path where to save, empty for no saving")

    parser.add_argument("--log_dir", default="./output", help="path where to tensorboard log")
    parser.add_argument("--device", default="cuda", help="device to use for training / testing")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--lora_ckpt", default='./output/movie_tagging/task-base_LLM/lora_ckpt.pt', help="resume lora from checkpoint")
    parser.add_argument("--grad_ckpt", type=bool, default=True, help="whether to user gradient checkpoint, recommend TRUE!!")
    parser.add_argument("--w_gate", type=bool, default=True, help="whether to user gate, recommend TRUE!!")
    
    parser.add_argument("--anchor_path", type=str, default='./output/movie_tagging/Anchor_PEFT', help="resume lora from checkpoint")
    parser.add_argument("--anchor_idx_path", type=str, default='./anchor_selection/most_active/anchor_user_idx.pt', help="resume lora from checkpoint")

    parser.add_argument("--num_workers", default=10, type=int)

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

    parser.add_argument("--k_list", type=list, default=[1,2,4], help="top_p")
    parser.add_argument('--infer', default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--recent_k", type=int, default=50, help="top_p")
    parser.add_argument('--gate_reset', default=False, action=argparse.BooleanOptionalAction)
    
    # Combination size k for DoMIX (default 2 = pairs)
    parser.add_argument('--combo_k', type=int, default=2,
                        help='Size k of anchor combinations for DoMIX (nCk). Works when --use_domix is True. Default=2')
    
    # Bridge matrix initialization method
    parser.add_argument('--bridge_init_method', default='random', type=str, choices=['random', 'pretrained'],
                       help="Method to initialize DoMIX bridge matrix: 'random' for random initialization, 'pretrained' for loading from train_anchor_PEFT")
    parser.add_argument('--anchor_bridge_path', type=str, default='./output/movie_tagging/Anchor_PEFT',
                       help="Path to anchor bridge matrices from train_anchor_PEFT (used when bridge_init_method='pretrained')")

    return parser

args = get_args_parser()
args = args.parse_args()
# args.test_data_path = f"./data/{args.task_name}/test_100/user_test_100.json"
args.train_data_path = f"./data/{args.task_name}/user_base_LLM.json"
args.test_data_path = f"./data/{args.task_name}/user_anchor_candidate.json"

with open('./prompt/prompt.json', 'r') as f:
    prompt_template = json.load(f)
        
import random

with open(f'./data/{args.task_name}/profile-id2text.json', 'r') as f:
    all_profile = json.load(f)

def process_train_data(user, k_list=[1,2,4], recent_k_override=None):

    train_data = []
    format_flag = False
    if args.task_name == "movie_tagging":
        extract_article = extract_movie
        format_flag = True
    elif args.task_name == "news_categorize":
        extract_article = extract_news_cat
        format_flag = True
    elif args.task_name == "news_headline":
        extract_article = extract_news_headline
        format_flag = True
    elif args.task_name == "product_rating":
        extract_article = extract_product_review
        format_flag = True
    elif args.task_name == "scholarly_title":
        extract_article = extract_scholarly_title
        format_flag = True
    elif args.task_name == "tweet_paraphrase":
        extract_article = extract_tweet_paraphrasing
        format_flag = True

    user_profile = all_profile[str(user['user_id'])]

    # Decide how many recent samples to use
    _recent_k = args.recent_k if recent_k_override is None else recent_k_override
    # for k in k_list:
    for idx, q in enumerate(user['profile'][-_recent_k:]):
        for key, value in q.items():
            q[key] = get_first_k_tokens(q[key], 768)

        prompt = prompt_template[args.task_name]['OPPU_input'].format(**q)
        full_prompt = prompt_template[args.task_name]['OPPU_full'].format(**q)

        if idx != 0 and format_flag==True:
            # k = random.sample([1,2,4], 1)[0]
            k = 1
            # For history retrieval, use items from the same slice (profile_slice)
            # Calculate the original index in the full profile
            if _recent_k is not None:
                start_idx = max(0, len(user['profile']) - _recent_k)
                visible_history_list = user['profile'][start_idx:start_idx+idx]
            else:
                visible_history_list = user['profile'][:idx]

            for p in visible_history_list:
                for key, value in p.items():
                    p[key] = get_first_k_tokens(p[key], 368)


            history_list = [prompt_template[args.task_name]['retrieval_history'].format(**p) for p in visible_history_list]
            tokenized_corpus = [doc.split(" ") for doc in history_list]
            
            # Check if corpus is empty to avoid ZeroDivisionError in BM25Okapi
            if len(tokenized_corpus) == 0 or all(len(doc) == 0 for doc in tokenized_corpus):
                history_string = ""
            else:
                bm25 = BM25Okapi(tokenized_corpus)
                tokenized_query = prompt_template[args.task_name]["retrieval_query"].format(**q).split(' ')
                retrieved_history = bm25.get_top_n(tokenized_query, history_list, n=k)
                history_string = "".join(retrieved_history)

            if format_flag:
                prompt = f"### User History:\n{history_string}\n\n" + prompt
                full_prompt = f"### User History:\n{history_string}\n\n" + full_prompt
                
                prompt = f"### User Profile:\n{user_profile}\n\n" + prompt
                full_prompt = f"### User Profile:\n{user_profile}\n\n" + full_prompt
                
            train_data.append(
                {
                    "prompt": prompt,
                    "full_prompt": full_prompt
                }
            )

    for q in user['profile'][-_recent_k:]:
        for key, value in q.items():
            q[key] = get_first_k_tokens(q[key], 768)

        prompt = prompt_template[args.task_name]['OPPU_input'].format(**q)
        full_prompt = prompt_template[args.task_name]['OPPU_full'].format(**q)

        train_data.append(
            {
                "prompt": prompt,
                "full_prompt": full_prompt
            }
        )

    return train_data

def main(args):
    torch.set_default_device('cuda')

    # misc.init_distributed_mode(args)

    print("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed # + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    # Load user data first (needed for both formats)
    with open(args.test_data_path, 'r') as f:
        all_user_data = json.load(f)
    
    anchor_data = torch.load(args.anchor_idx_path, map_location='cpu', weights_only=False)
    
    # Handle both list format (from history_anchor.py) and dict format
    if isinstance(anchor_data, list):
        # List format: just indices
        anchor_idx = anchor_data
        # Extract user_ids from all_user_data
        anchor_user_ids = [all_user_data[idx]['user_id'] for idx in anchor_idx]
    elif isinstance(anchor_data, dict):
        # Dict format: {'indices': ..., 'user_ids': ...}
        anchor_idx = anchor_data['indices']
        anchor_user_ids = anchor_data['user_ids']
    else:
        raise ValueError(f"Unexpected anchor_data type: {type(anchor_data)}")
    
    print(f"Loaded {len(anchor_idx)} anchor indices: {anchor_idx}")
    print(f"Loaded {len(anchor_user_ids)} anchor user IDs: {anchor_user_ids}")
    
    # Calculate number of anchor combinations for DoMIX
    if args.use_domix:
        # Get actual number of anchors from anchor_idx
        num_anchors = len(anchor_idx)
        import math
        def nCk(n, k):
            if k < 0 or k > n:
                return 0
            from math import comb
            return comb(n, k)
        total_combinations = nCk(num_anchors, args.combo_k)
        
        # Limit combinations if they exceed max_anchor_combinations
        if total_combinations > args.max_anchor_combinations:
            print(f"Warning: {num_anchors}C{args.combo_k} = {total_combinations} combinations exceeds max limit of {args.max_anchor_combinations}")
            print(f"Limiting to {args.max_anchor_combinations} combinations")
            args.num_anchor_combinations = args.max_anchor_combinations
        else:
            args.num_anchor_combinations = total_combinations
            
        print(f"Using up to {args.num_anchor_combinations} anchor combinations (k={args.combo_k}) for {num_anchors} anchors")
        
        # Generate all nCk combinations
        import itertools
        anchor_combinations_all = list(itertools.combinations(range(num_anchors), args.combo_k))
        anchor_combinations = anchor_combinations_all[: args.max_anchor_combinations]
        print(f"Generated {len(anchor_combinations)} anchor combinations (k={args.combo_k}): {anchor_combinations[:3]}...")
    else:
        args.num_anchor_combinations = None
        anchor_combinations = None
    
    # define the model
    if args.model_type == "hf_standard":
        model = load_model(
            ckpt_dir=args.hf_model_path,
            tokenizer_path=args.hf_model_path,
            max_seq_len=args.max_seq_len,
            max_batch_size=args.batch_size,
            lora_path=args.lora_ckpt,
            w_lora=args.w_lora,
            grad_ckpt=args.grad_ckpt,
            w_gate=args.w_gate,
            use_bridge=args.use_bridge if not args.use_domix else "none",
            bridge_dim=args.bridge_dim,
            use_domix=args.use_domix,
            num_anchor_combinations=args.num_anchor_combinations,
            combo_k=args.combo_k,
            lora_alpha=args.lora_alpha if hasattr(args, 'lora_alpha') else 8
        )
    else:
        model = load_model(
            ckpt_dir=args.llama_model_path,
            tokenizer_path=args.tokenizer_path,
            max_seq_len=args.max_seq_len,
            max_batch_size=args.batch_size,
            lora_path=args.lora_ckpt,
            w_lora=args.w_lora,
            grad_ckpt=args.grad_ckpt,
            w_gate=args.w_gate,
            use_bridge=args.use_bridge if not args.use_domix else "none",
            bridge_dim=args.bridge_dim,
            use_domix=args.use_domix,
            num_anchor_combinations=args.num_anchor_combinations,
            combo_k=args.combo_k
        )

    model.to(device)
    model.merge_lora_parameters()
    print('merged!!')
    
    # Prepare pre-trained bridge paths once (used per-combo below)
    anchor_bridge_paths = None
    if args.use_domix and args.bridge_init_method == 'pretrained':
        print("Preparing pre-trained bridge matrix paths from train_anchor_PEFT...")
        anchor_bridge_paths = []
        for i in range(len(anchor_idx)):
            bridge_path = os.path.join(args.anchor_bridge_path, f'user_{all_user_data[anchor_idx[i]]["user_id"]}/lora_ckpt.pt')
            anchor_bridge_paths.append(bridge_path)
            # Random initialization is already done in LoraInjectedLinear.__init__


    # print("Model = %s" % str(model))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)


    # Train combinations instead of individual anchors
    if args.use_domix and anchor_combinations is not None:
        # Train nC2 combinations
        training_indices = range(len(anchor_combinations))
        print(f"Training {len(anchor_combinations)} anchor combinations")
    else:
        # Train individual anchors (original behavior)
        training_indices = range(len(anchor_idx))
        print(f"Training {len(anchor_idx)} individual anchors")
    
    for idx in tqdm(training_indices):
        if args.use_domix and anchor_combinations is not None:
            # For DoMIX: train combination of two anchors
            anchor1_idx, anchor2_idx = anchor_combinations[idx]
            user1 = all_user_data[anchor_idx[anchor1_idx]]
            user2 = all_user_data[anchor_idx[anchor2_idx]]
            # Use the first user as the primary user for output directory
            user = user1
            combination_id = f"combo_{anchor1_idx}_{anchor2_idx}"
        else:
            # Original behavior: train individual anchor
            idx_all_test = anchor_idx[idx]
            user = all_user_data[idx_all_test]
            combination_id = None
        
        if combination_id:
            user_out_dir = os.path.join(args.output_dir, f'combination_{combination_id}')
        else:
            user_out_dir = os.path.join(args.output_dir, 'user_{}'.format(user['user_id']))

        Path(user_out_dir).mkdir(parents=True, exist_ok=True)
        
        # Reset GPU memory statistics for each user
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

        # model.reset_lora_parameters()
        if args.use_domix and anchor_combinations is not None:
            if args.combo_k != 2:
                print(f"[Skip] combo_k={args.combo_k} not yet supported in training loop; skipping this combo for now.")
                continue
            # For DoMIX: per-combination base+other setup (k=2 → total_r=2r)
            if args.model_type == "hf_standard":
                # For HF standard models, use PEFT format (directory with adapter_model.safetensors)
                checkpoint1_path = os.path.join(args.anchor_path, f'user_{user1["user_id"]}')
                checkpoint2_path = os.path.join(args.anchor_path, f'user_{user2["user_id"]}')
            else:
                checkpoint1_path = os.path.join(args.anchor_path, f'user_{user1["user_id"]}/lora_ckpt.pt')
                checkpoint2_path = os.path.join(args.anchor_path, f'user_{user2["user_id"]}/lora_ckpt.pt')
            
            print(f"Loading combination: {checkpoint1_path} + {checkpoint2_path}")
            
            # Load base LoRA (anchor1) into model
            load_anchor_lora(model, checkpoint1_path, args.model_type)

            # Set combination to size-2 so total_r=2r
            model.set_anchor_combinations([(anchor1_idx, anchor2_idx)])

            # Load other LoRA (anchor2) into stacked buffers for dynamic concat
            checkpoint2 = load_checkpoint(checkpoint2_path, args.model_type, map_location="cuda")
            if hasattr(model, 'load_other_lora_into_stacked'):
                model.load_other_lora_into_stacked(checkpoint2)
            else:
                print("Warning: model lacks load_other_lora_into_stacked; other LoRA may not be concatenated")

            # Initialize domix bridge block-diagonal from pretrained per-anchor bridges when requested
            if anchor_bridge_paths is not None:
                model.load_pretrained_bridge_matrices(anchor_bridge_paths, [(anchor1_idx, anchor2_idx)])
            else:
                print("Using random initialization for DoMIX bridge matrices (pair mode)...")
        else:
            # Original behavior: load single anchor checkpoint
            if args.model_type == "hf_standard":
                # For HF standard models, use PEFT format (directory with adapter_model.safetensors)
                checkpoint_path = os.path.join(args.anchor_path, f'user_{user["user_id"]}')
            else:
                checkpoint_path = os.path.join(args.anchor_path, f'user_{user["user_id"]}/lora_ckpt.pt')
            print(f"Loading LoRA checkpoint from: {checkpoint_path}")
            
            load_anchor_lora(model, checkpoint_path, args.model_type)
        
        # if args.gate_reset:
        model.reset_gate_parameters()

        # If use_bridge is not "none" and not using DoMIX, optionally train bridge matrices with gate
        if args.use_bridge != "none" and not args.use_domix:
            if args.train_bridge_with_gate:
                model.set_gate_and_bridge_trainable()
            else:
                model.set_gate_trainable()
        else:
            model.set_gate_trainable()
        model.print_trainable_params()
        # Build training data list
        if args.use_domix and anchor_combinations is not None:
            # Interleave two users' samples for stronger balance
            half1 = max(1, args.recent_k // 2)
            half2 = max(1, args.recent_k - half1)

            def _interleave_lists(a, b):
                out = []
                la, lb = len(a), len(b)
                m = max(la, lb)
                for i in range(m):
                    if i < la:
                        out.append(a[i])
                    if i < lb:
                        out.append(b[i])
                return out

            if combination_id:
                # We are in DoMIX combination mode; interleave user1 and user2
                dl1 = process_train_data(user1, recent_k_override=half1)
                dl2 = process_train_data(user2, recent_k_override=half2)
                data_list = _interleave_lists(dl1, dl2)
            else:
                data_list = process_train_data(user)
        else:
            data_list = process_train_data(user)

        tokenizer_for_dataset = args.hf_model_path if args.model_type == "hf_standard" else args.tokenizer_path
        dataset_train = InstructionDataset(
            data_list=data_list, tokenizer_path=tokenizer_for_dataset, max_tokens=args.max_seq_len, model_type=args.model_type
        )
    
        # sampler_train = torch.utils.data.RandomSampler(dataset_train)

        # os.makedirs(args.log_dir, exist_ok=True)
        # log_writer = SummaryWriter(log_dir=args.log_dir)
        # else:
        log_writer = None

        data_loader_train = torch.utils.data.DataLoader(
            dataset_train,
            # sampler=sampler_train,
            shuffle=True,
            batch_size=args.batch_size,
            # num_workers=args.num_workers,
            # pin_memory=args.pin_mem,
            drop_last=False,
            generator=torch.Generator(device='cuda'),
            collate_fn=partial(collate_fn, max_length=args.max_seq_len, model_type=args.model_type),
        )

        # following timm: set wd as 0 for bias and norm layers
        param_groups = optim_factory.param_groups_weight_decay(model, args.weight_decay)
        # optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))

        # loss_scaler = NativeScaler()

        args.cur_step = 0
        try:
            print(f"Start training for {args.max_step} steps")
        except:
            print(f"Start training for {args.epochs} epochs")
        start_time = time.time()
        
        # for epoch in range(args.epochs):
        epoch = 0

        while args.cur_step < args.max_step:
            train_stats = train_one_epoch(
                model, data_loader_train, optimizer, device, epoch, None, log_writer=log_writer, args=args
            )
            epoch += 1
            
            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                "epoch": epoch,
                "user_id": user['user_id'],
                "user_idx": idx,
                # **{f"val_{k}": v for k, v in val_stats.items()},
            }

            # training loss를 더 명확한 이름으로 추가
            if 'closs' in train_stats:
                log_stats['training_loss'] = train_stats['closs']
                log_stats['learning_rate'] = train_stats.get('lr', 0.0)

            if args.output_dir:
                if log_writer is not None:
                    log_writer.flush()
                with open(os.path.join(user_out_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                    f.write(json.dumps(log_stats) + "\n")

        os.makedirs(user_out_dir, exist_ok=True)
        
        # Save checkpoint based on model type
        if args.model_type == "hf_standard":
            # For HuggingFace models, use PEFT format (adapter_model.safetensors, adapter_config.json)
            # Note: gate parameters are included in the PEFT adapter if they're part of the model
            model.save_pretrained(user_out_dir)
            print(f"✓ Saved PEFT adapter to: {user_out_dir}")
            
            # Also save gate parameters separately in safetensors format
            try:
                from safetensors.torch import save_file
                gate_dict = model.gate_state_dict()
                if gate_dict:
                    gate_safetensors_path = os.path.join(user_out_dir, 'gate_ckpt.safetensors')
                    save_file(gate_dict, gate_safetensors_path)
                    print(f"✓ Saved gate parameters to: {gate_safetensors_path}")
            except Exception as e:
                print(f"Warning: failed to save gate_ckpt.safetensors: {e}")
            
            # Save DoMIX bridge matrix in safetensors format (if using DoMIX)
            # Note: DoMIX parameters (domix_bridge_matrix, lora_Bs_cat) are already included in save_pretrained
            if args.use_domix:
                try:
                    from safetensors.torch import save_file
                    domix_bridge_dict = model.domix_bridge_state_dict()
                    if domix_bridge_dict:  # Only save if there are DoMIX bridge parameters
                        domix_bridge_safetensors_path = os.path.join(user_out_dir, 'domix_bridge_ckpt.safetensors')
                        save_file(domix_bridge_dict, domix_bridge_safetensors_path)
                        print(f"✓ Saved DoMIX bridge matrix to {domix_bridge_safetensors_path}")
                except Exception as e:
                    print(f"Warning: failed to save domix_bridge_ckpt.safetensors at {user_out_dir}: {e}")
        else:
            # Legacy LLaMA-2: save as .pt file
            torch.save(model.gate_state_dict(), os.path.join(user_out_dir, 'gate_ckpt.pt'))
            print(f"✓ Saved gate checkpoint to: {os.path.join(user_out_dir, 'gate_ckpt.pt')}")
            
            # Save DoMIX bridge matrix only (if using DoMIX)
            if args.use_domix:
                try:
                    domix_bridge_dict = model.domix_bridge_state_dict()
                    if domix_bridge_dict:  # Only save if there are DoMIX bridge parameters
                        torch.save(domix_bridge_dict, os.path.join(user_out_dir, 'domix_bridge_ckpt.pt'))
                        print(f"Saved DoMIX bridge matrix to {user_out_dir}/domix_bridge_ckpt.pt")
                except Exception as e:
                    print(f"Warning: failed to save domix_bridge_ckpt.pt at {user_out_dir}: {e}")
    
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print("Training time {}".format(total_time_str))


if __name__ == "__main__":

    # args = get_args_parser()
    # args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
