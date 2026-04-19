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
import copy
import datetime
import json
import logging
import os
import time
from pathlib import Path

# Suppress "Setting pad_token_id to eos_token_id for open-end generation" during inference
logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)
from rank_bm25 import BM25Okapi
from functools import partial
from utils import split_batch, get_first_k_tokens, name2taskid
from utils import extract_citation_title, extract_option, extract_movie, extract_news_cat, extract_news_headline, extract_product_review, extract_scholarly_title, extract_tweet_paraphrasing

import numpy as np
# import timm.optim.optim_factory as optim_factory
import torch
import torch.backends.cudnn as cudnn
from engine_finetuning import train_one_epoch, val_one_epoch, load_model, load_generator_from_raw, load_generator_from_trained
from torch.utils.data import Dataset

from llama import Tokenizer
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_flash_sdp(True)
from tqdm import trange, tqdm
import os


class InstructionDataset(Dataset):
    def __init__(self, data_list, tokenizer_path, max_tokens=2048, model_type="llama"):
        self.ann = data_list

        self.max_words = max_tokens
        self.model_type = model_type
        if model_type == "hf_standard":
            # HuggingFace standard models (Gemma/LLaMA-3/Qwen/etc.)
            try:
                from transformers import AutoTokenizer
            except ImportError:
                raise ImportError("transformers is required for HF standard models. pip install transformers")
            self.tokenizer1 = AutoTokenizer.from_pretrained(tokenizer_path)
            if self.tokenizer1.pad_token is None:
                self.tokenizer1.pad_token = self.tokenizer1.eos_token
        elif model_type == "llama":
            # Legacy LLaMA-2
            tokenizer = Tokenizer(model_path=tokenizer_path + "/tokenizer.model")
            self.tokenizer1 = tokenizer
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
        else:
            # HuggingFace standard tokenization with proper special tokens handling
            # Use tokenizer() instead of encode() for consistency with inference
            ids_prompt = self.tokenizer1(
                prompt, 
                return_tensors="pt",
                add_special_tokens=True,  # Let tokenizer handle special tokens
                truncation=True,
                max_length=self.max_words
            )["input_ids"][0]
            ids_example = self.tokenizer1(
                example,
                return_tensors="pt", 
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_words
            )["input_ids"][0]
            prompt = ids_prompt
            example = ids_example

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
    
    # For HuggingFace standard models, use -100 for ignore_index
    # For legacy LLaMA-2, use 0
    if model_type == "hf_standard":
        # Convert -1 (prompt part) and padding to -100 (HuggingFace ignore_index)
        padded_labels[padded_labels == -1] = -100
        padded_labels[~label_masks] = -100
    else:
        # Legacy LLaMA-2 style: use 0 for padding
        padded_labels[~label_masks] = 0

    example_masks = example_masks.float()
    label_masks = label_masks.float()

    # Return attention_mask for HuggingFace models
    return padded_examples, padded_labels, example_masks


def get_args_parser():
    parser = argparse.ArgumentParser("MAE pre-training", add_help=False)
    parser.add_argument(
        "--batch_size",
        default=6,
        type=int,
        help="Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus",
    )
    parser.add_argument("--epochs", default=3, type=int)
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
    parser.add_argument("--lora_alpha", type=int, default=16, help="lora alpha parameter for scaling")

    # Optimizer parameters
    parser.add_argument("--weight_decay", type=float, default=0.01, help="weight decay")

    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate (absolute lr)")
    parser.add_argument("--clip", type=float, default=0.3, help="gradient clipping")

    parser.add_argument(
        "--min_lr", type=float, default=0.0, metavar="LR", help="lower lr bound for cyclic schedulers that hit 0"
    )


    # Dataset parameters
    parser.add_argument("--train_data_path", default=None, type=str, help="path to training dataset JSON file (default: ./data/{task_name}/user_base_LLM.json)")
    parser.add_argument("--test_data_path", default=None, type=str, help="path to test dataset JSON file (default: ./data/{task_name}/test_100/user_test_100.json)")

    parser.add_argument("--output_dir", default="./output/profile_task-base_LLM", help="path where to save, empty for no saving")

    parser.add_argument("--log_dir", default="./output", help="path where to tensorboard log")
    parser.add_argument("--device", default="cuda", help="device to use for training / testing")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--lora_ckpt", default=None, help="resume lora from checkpoint")
    parser.add_argument("--lora_ckpt_list", default=None, nargs='+', help="list of LoRA checkpoints to merge sequentially (e.g., --lora_ckpt_list path1 path2). Merges in order: first LoRA is merged, then second LoRA is loaded and merged, etc.")
    parser.add_argument("--merge_loras", action='store_true', help='if True, merge all LoRAs from --lora_ckpt_list into base model before inference')
    parser.add_argument("--resume_from_ckpt", action='store_true', help='if True, continue training from lora_ckpt instead of resetting (requires --lora_ckpt)')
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

    parser.add_argument("--k_list", type=list, default=[1,2,4], help="top_p")
    parser.add_argument('--infer', default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument('--base_model_only', action='store_true', help='use base model only for inference (no LoRA)')
    parser.add_argument('--data_all', action='store_true', help='include user_anchor_candidate.json in training data')
    parser.add_argument('--max_train_samples', type=int, default=None, help='maximum number of training samples to use (None = use all samples)')
    parser.add_argument(
        "--max_train_samples_strategy",
        type=str,
        default="first",
        choices=["first", "random"],
        help="How to subsample when --max_train_samples is set. "
             "'first' uses the first N samples; 'random' draws N samples uniformly at random (seeded by --seed).",
    )

    return parser

args = get_args_parser()
args = args.parse_args()

# Set default paths if not provided
if args.test_data_path is None:
    args.test_data_path = f"./data/{args.task_name}/test_100/user_test_100.json"
if args.train_data_path is None:
    args.train_data_path = f"./data/{args.task_name}/user_base_LLM.json"
# Only set output_dir automatically if not specified via command line
if not hasattr(args, 'output_dir') or args.output_dir == "./output/profile_task-base_LLM":
    if args.data_all:
        args.output_dir = f"./output/{args.task_name}/task-base_LLM_all"
    else:
        args.output_dir = f"./output/{args.task_name}/task-base_LLM"

import random

with open(f'./data/{args.task_name}/profile-id2text.json', 'r') as f:
    all_profile = json.load(f)

def process_train_data(data, args, k=1):

    train_data = []
    if args.task_name == "movie_tagging":
        extract_article = extract_movie
    elif args.task_name == "news_categorize":
        extract_article = extract_news_cat
    elif args.task_name == "news_headline":
        extract_article = extract_news_headline
    elif args.task_name == "product_rating":
        extract_article = extract_product_review
    elif args.task_name == "scholarly_title":
        extract_article = extract_scholarly_title
    elif args.task_name == "tweet_paraphrase":
        extract_article = extract_tweet_paraphrasing
    elif args.task_name == "citation":
        extract_article = extract_citation_title
    
    # Load prompt template (unified for all models)
    prompt_file = './prompt/prompt.json'
    
    with open(prompt_file, 'r') as f:
        prompt_template = json.load(f)

    #  augment query
    for i in tqdm(range(len(data))):
        
        # Get user profile, use empty string if not found in all_profile
        user_profile = all_profile.get(str(data[i]['user_id']), "")

        # if k > 0:
        for idx, q in enumerate(data[i]['query']):
            # k = random.sample([1,2,4], 1)[0]
            # for k in k_list:
            
            if args.task_name == "citation":
                question = q['input']
                article = extract_citation_title(question)
                option1, option2 = extract_option(question, 1), extract_option(question, 2)
                
                # Limit article length for citation task too
                article = get_first_k_tokens(article, 768) if article else ""

                prompt = prompt_template[args.task_name]['prompt'].format(article, option1, option2)
                full_prompt = prompt_template[args.task_name]['full_prompt'].format(article, option1, option2, q['gold'])
            else:
                article = get_first_k_tokens(extract_article(q['input']), 768)
                prompt = prompt_template[args.task_name]['prompt'].format(article)
                full_prompt = prompt_template[args.task_name]['full_prompt'].format(get_first_k_tokens(extract_article(q['input']), 768), q['gold'])


            visible_history_list = data[i]['profile']
            
            # Filter out empty profile items (e.g., {}) to avoid KeyError in format()
            visible_history_list = [p for p in visible_history_list if p and len(p) > 0]

            for p in visible_history_list:
                for key, value in p.items():
                    p[key] = get_first_k_tokens(p[key], 368)

            # Handle empty history list
            if visible_history_list:
                history_list = [prompt_template[args.task_name]['retrieval_history'].format(**p) for p in visible_history_list]
                tokenized_corpus = [doc.split(" ") for doc in history_list]
                bm25 = BM25Okapi(tokenized_corpus)
                
                tokenized_query = prompt_template[args.task_name]["retrieval_query_wokey"].format(article).split(' ')
                retrieved_history = bm25.get_top_n(tokenized_query, history_list, n=1)
                history_string = "".join(retrieved_history)
            else:
                # No history available
                history_string = ""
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

    return train_data



def process_profile_test_data(data, batch_size, k_list, args):
    out_list = []
    test_question_list = [] 
    question_id_list = []
    user_id_list = []  # Add user ID list
    retrieval_test_question_list = [[] for _ in range(len(k_list))]

    if args.task_name == "movie_tagging":
        extract_article = extract_movie
    elif args.task_name == "news_categorize":
        extract_article = extract_news_cat
    elif args.task_name == "news_headline":
        extract_article = extract_news_headline
    elif args.task_name == "product_rating":
        extract_article = extract_product_review
    elif args.task_name == "scholarly_title":
        extract_article = extract_scholarly_title
    elif args.task_name == "tweet_paraphrase":
        extract_article = extract_tweet_paraphrasing
    elif args.task_name == "citation":
        extract_article = extract_citation_title

    # Load prompt template (unified for all models)
    prompt_file = './prompt/prompt.json'
    
    with open(prompt_file, 'r') as f:
        prompt_template = json.load(f)
        
    for user in data:
        # Get user profile, use empty string if not found in all_profile
        user_profile = all_profile.get(str(user['user_id']), "")
        # if k==0:
        for q in user['query']:

            if args.task_name == 'citation':
                test_question = q['input']
                test_article = extract_citation_title(test_question)
                option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                # Limit article length for citation task too
                test_article = get_first_k_tokens(test_article, 768) if test_article else ""
                test_prompt = prompt_template[args.task_name]['prompt'].format(test_article, option1, option2)
            else:
                test_question = q['input']
                test_article = extract_article(test_question)
                test_prompt =  prompt_template[args.task_name]['prompt'].format(test_article)

            test_prompt = f'### User Profile:\n{user_profile}\n\n' + test_prompt

            test_question_list.append(test_prompt)
            question_id_list.append(q['id'])
            user_id_list.append(str(user['user_id']))  # Add user ID

            # test_question = q['input']
            # test_article = extract_article(test_question)
            # test_prompt = '### User Profile:\n{}\n\n### User Instruction:\nWhich tag does this movie relate to among the following tags? Just answer with the tag name without further explanation. tags: [sci-fi, based on a book, comedy, action, twist ending, dystopia, dark comedy, classic, psychology, fantasy, romance, thought-provoking, social commentary, violence, true story]\nDescription: {} Tag:'.format(user_profile, test_article)
            # test_question_list.append(test_prompt)
            # question_id_list.append(q['id'])

        # elif k>0:
        visible_history_list = user['profile']
        for p in visible_history_list:
            for key, value in p.items():
                p[key] = get_first_k_tokens(p[key], 368)

        history_list = [prompt_template[args.task_name]['retrieval_history'].format(**p) for p in visible_history_list]

        tokenized_corpus = [doc.split(" ") for doc in history_list]
        bm25 = BM25Okapi(tokenized_corpus)

        for idx, k in enumerate(k_list):
            for q in user['query']:
                test_question = q['input']
                test_article = extract_article(test_question)

                tokenized_query = prompt_template[args.task_name]['retrieval_query_wokey'].format(test_article).split(" ")
                retrieved_history = bm25.get_top_n(tokenized_query, history_list, n=k)
            
                history_string = "".join(retrieved_history)

                if args.task_name == 'citation':
                    option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                    test_prompt = prompt_template[args.task_name]['prompt'].format(test_article, option1, option2)
                else:
                    test_prompt = prompt_template[args.task_name]['prompt'].format(test_article)
                
                test_prompt = f'### User History:\n{history_string}\n\n' + test_prompt

                test_prompt = f'### User Profile:\n{user_profile}\n\n' + test_prompt

                retrieval_test_question_list[idx].append(test_prompt)
                # question_id_list.append(q['id'])
        

    test_batch_list = split_batch(test_question_list, batch_size)
    out_list.append(test_batch_list)

    for i, k in enumerate(k_list):
        out_list.append(split_batch(retrieval_test_question_list[i], batch_size))

    all_test_question_list = [test_question_list] + retrieval_test_question_list

    return out_list, question_id_list, user_id_list, all_test_question_list



def process_test_data(data, batch_size, k_list, args):
    out_list = []
    test_question_list = [] 
    question_id_list = []
    user_id_list = []  # Add user ID list
    retrieval_test_question_list = [[] for _ in range(len(k_list))]

    if args.task_name == "movie_tagging":
        extract_article = extract_movie
    elif args.task_name == "news_categorize":
        extract_article = extract_news_cat
    elif args.task_name == "news_headline":
        extract_article = extract_news_headline
    elif args.task_name == "product_rating":
        extract_article = extract_product_review
    elif args.task_name == "scholarly_title":
        extract_article = extract_scholarly_title
    elif args.task_name == "tweet_paraphrase":
        extract_article = extract_tweet_paraphrasing
    elif args.task_name == "citation":
        extract_article = extract_citation_title

    # Load prompt template (unified for all models)
    prompt_file = './prompt/prompt.json'
    
    with open(prompt_file, 'r') as f:
        prompt_template = json.load(f)
        
    for user in data:
        # Get user profile, use empty string if not found in all_profile
        user_profile = all_profile.get(str(user['user_id']), "")
        # if k==0:
        for q in user['query']:

            if args.task_name == 'citation':
                test_question = q['input']
                test_article = extract_citation_title(test_question)
                option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                # Limit article length for citation task too
                test_article = get_first_k_tokens(test_article, 768) if test_article else ""
                test_prompt = prompt_template[args.task_name]['prompt'].format(test_article, option1, option2)
            else:
                test_question = q['input']
                test_article = extract_article(test_question)
                test_prompt =  prompt_template[args.task_name]['prompt'].format(test_article)

            # test_prompt = f'### User Profile:\n{user_profile}\n\n' + test_prompt

            test_question_list.append(test_prompt)
            question_id_list.append(q['id'])
            user_id_list.append(str(user['user_id']))  # Add user ID

            # test_question = q['input']
            # test_article = extract_article(test_question)
            # test_prompt = '### User Profile:\n{}\n\n### User Instruction:\nWhich tag does this movie relate to among the following tags? Just answer with the tag name without further explanation. tags: [sci-fi, based on a book, comedy, action, twist ending, dystopia, dark comedy, classic, psychology, fantasy, romance, thought-provoking, social commentary, violence, true story]\nDescription: {} Tag:'.format(user_profile, test_article)
            # test_question_list.append(test_prompt)
            # question_id_list.append(q['id'])

        # elif k>0:
        visible_history_list = user['profile']
        for p in visible_history_list:
            for key, value in p.items():
                p[key] = get_first_k_tokens(p[key], 368)

        history_list = [prompt_template[args.task_name]['retrieval_history'].format(**p) for p in visible_history_list]

        tokenized_corpus = [doc.split(" ") for doc in history_list]
        bm25 = BM25Okapi(tokenized_corpus)

        for idx, k in enumerate(k_list):
            for q in user['query']:
                test_question = q['input']
                test_article = extract_article(test_question)

                tokenized_query = prompt_template[args.task_name]['retrieval_query_wokey'].format(test_article).split(" ")
                retrieved_history = bm25.get_top_n(tokenized_query, history_list, n=k)
            
                history_string = "".join(retrieved_history)

                if args.task_name == 'citation':
                    option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                    test_prompt = prompt_template[args.task_name]['prompt'].format(test_article, option1, option2)
                else:
                    test_prompt = prompt_template[args.task_name]['prompt'].format(test_article)
                
                test_prompt = f'### User History:\n{history_string}\n\n' + test_prompt

                # test_prompt = f'### User Profile:\n{user_profile}\n\n' + test_prompt

                retrieval_test_question_list[idx].append(test_prompt)
                # question_id_list.append(q['id'])
        

    test_batch_list = split_batch(test_question_list, batch_size)
    out_list.append(test_batch_list)

    for i, k in enumerate(k_list):
        out_list.append(split_batch(retrieval_test_question_list[i], batch_size))

    all_test_question_list = [test_question_list] + retrieval_test_question_list

    return out_list, question_id_list, user_id_list, all_test_question_list



def merge_multiple_loras(model, lora_paths, model_type="llama", hf_model_path=None, lora_alpha=16):
    """
    Merge multiple LoRAs sequentially into the base model.
    
    Args:
        model: Model with or without LoRA
        lora_paths: List of LoRA checkpoint paths to merge in order
        model_type: "llama" or "hf_standard"
        hf_model_path: Path to base HuggingFace model (needed for reloading after merge)
        lora_alpha: LoRA alpha parameter
    
    Returns:
        Model with all LoRAs merged into base weights
    """
    from peft import PeftModel
    from pathlib import Path
    
    print("\n" + "="*80)
    print(f"MERGING {len(lora_paths)} LORAs SEQUENTIALLY")
    print("="*80)
    
    for i, lora_path in enumerate(lora_paths):
        print(f"\n[{i+1}/{len(lora_paths)}] Processing LoRA: {lora_path}")
        
        # Check if model is already merged (not a PeftModel)
        model_ref = model.model if hasattr(model, 'model') else model
        
        # Check if LoRA path exists
        adapter_path = Path(lora_path)
        if not adapter_path.exists():
            raise FileNotFoundError(f"LoRA checkpoint not found: {lora_path}")
        
        if model_type == "hf_standard":
            # For HF models, use PeftModel.from_pretrained to load adapter
            # This works whether the model is already a PeftModel or not
            
            # Get the base model (if it's a PeftModel, get the base; otherwise use as-is)
            if isinstance(model_ref, PeftModel):
                # If already a PeftModel, merge it first to get base model
                print(f"  → Merging previous LoRA into base model...")
                merged_model = model_ref.merge_and_unload()
                model.model = merged_model
                model_ref = merged_model
            
            # Now model_ref is the base model (not PeftModel)
            base_model = model_ref
            
            # Load adapter using PEFT
            print(f"  → Loading PEFT adapter from: {adapter_path}")
            peft_model = PeftModel.from_pretrained(
                base_model,
                str(adapter_path),
                adapter_name=f"temp_adapter_{i}"
            )
            
            # Update wrapper's model reference to PeftModel
            model.model = peft_model
            
            # For the last LoRA, we'll merge it; for intermediate ones, we merge immediately
            if i == len(lora_paths) - 1:
                # Last LoRA: merge it
                print(f"  → Merging final LoRA into base model...")
                merged_model = peft_model.merge_and_unload()
                model.model = merged_model
            else:
                # Intermediate LoRA: merge immediately to prepare for next one
                print(f"  → Merging LoRA into base model...")
                merged_model = peft_model.merge_and_unload()
                model.model = merged_model
                
        else:
            # For LLaMA-2 models, we need to load LoRA into model first, then merge
            # Load LoRA state dict
            lora_path_obj = Path(lora_path)
            if lora_path_obj.suffix == '.pt':
                print(f"  → Loading LoRA from .pt file: {lora_path}")
                lora_state = torch.load(str(lora_path), map_location='cpu')
                
                # Load LoRA weights into model
                # For LLaMA-2, we need to manually set the LoRA weights
                # This is complex, so we'll use a simpler approach:
                # Load the model with this LoRA, then merge
                from engine_finetuning import load_model
                
                # Get model paths from args (we'll need to pass these)
                print(f"  → Note: LLaMA-2 sequential merge - loading LoRA into model...")
                # For LLaMA-2, we need the model path to reload
                # This is a limitation - we need to reload the model with each LoRA
                # For now, we'll raise an error and suggest using HF models
                raise NotImplementedError(
                    "Sequential LoRA merge for LLaMA-2 is not fully implemented. "
                    "Please use HuggingFace models (--model_type hf_standard) for multi-LoRA merging."
                )
            else:
                raise ValueError(f"LLaMA-2 models require .pt format LoRA, got: {lora_path}")
    
    print("\n" + "="*80)
    print(f"✓ SUCCESSFULLY MERGED {len(lora_paths)} LORAs")
    print("="*80 + "\n")
    
    return model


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
    
    with open(args.train_data_path, 'r') as f:
        train_user_data = json.load(f)
    
    # Add user_anchor_candidate.json data to training data if --data_all is specified
    if args.data_all:
        anchor_data_path = f"./data/{args.task_name}/user_anchor_candidate.json"
        try:
            with open(anchor_data_path, 'r') as f:
                anchor_user_data = json.load(f)
            train_user_data.extend(anchor_user_data)
            print(f"Added {len(anchor_user_data)} anchor candidate users to training data")
        except FileNotFoundError:
            print(f"Warning: {anchor_data_path} not found, skipping anchor candidate data")
    
    # define the model
    # Use base model only if --base_model_only is specified
    use_lora = args.w_lora and not args.base_model_only
    
    # Handle multiple LoRA merge case
    if args.merge_loras and args.lora_ckpt_list:
        # For merging multiple LoRAs, load base model first (no LoRA)
        # First LoRA will be loaded in merge_multiple_loras function
        lora_path = None
        use_lora = False  # Start with base model
        print("="*80)
        print("MULTIPLE LoRA MERGE MODE")
        print(f"Will merge {len(args.lora_ckpt_list)} LoRAs: {args.lora_ckpt_list}")
        print("="*80)
    else:
        # Single LoRA or no LoRA
        lora_path = None if args.base_model_only else args.lora_ckpt
    
    if args.base_model_only:
        print("="*80)
        print("USING BASE MODEL ONLY (NO LoRA)")
        print("="*80)
    
    if args.model_type == "hf_standard":
        # HuggingFace standard models (Gemma/LLaMA-3/Qwen/etc.)
        model = load_model(
            ckpt_dir=args.hf_model_path,
            tokenizer_path=args.hf_model_path,
            max_seq_len=args.max_seq_len,
            max_batch_size=args.batch_size,
            lora_path=lora_path,
            w_lora=use_lora,
            grad_ckpt=args.grad_ckpt,
            lora_alpha=args.lora_alpha
        )
    else:
        # Legacy LLaMA-2
        model = load_model(
            ckpt_dir=args.llama_model_path,
            tokenizer_path=args.tokenizer_path,
            max_seq_len=args.max_seq_len,
            max_batch_size=args.batch_size,
            lora_path=lora_path,
            w_lora=use_lora,
            grad_ckpt=args.grad_ckpt,
            lora_alpha=args.lora_alpha
        )

    model.to(device)
    model.print_trainable_params()
    
    # Merge multiple LoRAs if requested
    if args.merge_loras and args.lora_ckpt_list:
        hf_model_path = args.hf_model_path if args.model_type == "hf_standard" else None
        model = merge_multiple_loras(model, args.lora_ckpt_list, model_type=args.model_type, 
                                     hf_model_path=hf_model_path, lora_alpha=args.lora_alpha)
        model.to(device)
        print("✓ All LoRAs merged. Model ready for inference.")

    # print("Model = %s" % str(model))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)

    # if args.distributed:
    #     model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
    #     model_without_ddp = model.module


    out_dir = args.output_dir #os.path.join(args.output_dir, 'base_LLM')
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    # Create output subdirectory for inference results
    output_subdir = os.path.join(out_dir, 'output')
    Path(output_subdir).mkdir(parents=True, exist_ok=True)

    if not args.infer:
        # Only reset LoRA parameters if not resuming from checkpoint
        if args.resume_from_ckpt:
            if args.lora_ckpt is None:
                raise ValueError("--resume_from_ckpt requires --lora_ckpt to be specified")
            print(f"Resuming training from checkpoint: {args.lora_ckpt}")
            print("  → LoRA parameters will NOT be reset (continuing from loaded checkpoint)")
        else:
            print("Starting fresh training (resetting LoRA parameters)")
            model.reset_lora_parameters()

        # following timm: set wd as 0 for bias and norm layers
        # param_groups = optim_factory.param_groups_weight_decay(model_without_ddp, args.weight_decay)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
        # loss_scaler = NativeScaler()


        print(f"Start training for {args.epochs} epochs")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Process training data once before epoch loop
        data_list = process_train_data(train_user_data, args)
        
        # Limit number of training samples if --max_train_samples is specified
        # Use the first max_train_samples (reuse the same samples across all epochs)
        if args.max_train_samples is not None and args.max_train_samples > 0:
            original_count = len(data_list)
            if original_count > args.max_train_samples:
                if getattr(args, "max_train_samples_strategy", "first") == "random":
                    # Deterministic given np.random.seed(args.seed) already set above
                    sampled_idx = np.random.choice(original_count, size=args.max_train_samples, replace=False)
                    data_list = [data_list[i] for i in sampled_idx.tolist()]
                    print(
                        f"Limited training samples to {len(data_list)} (from {original_count} total samples) "
                        f"using strategy=random"
                    )
                else:
                    data_list = data_list[:args.max_train_samples]
                    print(
                        f"Limited training samples to {len(data_list)} (from {original_count} total samples) "
                        f"using strategy=first"
                    )
            else:
                print(f"Using all {len(data_list)} training samples (requested {args.max_train_samples})")
        
        start_time = time.time()
        for epoch in trange(args.epochs):

            if args.model_type == "hf_standard":
                tokenizer_for_dataset = args.hf_model_path
            else:
                tokenizer_for_dataset = args.tokenizer_path
            
            dataset_train = InstructionDataset(
                data_list=data_list, tokenizer_path=tokenizer_for_dataset, max_tokens=args.max_seq_len, model_type=args.model_type
            )

            log_writer = None

            # Create a custom sampler that handles CUDA generator properly
            indices = torch.randperm(len(dataset_train), device='cuda').cpu().numpy()
            sampler = torch.utils.data.SubsetRandomSampler(indices)
            
            data_loader_train = torch.utils.data.DataLoader(
                dataset_train,
                sampler=sampler,
                batch_size=args.batch_size,
                # num_workers=args.num_workers,
                # pin_memory=args.pin_mem,
                drop_last=False,
                collate_fn=partial(collate_fn, max_length=args.max_seq_len, model_type=args.model_type),
            )
            

            train_stats = train_one_epoch(
                model, data_loader_train, optimizer, device, epoch, None, log_writer=log_writer, args=args
            )

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                "epoch": epoch,
            }
            
            # training loss를 더 명확한 이름으로 추가
            if 'closs' in train_stats:
                log_stats['training_loss'] = train_stats['closs']
                log_stats['learning_rate'] = train_stats.get('lr', 0.0)

            if args.output_dir:
                if log_writer is not None:
                    log_writer.flush()
                with open(os.path.join(out_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                    f.write(json.dumps(log_stats) + "\n")

        # Save LoRA checkpoint
        # For HuggingFace standard models, use PEFT format (adapter_model.safetensors, adapter_config.json)
        # For legacy LLaMA-2 models, use .pt format (backward compatibility)
        if args.model_type == "hf_standard":
            # Use HuggingFace PEFT standard save_pretrained method
            model.save_pretrained(out_dir)
            print(f"✓ Saved PEFT adapter to: {out_dir}")
        else:
            # Legacy LLaMA-2: save as .pt file
            torch.save(model.lora_state_dict(), os.path.join(out_dir, 'lora_ckpt.pt'))
            print(f"✓ Saved LoRA checkpoint to: {os.path.join(out_dir, 'lora_ckpt.pt')}")

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print("Training time {}".format(total_time_str))
        


    # Inference stage
    model.eval()
    model.train(False)

    # Check if this is a HuggingFace standard model or legacy LLaMA model
    is_hf_standard = hasattr(model, 'config') and hasattr(model.config, 'model_type')
    
    if is_hf_standard:
        print("Using HuggingFace standard model for inference")
        # For HF standard models, we'll use the model directly with generate method
        generator = model
    else:
        print("Using LLaMA model for inference")
        generator = load_generator_from_trained(model, args.tokenizer_path)

    with open(args.test_data_path, 'r') as f:
        test_data = json.load(f)

    test_batch_list, test_id_list, test_user_id_list, test_question_list = process_test_data(test_data, batch_size=args.batch_size, k_list=args.k_list, args=args)

    
    name_list = ['NP'] + args.k_list

    for idx, setting in enumerate(test_batch_list):
        all_results = []
        pred_all = []
        with torch.no_grad():
            for batch in tqdm(setting):
                if is_hf_standard:
                    # Use Gemma's standard generate method
                    # Convert text batch to tensor input_ids for no-profile inference
                    if isinstance(batch, list):
                        # batch is list of text strings, need to tokenize
                        # Use same tokenization as training for consistency
                        encoded = generator._hf_tokenizer(
                            batch, 
                            return_tensors="pt", 
                            padding=True, 
                            truncation=True,
                            add_special_tokens=True  # Consistent with training
                        )
                        input_ids = encoded["input_ids"].to(generator.device)
                        attention_mask = encoded["attention_mask"].to(generator.device)
                    else:
                        # batch is already tensor
                        input_ids = batch
                        attention_mask = None
                    
                    # Generate and extract only new tokens
                    full_sequences = generator.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,  # Use attention_mask
                        max_new_tokens=args.max_gen_len,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        do_sample=True,
                        pad_token_id=getattr(generator.config, 'pad_token_id', None),
                        eos_token_id=getattr(generator.config, 'eos_token_id', None)
                    )
                    
                    # Extract only the newly generated tokens (skip input tokens)
                    input_length = input_ids.shape[1]
                    new_sequences = full_sequences[:, input_length:]
                    
                    # Convert only new tokens to text
                    results = [generator._hf_tokenizer.decode(seq, skip_special_tokens=True) for seq in new_sequences]
                else:
                    # Use LLaMA's generate method
                    results = generator.generate(batch, max_gen_len=args.max_gen_len, temperature=args.temperature, top_p=args.top_p)
                all_results += results
                print(results)
            
        for i in range(len(all_results)):
            if is_hf_standard:
                # No post-processing: keep raw generated text (trim whitespace only)
                output = all_results[i].strip()
            else:
                # Legacy LLaMA-2 behavior: strip the prompt from the concatenated output
                output = all_results[i].replace(test_question_list[idx][i], "")
            
            pred_all.append({
                "id": test_id_list[i],
                "user_id": test_user_id_list[i],  # Add user ID
                "output": output,
                })
        
        output_file = {
            'task': name2taskid[args.task_name],
            'golds': pred_all,
        }
            
        with open(os.path.join(out_dir, './output/output-task-k{}-no-profile.json'.format(name_list[idx])), 'w') as f:
            json.dump(output_file, f, indent=4)


    # Clear memory between inference runs to prevent Dynamo cache issues
    if is_hf_standard:
        from engine_finetuning import clear_torch_cache
        print("Clearing PyTorch cache between inference runs...")
        clear_torch_cache()
    
    test_batch_list, test_id_list, test_user_id_list, test_question_list = process_profile_test_data(test_data, batch_size=args.batch_size, k_list=args.k_list, args=args)
    name_list = ['NP'] + args.k_list

    for idx, setting in enumerate(test_batch_list):
        # Clear Dynamo cache before each inference run to prevent cache_size_limit errors
        if is_hf_standard:
            from engine_finetuning import clear_torch_cache
            clear_torch_cache()
        
        all_results = []
        pred_all = []
        with torch.no_grad():
            for batch in tqdm(setting):
                if is_hf_standard:
                    # Use Gemma's standard generate method
                    # Convert text batch to tensor input_ids for with-profile inference
                    if isinstance(batch, list):
                        # batch is list of text strings, need to tokenize for with-profile inference
                        # Use same tokenization as training for consistency
                        encoded = generator._hf_tokenizer(
                            batch, 
                            return_tensors="pt", 
                            padding=True, 
                            truncation=True,
                            add_special_tokens=True  # Consistent with training
                        )
                        input_ids = encoded["input_ids"].to(generator.device)
                        attention_mask = encoded["attention_mask"].to(generator.device)
                    else:
                        # batch is already tensor
                        input_ids = batch
                        attention_mask = None
                    
                    # Generate and extract only new tokens
                    full_sequences = generator.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,  # Use attention_mask
                        max_new_tokens=args.max_gen_len,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        do_sample=True,
                        pad_token_id=getattr(generator.config, 'pad_token_id', None),
                        eos_token_id=getattr(generator.config, 'eos_token_id', None)
                    )
                    
                    # Extract only the newly generated tokens (skip input tokens)
                    input_length = input_ids.shape[1]
                    new_sequences = full_sequences[:, input_length:]
                    
                    # Convert only new tokens to text
                    results = [generator._hf_tokenizer.decode(seq, skip_special_tokens=True) for seq in new_sequences]
                else:
                    # Use LLaMA's generate method
                    results = generator.generate(batch, max_gen_len=args.max_gen_len, temperature=args.temperature, top_p=args.top_p)
                all_results += results
                print(results)
            
        for i in range(len(all_results)):
            if is_hf_standard:
                # No post-processing: keep raw generated text (trim whitespace only)
                output = all_results[i].strip()
            else:
                # Legacy LLaMA-2 behavior: strip the prompt from the concatenated output
                output = all_results[i].replace(test_question_list[idx][i], "")
            
            pred_all.append({
                "id": test_id_list[i],
                "user_id": test_user_id_list[i],  # Add user ID
                "output": output,
                })
        
        output_file = {
            'task': name2taskid[args.task_name],
            'golds': pred_all,
        }
            
        with open(os.path.join(out_dir, './output/output-task-k{}-with-profile.json'.format(name_list[idx])), 'w') as f:
            json.dump(output_file, f, indent=4)

    
if __name__ == "__main__":

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
