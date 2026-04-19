import sys
import os
_prisp_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _prisp_root)
sys.path.insert(0, os.path.join(_prisp_root, 'util'))

# Disable Flash Attention BEFORE any imports to avoid CUDA version conflicts
import os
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
import time
from pathlib import Path
from functools import partial

import numpy as np
from rank_bm25 import BM25Okapi

from utils import split_batch, get_first_k_tokens, print_trainable_parameters, name2taskid
from utils import extract_citation_title, extract_option, extract_movie, extract_news_cat, extract_news_headline, extract_product_review, extract_scholarly_title, extract_tweet_paraphrasing

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from engine_finetuning import train_one_epoch, val_one_epoch, load_model, load_generator_from_raw, load_generator_from_trained
from torch.utils.data import Dataset

import bitsandbytes as bnb
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
# from transformers import pipeline, BitsAndBytesConfig
import transformers
from tqdm import trange, tqdm
from peft import LoraConfig, get_peft_model, PeftModel

parser = argparse.ArgumentParser(description="Parser for LoRA")
parser.add_argument('--model_name', type=str, default='meta-llama/Llama-2-7b-hf')
parser.add_argument('--model_type', default="hf_standard", type=str, choices=["llama", "hf_standard"], help="type of model to use: 'llama' (legacy LLaMA-2) or 'hf_standard' (Gemma/LLaMA-3/Qwen/etc.)")
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--k', type=int, default=0, help="deprecated: use k_list instead")
parser.add_argument('--k_list', type=list, default=[1, 2, 4], help="list of k values for history retrieval (default: [1, 2, 4])")
parser.add_argument('--max_step', type=int, default=5000)
parser.add_argument('--cut_off', type=int, default=2048)
parser.add_argument('--max_epoch', type=int, default=2)
parser.add_argument('--epochs', type=int, default=None, help="number of epochs (defaults to max_epoch if not set)")
parser.add_argument('--temperature', type=float, default=0.1)
parser.add_argument('--task_name', type=str, default='movie_tagging')
parser.add_argument('--add_profile', action='store_true', help="deprecated: profile is always used in inference")
parser.add_argument('--task_lora', type=str, default=None)
parser.add_argument('--max_new_tokens', type=int, default=10)
parser.add_argument('--max_gen_len', type=int, default=None, help="max generation length (defaults to max_new_tokens if not set)")
parser.add_argument('--lora_alpha', type=int, default=8, help="lora alpha parameter for scaling")
parser.add_argument('--recent_k', type=int, default=50, help="number of recent profile items to use for training (default: 50)")
parser.add_argument('--output_dir', type=str, default=None, help="output directory for saving models and results (default: output/{model_name_short}/OPPU/{task_name})")
parser.add_argument('--lr', type=float, default=1e-5, help="learning rate")
parser.add_argument('--weight_decay', type=float, default=1e-2, help="weight decay")
parser.add_argument('--clip', type=float, default=0.3, help="gradient clipping")
parser.add_argument('--accum_iter', type=int, default=1, help="gradient accumulation iterations")
parser.add_argument('--device', default="cuda", help="device to use")
parser.add_argument('--seed', default=0, type=int)
parser.add_argument('--top_p', type=float, default=0.9, help="top_p for generation")
parser.add_argument('--warmup_epochs', type=int, default=0, help="number of warmup epochs")
parser.add_argument('--min_lr', type=float, default=0.0, help="minimum learning rate")

args = parser.parse_args()
model_name = args.model_name
task_name = args.task_name
model_name_short = model_name.split('/')[-1]  # Extract model name for paths

# Set default output_dir if not provided
if args.output_dir is None:
    args.output_dir = f'output/{model_name_short}/OPPU/{task_name}'

# Create output directory if it doesn't exist
os.makedirs(args.output_dir, exist_ok=True)

# task_lora 경로가 지정되지 않았으면 task-base_LLM_all에서 가져오도록 설정
if args.task_lora is None:
    args.task_lora = f"./output/{args.task_name}/task-base_LLM_all"
batch_size = args.batch_size
k = args.k
# max_step = args.max_step
cutoff_len = args.cut_off
add_eos_token = False
max_epoch = args.max_epoch

# # 4 bit quantization inference  
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.float16,
#     bnb_4bit_use_double_quant=True,
#     max_memory=f'{int(torch.cuda.mem_get_info()[0]/1024**3)-2}GB'
# )

# 8-bit quantization inference
# bnb_config = BitsAndBytesConfig(
#     load_in_8bit=True,
#     bnb_8bit_quant_type="nf8",
#     bnb_8bit_compute_dtype=torch.float16,
#     bnb_8bit_use_double_quant=True,
#    max_memory=f'{int(torch.cuda.mem_get_info()[0]/1024**3)-2}GB'
# )

# 16-bit quantization inference
# bnb_config = BitsAndBytesConfig(
#     load_in_16bit=True,
#     bnb_16bit_quant_type="bf16",
#     bnb_16bit_compute_dtype=torch.bfloat16,
#     bnb_16bit_use_double_quant=True,
#     max_memory=f'{int(torch.cuda.mem_get_info()[0]/1024**3)-2}GB'
# )

tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")

# Ensure pad_token is set for padding; prefer existing eos/pad tokens from the tokenizer
if tokenizer.pad_token is None:
    if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    else:
        # Fallback: add a new pad token
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})


base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    # quantization_config=bnb_config,
    local_files_only=False,
    device_map='cuda',
    trust_remote_code=True,
    dtype=torch.bfloat16
)

base_model.resize_token_embeddings(len(tokenizer))

base_model.config.use_cache = False
base_model.config.pad_token_id = tokenizer.pad_token_id
base_model.config.eos_token_id = tokenizer.eos_token_id
base_model.config.bos_token_id = tokenizer.bos_token_id


from peft import prepare_model_for_kbit_training

base_model.gradient_checkpointing_enable()
base_model = prepare_model_for_kbit_training(base_model)



from peft import LoraConfig, get_peft_model 

peft_config = LoraConfig(
    r=8,
    lora_alpha=args.lora_alpha,
    target_modules=["q_proj", "v_proj"], # , "k_proj", "out_proj"
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

training_arguments = transformers.TrainingArguments(
    output_dir=args.output_dir,
    per_device_train_batch_size=batch_size,
    gradient_accumulation_steps=1,
    optim='adamw_torch',
    num_train_epochs=max_epoch,
    save_steps=1e9,
    logging_steps=50,
    learning_rate=1e-5,
    weight_decay=1e-2,
    bf16=True,
    max_grad_norm=0.3,
    # max_steps=max_step,
    warmup_ratio=0.1,
    group_by_length=True,
    lr_scheduler_type='linear',
    report_to='none',
)


with open(f"./data/{task_name}/test_100/user_test_100.json", 'r') as f:
    test_data = json.load(f)

# Load profile-id2text.json for profile lookup (always needed)
with open(f'./data/{task_name}/profile-id2text.json', 'r') as f:
    all_profile = json.load(f)

with open('./prompt/prompt.json', 'r') as f:
    prompt_template = json.load(f)

# Ensure k_list is properly set (exclude 0, as NP handles no history)
if not hasattr(args, 'k_list') or args.k_list is None:
    args.k_list = [1, 2, 4]
# Remove 0 from k_list if present (NP handles no history case)
args.k_list = [k for k in args.k_list if k != 0]

# Set defaults for compatibility
if args.epochs is None:
    args.epochs = args.max_epoch
if args.max_gen_len is None:
    args.max_gen_len = args.max_new_tokens
args.max_seq_len = args.cut_off
args.test_data_path = f"./data/{args.task_name}/test_100/user_test_100.json"
args.train_data_path = f"./data/{args.task_name}/test_100/user_test_100.json"


# Note: model_type should be explicitly set via --model_type argument
# HuggingFace Hub models (e.g., meta-llama/Llama-2-7b-hf) should use model_type="hf_standard"
# Legacy local LLaMA-2 models should use model_type="llama"
# We do NOT auto-detect based on model_name to avoid incorrect type assignment

torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_flash_sdp(True)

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
            from llama import Tokenizer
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


def tokenize(prompt, add_eos_token=True):
    # there's probably a way to do this with the tokenizer settings
    # but again, gotta move fast
    result = tokenizer(
        prompt,
        truncation=True,
        max_length=cutoff_len,
        padding=False,
        return_tensors=None,
    )
    if (
        result["input_ids"][-1] != tokenizer.eos_token_id
        and len(result["input_ids"]) < cutoff_len
        and add_eos_token
    ):
        result["input_ids"].append(tokenizer.eos_token_id)
        result["attention_mask"].append(1)

    result["labels"] = result["input_ids"].copy()

    return result


def generate_and_tokenize_prompt(data_point):
    full_prompt = data_point['full_prompt']
    tokenized_full_prompt = tokenize(full_prompt)
    # if not train_on_inputs:
    user_prompt = data_point['prompt']
    
    tokenized_user_prompt = tokenize(
        user_prompt, add_eos_token=add_eos_token
    )
    user_prompt_len = len(tokenized_user_prompt["input_ids"])

    if add_eos_token:
        user_prompt_len -= 1

    tokenized_full_prompt["labels"] = [
        -100
    ] * user_prompt_len + tokenized_full_prompt["labels"][
        user_prompt_len:
    ]  # could be sped up, probably
    return tokenized_full_prompt


def process_train_data_from_history(data, args, recent_k=None):
    """Process training data from target users' history (same as task_domix_bridge_train.py)"""
    if recent_k is None:
        recent_k = args.recent_k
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
    elif args.task_name == "citation":
        extract_article = extract_citation_title
        format_flag = True
    
    # Process each user's profile (history) for training
    for user in data:
        user_profile = all_profile[str(user['user_id'])]
        
        # Use recent_k items from profile for training
        # Generate both profile+history+sample and sample-only examples
        for idx, q in enumerate(user['profile'][-recent_k:]):
            # Truncate each field in the profile item
            for key, value in q.items():
                if isinstance(q[key], str):
                    q[key] = get_first_k_tokens(q[key], 768)
            
            # Use OPPU template for profile-based training
            prompt = prompt_template[args.task_name]['OPPU_input'].format(**q)
            full_prompt = prompt_template[args.task_name]['OPPU_full'].format(**q)
            
            # Add history retrieval for non-first items
            if idx != 0 and format_flag:
                k = 1
                # Get history items before current index (from the recent_k slice)
                visible_history_list = user['profile'][-recent_k:][:idx]
                
                # Only perform BM25 retrieval if there are history items
                if len(visible_history_list) > 0:
                    for p in visible_history_list:
                        for key, value in p.items():
                            if isinstance(p[key], str):
                                p[key] = get_first_k_tokens(p[key], 368)
                    
                    history_list = [prompt_template[args.task_name]['retrieval_history'].format(**p) for p in visible_history_list]
                    tokenized_corpus = [doc.split(" ") for doc in history_list]
                    
                    # Check if tokenized_corpus is not empty before initializing BM25
                    if len(tokenized_corpus) > 0 and len(tokenized_corpus[0]) > 0:
                        bm25 = BM25Okapi(tokenized_corpus)
                        
                        tokenized_query = prompt_template[args.task_name]["retrieval_query"].format(**q).split(' ')
                        retrieved_history = bm25.get_top_n(tokenized_query, history_list, n=k)
                        
                        history_string = "".join(retrieved_history)
                    else:
                        history_string = ""
                else:
                    history_string = ""
                
                if format_flag:
                    if history_string:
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
        
        # Also add recent_k items without history
        for q in user['profile'][-recent_k:]:
            for key, value in q.items():
                if isinstance(q[key], str):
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


def process_test_data(data, batch_size, k_list, args):
    """Process test data without profile (same as task_domix_bridge_train.py)"""
    out_list = []
    test_question_list = [] 
    question_id_list = []
    user_id_list = []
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
        
    for user in data:
        # k=0: no history
        for q in user['query']:
            if args.task_name == 'citation':
                test_question = q['input']
                test_article = extract_citation_title(test_question)
                option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                test_article = get_first_k_tokens(test_article, 768) if test_article else ""
                test_prompt = prompt_template[args.task_name]['prompt'].format(test_question, option1, option2)
            else:
                test_question = q['input']
                test_article = extract_article(test_question)
                test_prompt = prompt_template[args.task_name]['prompt'].format(test_article)

            test_question_list.append(test_prompt)
            question_id_list.append(q['id'])
            user_id_list.append(str(user['user_id']))

        # k>0: with history
        visible_history_list = user['profile']
        for p in visible_history_list:
            for key, value in p.items():
                if isinstance(p[key], str):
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

                retrieval_test_question_list[idx].append(test_prompt)

    test_batch_list = split_batch(test_question_list, batch_size)
    out_list.append(test_batch_list)

    for i, k in enumerate(k_list):
        out_list.append(split_batch(retrieval_test_question_list[i], batch_size))

    all_test_question_list = [test_question_list] + retrieval_test_question_list

    return out_list, question_id_list, user_id_list, all_test_question_list


def process_profile_test_data(data, batch_size, k_list, args):
    """Process test data with profile (same as task_domix_bridge_train.py)"""
    out_list = []
    test_question_list = [] 
    question_id_list = []
    user_id_list = []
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
        
    for user in data:
        user_profile = all_profile[str(user['user_id'])]
        # k=0: no history, with profile
        for q in user['query']:
            if args.task_name == 'citation':
                test_question = q['input']
                test_article = extract_citation_title(test_question)
                option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                test_article = get_first_k_tokens(test_article, 768) if test_article else ""
                test_prompt = prompt_template[args.task_name]['prompt'].format(test_article, option1, option2)
            else:
                test_question = q['input']
                test_article = extract_article(test_question)
                test_prompt = prompt_template[args.task_name]['prompt'].format(test_article)

            test_prompt = f'### User Profile:\n{user_profile}\n\n' + test_prompt

            test_question_list.append(test_prompt)
            question_id_list.append(q['id'])
            user_id_list.append(str(user['user_id']))

        # k>0: with history and profile
        visible_history_list = user['profile']
        for p in visible_history_list:
            for key, value in p.items():
                if isinstance(p[key], str):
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

    test_batch_list = split_batch(test_question_list, batch_size)
    out_list.append(test_batch_list)

    for i, k in enumerate(k_list):
        out_list.append(split_batch(retrieval_test_question_list[i], batch_size))

    all_test_question_list = [test_question_list] + retrieval_test_question_list

    return out_list, question_id_list, user_id_list, all_test_question_list



# Merge task_lora into base_model (same as task_domix_bridge_train.py)
print("\n" + "="*80)
print("MERGING TASK LoRA INTO BASE MODEL")
print("="*80)
model = PeftModel.from_pretrained(model=base_model, model_id=args.task_lora, is_trainable=False)
base_model = model.merge_and_unload()
print("✓ Task LoRA merged into base model")
print("="*80 + "\n")


total_train_start = time.time()

# Initialize prediction storage for all settings (8 settings: no_profile + with_profile)
name_list = ['NP'] + [f'k{k}' for k in args.k_list]  # ['NP', 'k1', 'k2', 'k4']
pred_all_per_setting = [[] for _ in range(len(name_list) * 2)]  # 8 settings: no_profile + with_profile


# Set device
device = torch.device(args.device)

# Fix the seed for reproducibility
seed = args.seed
torch.manual_seed(seed)
np.random.seed(seed)

cudnn.benchmark = True

for i in tqdm(range(len(test_data))):
    
    user_train_start = time.time()
    model = get_peft_model(base_model, peft_config)
    model.to(device)
    print_trainable_parameters(model)

    # Use process_train_data_from_history to generate training data
    # This generates both profile+history+sample and sample-only examples
    user_data = [test_data[i]]
    train_data = process_train_data_from_history(user_data, args, args.recent_k)
    print(f"[OPPU][User {i}] Generated {len(train_data)} training examples (profile+history+sample + sample-only)")

    # Create InstructionDataset (same as task_domix_bridge_train.py)
    if args.model_type == "hf_standard":
        tokenizer_for_dataset = args.model_name
    else:
        tokenizer_for_dataset = args.model_name  # For legacy LLaMA, would need tokenizer path
    
    dataset_train = InstructionDataset(
        data_list=train_data, 
        tokenizer_path=tokenizer_for_dataset, 
        max_tokens=args.max_seq_len, 
        model_type=args.model_type
    )

    # Create a custom sampler that handles CUDA generator properly
    indices = torch.randperm(len(dataset_train), device='cuda').cpu().numpy()
    sampler = torch.utils.data.SubsetRandomSampler(indices)
    
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler,
        batch_size=args.batch_size,
        drop_last=False,
        collate_fn=partial(collate_fn, max_length=args.max_seq_len, model_type=args.model_type),
    )

    # Set norm layers to float32 for stability
    for name, module in model.named_modules():
        if "norm" in name:
            module = module.to(torch.float32)

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    model.config.use_cache = False  # silence the warnings. Please re-enable for inference!
    
    # Initialize cur_step (required by train_one_epoch)
    args.cur_step = 0
    
    # Train using train_one_epoch (same as task_domix_bridge_train.py)
    for epoch in trange(args.epochs, desc=f"Epoch"):
        train_stats = train_one_epoch(
            model, data_loader_train, optimizer, device, epoch, None, log_writer=None, args=args
        )
        
        log_stats = {
            **{f"train_{k}": v for k, v in train_stats.items()},
            "epoch": epoch,
            "user_id": test_data[i]['user_id'],
        }

    user_train_time = time.time() - user_train_start
    total_train_elapsed = time.time() - total_train_start
    print(
        f"[OPPU][User {i}] training time: {user_train_time:.2f} sec | "
        f"cumulative training time: {total_train_elapsed:.2f} sec"
    )

    output_name = os.path.join(args.output_dir, f"k{args.k}-OPPU_LoRA-{i}")
    os.makedirs(os.path.dirname(output_name), exist_ok=True)
    model.save_pretrained(output_name)

    model.eval()
    model.config.use_cache = True  # silence the warnings. Please re-enable for inference!
    
    # Check if this is a HuggingFace standard model or legacy LLaMA model
    is_hf_standard = args.model_type == "hf_standard"
    
    # Load generator (same as task_domix_bridge_train.py)
    if is_hf_standard:
        generator = model
    else:
        generator = load_generator_from_trained(model, args.model_name)

    # Inference: process both with and without profile
    # This generates 8 outputs: k=0,1,2,4 (no profile) + k=0,1,2,4 (with profile)
    user_test_data = [test_data[i]]
    
    # Process test data without profile
    test_batch_list_no_profile, test_id_list_no_profile, test_user_id_list_no_profile, test_question_list_no_profile = process_test_data(
        user_test_data, batch_size=args.batch_size, k_list=args.k_list, args=args
    )
    
    # Process test data with profile
    test_batch_list_with_profile, test_id_list_with_profile, test_user_id_list_with_profile, test_question_list_with_profile = process_profile_test_data(
        user_test_data, batch_size=args.batch_size, k_list=args.k_list, args=args
    )
    
    # Combine all test settings: [no_profile_k0, no_profile_k1, no_profile_k2, no_profile_k4, with_profile_k0, with_profile_k1, with_profile_k2, with_profile_k4]
    all_test_batch_lists = test_batch_list_no_profile + test_batch_list_with_profile
    all_test_question_lists = test_question_list_no_profile + test_question_list_with_profile
    all_test_id_lists = [test_id_list_no_profile] * (len(args.k_list) + 1) + [test_id_list_with_profile] * (len(args.k_list) + 1)
    all_test_user_id_lists = [test_user_id_list_no_profile] * (len(args.k_list) + 1) + [test_user_id_list_with_profile] * (len(args.k_list) + 1)
    
    # Generate predictions for all 8 settings (accumulate across users)
    
    for setting_idx, (test_batch_list, test_question_list, test_id_list, test_user_id_list) in enumerate(zip(
        all_test_batch_lists, all_test_question_lists, all_test_id_lists, all_test_user_id_lists
    )):
        all_results = []
        
        with torch.no_grad():
            for batch in tqdm(test_batch_list, desc=f"Batch {setting_idx}"):
                if is_hf_standard:
                    if isinstance(batch, list):
                        encoded = tokenizer(
                            batch, 
                            return_tensors="pt", 
                            padding=True, 
                            truncation=True,
                            add_special_tokens=True
                        )
                        input_ids = encoded["input_ids"].to(device)
                        attention_mask = encoded["attention_mask"].to(device)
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
                        pad_token_id=getattr(generator.config, 'pad_token_id', None),
                        eos_token_id=getattr(generator.config, 'eos_token_id', None)
                    )
                    
                    input_length = input_ids.shape[1]
                    new_sequences = full_sequences[:, input_length:]
                    results = [tokenizer.decode(seq, skip_special_tokens=True) for seq in new_sequences]
                else:
                    results = generator.generate(batch, max_gen_len=args.max_gen_len, temperature=args.temperature, top_p=args.top_p)
                all_results += results
        
        # Process outputs
        for j in range(len(all_results)):
            if is_hf_standard:
                result = all_results[j]
                unwanted_patterns = [
                    "### User Instruction:\nWhich",
                    "Description: ",
                    "Tag: ",
                    "Tags: ",
                    "Answer: "
                ]
                for pattern in unwanted_patterns:
                    if pattern in result:
                        result = result.replace(pattern, "")
                
                result = result.strip()
                result = result.replace('[', '').replace(']', '')
                if result.startswith('['):
                    result = result[1:]
                if result.endswith(']'):
                    result = result[:-1]
                    
                if args.task_name == "movie_tagging":
                    result = result.replace('\n', ' ').strip()
                    valid_tags = [
                        "sci-fi", "based on a book", "comedy", "action", "twist ending", 
                        "dystopia", "dark comedy", "classic", "psychology", "fantasy", 
                        "romance", "thought-provoking", "social commentary", "violence", 
                        "true story"
                    ]
                    import re
                    result = re.sub(r'(-\w+)(\1)+', r'\1', result)
                    result = re.sub(r'(\w{3,})(\1)+', r'\1', result)
                    tokens = result.replace(',', ' ').split()
                    if tokens:
                        first_tag = tokens[0].strip().rstrip('.,;:!?()')
                        matched_tag = None
                        for valid_tag in valid_tags:
                            if first_tag.lower() == valid_tag.lower():
                                matched_tag = valid_tag
                                break
                            if valid_tag.lower().startswith(first_tag.lower()):
                                matched_tag = valid_tag
                                break
                            if first_tag.lower() in valid_tag.lower():
                                matched_tag = valid_tag
                                break
                        result = matched_tag if matched_tag else first_tag
                elif args.task_name == "citation":
                    import re
                    numbers = re.findall(r'\d', result)
                    if numbers:
                        result = f"[{numbers[0]}]"
                elif args.task_name == "product_rating":
                    import re
                    numbers = re.findall(r'[1-5]', result)
                    if numbers:
                        result = numbers[0]
                elif args.task_name == "news_headline":
                    # Extract only the headline text after "Headline: "
                    if "Headline:" in result:
                        # Find all occurrences of "Headline: " and get the last one (the generated headline)
                        headline_positions = [pos for pos in range(len(result)) if result.startswith("Headline:", pos)]
                        if headline_positions:
                            last_headline_pos = headline_positions[-1] + len("Headline:")
                            # Extract everything after "Headline: " until the end or newline
                            result = result[last_headline_pos:].strip()
                            # Remove any leading/trailing whitespace or newlines
                            if '\n' in result:
                                result = result.split('\n')[0].strip()
                    elif '\n' in result:
                        result = result.split('\n')[0].strip()
                else:
                    if '\n' in result:
                        result = result.split('\n')[0].strip()
                    if ',' in result and len(result.split(',')) > 3:
                        result = result.split(',')[0].strip()
                
                output = result.strip()
            else:
                output = all_results[j].replace(test_question_list[j], "")
            
            pred_all_per_setting[setting_idx].append({
                "id": test_id_list[j],
                "user_id": test_user_id_list[j],
                "output": output.strip()
            })
    
    # Clear GPU cache after each user
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


total_training_time = time.time() - total_train_start
print(f"[OPPU] Total training time (all users, inference excluded): {total_training_time:.2f} sec")

# Save outputs for all 8 settings (accumulated across all users)
# Settings: no_profile (k=0,1,2,4) + with_profile (k=0,1,2,4)

# Create output subdirectory
output_subdir = os.path.join(args.output_dir, 'output')
os.makedirs(output_subdir, exist_ok=True)

# Save no-profile outputs
for idx, name in enumerate(name_list):
    output_file = {
        'task': name2taskid[args.task_name],
        'golds': pred_all_per_setting[idx],
    }
    # Fix filename: if name already starts with 'k', use it as is; otherwise add 'k' prefix
    # For 'NP', use 'kNP'; for 'k1', use 'k1' (not 'kk1')
    if name.startswith('k'):
        filename_prefix = name
    else:
        filename_prefix = f'k{name}'
    output_path = os.path.join(output_subdir, f'output-task-{filename_prefix}-no-profile.json')
    with open(output_path, 'w') as f:
        json.dump(output_file, f, indent=4)
    print(f"Saved no-profile output for k={name}: {len(pred_all_per_setting[idx])} predictions")

# Save with-profile outputs
for idx, name in enumerate(name_list):
    setting_idx = idx + len(name_list)  # Offset by len(name_list) for with-profile settings
    output_file = {
        'task': name2taskid[args.task_name],
        'golds': pred_all_per_setting[setting_idx],
    }
    # Fix filename: if name already starts with 'k', use it as is; otherwise add 'k' prefix
    if name.startswith('k'):
        filename_prefix = name
    else:
        filename_prefix = f'k{name}'
    output_path = os.path.join(output_subdir, f'output-task-{filename_prefix}-with-profile.json')
    with open(output_path, 'w') as f:
        json.dump(output_file, f, indent=4)
    print(f"Saved with-profile output for k={name}: {len(pred_all_per_setting[setting_idx])} predictions")