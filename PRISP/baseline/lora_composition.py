import sys
import os
_prisp_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _prisp_root)
sys.path.insert(0, os.path.join(_prisp_root, 'util'))

import argparse
import copy
import datetime
import json
import os
import time
from pathlib import Path
from rank_bm25 import BM25Okapi
from functools import partial

import numpy as np
# import timm.optim.optim_factory as optim_factory
import torch
import torch.backends.cudnn as cudnn
import util.misc as misc
from engine_finetuning import train_one_epoch, val_one_epoch, load_model, load_generator_from_raw, load_generator_from_trained
from torch.utils.data import Dataset

from utils import split_batch, get_first_k_tokens, name2taskid
from utils import extract_citation_title, extract_option, extract_movie, extract_news_cat, extract_news_headline, extract_product_review, extract_scholarly_title, extract_tweet_paraphrasing

# from torch.utils.tensorboard import SummaryWriter
# from util.misc import NativeScalerWithGradNormCount as NativeScaler

from llama import Tokenizer
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_flash_sdp(True)
from tqdm import trange, tqdm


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

        # return example, labels, example_mask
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
        default=16,
        type=int,
        help="Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus",
    )
    parser.add_argument("--epochs", default=1, type=int)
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
    parser.add_argument("--lora_alpha", type=int, default=16, help="lora alpha parameter for scaling")
    
    parser.add_argument("--model", default="llama7B_lora", type=str, metavar="MODEL", help="Name of model to train")

    parser.add_argument("--max_seq_len", type=int, default=3500, metavar="LENGTH", help="the maximum sequence length")
    
    parser.add_argument("--w_lora", action='store_true', default=True, help="use lora or not")
    parser.add_argument("--use_bridge", type=str, default="none", choices=['xavier', 'uniform', 'none'],
                       help="Bridge matrix initialization method: 'xavier' for xavier initialization, 'uniform' for uniform initialization, 'none' for no bridge")
    parser.add_argument("--bridge_dim", type=int, default=None, help="bridge matrix dimension (defaults to lora_r if None)")
    
    # DoMIX-style LoRA concatenation
    parser.add_argument("--use_domix", action='store_true', default=False, help="use DoMIX-style LoRA concatenation (overrides use_bridge)")
    parser.add_argument("--domix_bridge_diagonal_only", default=False, action='store_true', help="learn only diagonal elements of DoMIX bridge matrix (as a vector) instead of full matrix")
    parser.add_argument("--max_anchor_combinations", type=int, default=100, 
                       help="Maximum number of anchor combinations (default: 100, set to limit combinations like 50C2)")
    parser.add_argument('--combo_k', type=int, default=2,
                        help='Size k of anchor combinations for DoMIX (nCk). Works when --use_domix is True. Default=2')

    # Optimizer parameters
    parser.add_argument("--weight_decay", type=float, default=0.01, help="weight decay (default: 0.05)")

    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate (absolute lr)")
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
    parser.add_argument("--output_dir", default="./output/movie_tagging/LoRA-Composition", help="path where to save, empty for no saving")

    parser.add_argument("--log_dir", default="./output", help="path where to tensorboard log")
    parser.add_argument("--device", default="cuda", help="device to use for training / testing")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--lora_ckpt", default='./output/movie_tagging/task-base_LLM/lora_ckpt.pt', help="resume lora from checkpoint")
    parser.add_argument("--grad_ckpt", type=bool, default=True, help="whether to use gradient checkpoint, recommend TRUE!!")

    parser.add_argument("--gate_dir", default='./output/movie_tagging/Anchor_PEFT/gate', help="resume lora from checkpoint")
    parser.add_argument("--anchor_dir", default='./output/movie_tagging/Anchor_PEFT/LoRA', help="resume lora from checkpoint")
    parser.add_argument("--anchor_task_name", default=None, type=str, help="task name for anchor selection (default: same as task_name). Use this when anchor_dir is from a different task.")
    parser.add_argument("--test_idx_dir", default='./anchor_selection/most_active/anchor_user_idx.pt', help="anchor indices path")
    parser.add_argument("--anchor_idx_path", default='./anchor_selection/most_active/anchor_user_idx.pt', help="anchor indices path for DoMIX mapping")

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


    # lora composition hyperparameters
    parser.add_argument("--topk", type=int, default=1, help="top_p")
    parser.add_argument("--recent_k", type=int, default=10, help="top_p")
    parser.add_argument("--agg_temperature", type=float, default=1, help="temperature")
    parser.add_argument('--sample', default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--sample_topk", type=int, default=10, help="topk")
    parser.add_argument("--sample_temperature", type=float, default=1, help="top_p")
    parser.add_argument("--sample_top_p", type=float, default=None, help="top_p")
    parser.add_argument("--shared_ratio", type=float, default=1, help="shared ratio")

    # Evolutionary weight refinement hyperparameters
    parser.add_argument("--use_evolutionary_refinement", action="store_true", default=False,
                       help="Enable evolutionary refinement of gate-selected anchor weights")
    parser.add_argument("--evo_budget", type=int, default=30,
                       help="CMA-ES optimization budget per module")
    parser.add_argument("--evo_eval_percentage", type=float, default=20.0,
                       help="Percentage of target user's history to use for evaluation")
    parser.add_argument("--evo_privacy_coeff", type=float, default=0.2,
                       help="Privacy coefficient for evolutionary optimization")
    parser.add_argument("--evo_k_similar", type=int, default=3,
                       help="Number of similar users to select for PriME (different from --topk)")
    parser.add_argument("--evo_max_modules", type=int, default=None,
                       help="Maximum number of modules to optimize (None = all modules)")

    return parser

args = get_args_parser()
args = args.parse_args()
# Set anchor_task_name if not provided
if args.anchor_task_name is None:
    args.anchor_task_name = args.task_name

args.test_data_path = f"./data/{args.task_name}/test_100/user_test_100.json"
args.train_data_path = f"./data/{args.task_name}/user_base_LLM.json"

# If anchor_idx_path is not explicitly set, use anchor_task_name to construct default path
if not hasattr(args, 'anchor_idx_path') or args.anchor_idx_path == './anchor_selection/most_active/anchor_user_idx.pt':
    # Try task-specific path first
    task_specific_path = f"./anchor_selection/{args.anchor_task_name}/anchor_user_idx.pt"
    if os.path.exists(task_specific_path):
        args.anchor_idx_path = task_specific_path
        print(f"Using task-specific anchor_idx_path: {args.anchor_idx_path}")
    else:
        # Fall back to default
        args.anchor_idx_path = './anchor_selection/most_active/anchor_user_idx.pt'
        if args.anchor_task_name != args.task_name:
            print(f"Warning: Task-specific anchor_idx_path not found: {task_specific_path}")
            print(f"  Using default: {args.anchor_idx_path}")
            print(f"  Consider explicitly setting --anchor_idx_path for anchor_task_name={args.anchor_task_name}")
# args.output_dir = f"./output/{args.task_name}/task-base_LLM"


with open(f'./data/{args.task_name}/profile-id2text.json', 'r') as f:
    all_profile = json.load(f)

with open('./prompt/prompt.json', 'r') as f:
        prompt_template = json.load(f)

import random

def process_train_data(user, k_list=[1,2,4], recent_k=50):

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

    # for k in k_list:
    # Use the function parameter recent_k (not global args.recent_k) when provided
    for idx, q in enumerate(user['profile'][-recent_k:]):
        for key, value in q.items():
            q[key] = get_first_k_tokens(q[key], 768)

        prompt = prompt_template[args.task_name]['OPPU_input'].format(**q)
        full_prompt = prompt_template[args.task_name]['OPPU_full'].format(**q)

        if idx != 0 and format_flag==True:
            # k = random.sample([1,2,4], 1)[0]
            k = 1
            visible_history_list = user['profile'][:idx]

            for p in visible_history_list:
                for key, value in p.items():
                    p[key] = get_first_k_tokens(p[key], 368)


            history_list = [prompt_template[args.task_name]['retrieval_history'].format(**p) for p in visible_history_list]
            tokenized_corpus = [doc.split(" ") for doc in history_list]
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

    for q in user['profile'][-recent_k:]:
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


def process_profile_test_data(user, batch_size, k_list):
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

    with open('./prompt/prompt.json', 'r') as f:
        prompt_template = json.load(f)
        
    user_profile = all_profile[str(user['user_id'])]

    for q in user['query']:

        if args.task_name == 'citation':
            test_question = q['input']
            test_article = extract_citation_title(test_question)
            option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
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
            if args.task_name == 'citation':
                test_article = extract_citation_title(test_question)
                option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                test_prompt = prompt_template[args.task_name]['prompt'].format(test_article, option1, option2)
            else:
                test_article = extract_article(test_question)
                test_prompt = prompt_template[args.task_name]['prompt'].format(test_article)

            tokenized_query = prompt_template[args.task_name]['retrieval_query_wokey'].format(test_article).split(" ")
            retrieved_history = bm25.get_top_n(tokenized_query, history_list, n=k)
        
            history_string = "".join(retrieved_history)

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



def process_test_data(user, batch_size, k_list):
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

    with open('./prompt/prompt.json', 'r') as f:
        prompt_template = json.load(f)
        
    # for user in data:
    
    # if k==0:
    for q in user['query']:

        if args.task_name == 'citation':
            test_question = q['input']
            test_article = extract_citation_title(test_question)
            option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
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
            if args.task_name == 'citation':
                test_article = extract_citation_title(test_question)
                option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                test_prompt = prompt_template[args.task_name]['prompt'].format(test_article, option1, option2)
            else:
                test_article = extract_article(test_question)
                test_prompt = prompt_template[args.task_name]['prompt'].format(test_article)

            tokenized_query = prompt_template[args.task_name]['retrieval_query_wokey'].format(test_article).split(" ")
            retrieved_history = bm25.get_top_n(tokenized_query, history_list, n=k)
        
            history_string = "".join(retrieved_history)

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



def get_all_history_id(data, tokenizer_path, max_length, model_type="llama"):

    if model_type == "llama":
        tokenizer = Tokenizer(model_path=tokenizer_path + "/tokenizer.model")
    elif model_type == "hf_standard":
        try:
            from transformers import AutoTokenizer
        except ImportError:
            raise ImportError("transformers is required for HF standard models. pip install transformers")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    
    # prompt_all = []
    example_all = []
    label_all = []
    
    for ann in data:
        prompt = ann['prompt']
        example = ann['full_prompt']

        if model_type == "llama":
            prompt = torch.tensor(tokenizer.encode(prompt, bos=True, eos=False), dtype=torch.int64)
            example = torch.tensor(tokenizer.encode(example, bos=True, eos=True), dtype=torch.int64)
        elif model_type == "hf_standard":
            ids_prompt = tokenizer.encode(prompt, return_tensors="pt")[0]
            ids_example = tokenizer.encode(example, return_tensors="pt")[0]
            prompt = torch.tensor(ids_prompt, dtype=torch.int64)
            example = torch.tensor(ids_example, dtype=torch.int64)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")
        example_all.append(example)

        labels = copy.deepcopy(example)

        #####################################
        labels[: len(prompt)] = -1
        #######################################
        label_all.append(labels)
    
    trimmed_examples = [example[:max_length] for example in example_all]
    trimmed_labels = [label[:max_length] for label in label_all]
    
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

    # example_masks = example_masks.float()
    # label_masks = label_masks.float()

    return padded_examples, padded_labels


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

    with open(args.test_data_path, 'r') as f:
        test_users = json.load(f)


    # with open(args.anchor_dir, 'r') as f:
    #     anchor_user_info = json.load(f)

    # with open(args.test_dir, 'r') as f:
    #     test_user_info = json.load(f)

    # test_users = []
    # for user in test_user_info:
    #     test_users.append(all_user_data[user['list_idx']])
    #     assert str(all_user_data[user['list_idx']]['user_id']) == str(user['user_id'])

    # Calculate number of anchor combinations for DoMIX
    anchor_combinations = None
    if args.use_domix:
        # For DoMIX: scan gate directory for combination checkpoints
        if os.path.exists(args.gate_dir):
            gate_files = os.listdir(args.gate_dir)
            combination_dirs = [f for f in gate_files if f.startswith('combination_')]
            
            if combination_dirs:
                # Extract combination indices from directory names
                anchor_combinations = []
                for combo_dir in combination_dirs:
                    # Extract combo_0_1 from combination_combo_0_1
                    combo_part = combo_dir.replace('combination_', '')
                    if combo_part.startswith('combo_'):
                        combo_part = combo_part.replace('combo_', '')
                        try:
                            anchor1, anchor2 = combo_part.split('_')
                            anchor_combinations.append((int(anchor1), int(anchor2)))
                        except ValueError:
                            print(f"Warning: Could not parse combination directory: {combo_dir}")
                            continue
                
                # Sort combinations for consistency
                anchor_combinations.sort()
                args.num_anchor_combinations = len(anchor_combinations)
                print(f"Found {len(anchor_combinations)} combination checkpoints in gate directory")
                print(f"Combinations: {anchor_combinations[:5]}...")
            else:
                print(f"Warning: No combination directories found in {args.gate_dir}")
                print("Falling back to individual anchor mode")
                args.use_domix = False
                args.num_anchor_combinations = None
        else:
            print(f"Warning: Gate directory not found at {args.gate_dir}")
            print("Falling back to individual anchor mode")
            args.use_domix = False
            args.num_anchor_combinations = None
    else:
        args.num_anchor_combinations = None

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
            use_bridge=args.use_bridge if not args.use_domix else "none",
            bridge_dim=args.bridge_dim,
            use_domix=args.use_domix,
            num_anchor_combinations=args.num_anchor_combinations,
            combo_k=args.combo_k
        )

    model.to(device)
    model.merge_lora_parameters()
    print('merged!!')
    model.set_all_frozen()
    
    # Load anchor_idx and all_user_data for exact anchor mapping in DoMIX
    if args.use_domix:
        # Load all_user_data first (needed for both formats)
        all_user_data = None
        if hasattr(args, 'test_data_path') and args.test_data_path:
            try:
                with open(args.test_data_path, 'r') as f:
                    all_user_data = json.load(f)
                model.all_user_data = all_user_data
                print(f"Loaded all_user_data with {len(all_user_data)} users")
            except Exception as e:
                print(f"Warning: Could not load all_user_data from {args.test_data_path}: {e}")
                model.all_user_data = None
        
        # Load anchor_idx file (same as used in train_anchor_gate.py)
        if hasattr(args, 'anchor_idx_path') and args.anchor_idx_path:
            try:
                anchor_data = torch.load(args.anchor_idx_path, map_location='cpu', weights_only=False)
                
                # Handle both list format (from history_anchor.py) and dict format
                if isinstance(anchor_data, list):
                    # List format: just indices
                    model.anchor_idx = anchor_data
                    # Extract user_ids from all_user_data
                    if all_user_data is not None:
                        model.anchor_user_ids = [all_user_data[idx]['user_id'] for idx in model.anchor_idx]
                    else:
                        print(f"Warning: all_user_data not available, cannot extract user_ids from list format")
                        model.anchor_user_ids = None
                elif isinstance(anchor_data, dict):
                    # Dict format: {'indices': ..., 'user_ids': ...}
                    model.anchor_idx = anchor_data['indices']
                    model.anchor_user_ids = anchor_data['user_ids']
                else:
                    raise ValueError(f"Unexpected anchor_data type: {type(anchor_data)}")
                
                print(f"Loaded {len(model.anchor_idx)} anchor indices: {model.anchor_idx}")
                print(f"Loaded {len(model.anchor_user_ids)} anchor user IDs: {model.anchor_user_ids}")
            except Exception as e:
                print(f"Warning: Could not load anchor data from {args.anchor_idx_path}: {e}")
                model.anchor_idx = None
                model.anchor_user_ids = None
    
    # Set anchor combinations for DoMIX mode
    # For DoMIX we will set combinations later from the actually loaded gate files to ensure exact alignment.
    # if args.use_domix and anchor_combinations is not None:
    #     model.set_anchor_combinations(anchor_combinations)

    model.print_trainable_params()
    # model.get_new_lora()

    # print("Model = %s" % str(model))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)

    pred_all = [[] for _ in range(len(args.k_list)+1)]
    retrieval_pred_all = [[] for _ in range(len(args.k_list)+1)]
    anchor_usage_data = {}  # Store anchor usage data for each user
    ##################################################################################################################################
    files = os.listdir(args.gate_dir)

    if args.use_domix and anchor_combinations is not None:
        # For DoMIX: only load gate checkpoints from combination directories
        # LoRA parameters are constructed dynamically from individual anchors
        combo_dirs = [d for d in files if d.startswith('combination_')]
        gate_combo_paths = [os.path.join(args.gate_dir, d, 'gate_ckpt.pt') for d in combo_dirs]
        valid_gate_paths = [gp for gp in gate_combo_paths if os.path.isfile(gp)]

        if len(valid_gate_paths) > 0:
            print(f"Loading DoMIX gate checkpoints for {len(valid_gate_paths)} combinations")
            # For DoMIX, we don't load LoRA from combination directories
            # LoRA parameters will be constructed dynamically from individual anchors
            lora_path_list = []  # Empty - will be constructed dynamically
            gate_path_list = valid_gate_paths
            
            # Load DoMIX bridge matrices from combination directories
            domix_bridge_path_list = [os.path.join(args.gate_dir, d, 'domix_bridge_ckpt.pt') for d in combo_dirs]
            valid_domix_bridge_paths = [dbp for dbp in domix_bridge_path_list if os.path.isfile(dbp)]
            domix_bridge_path_list = valid_domix_bridge_paths
            print(f"Loading DoMIX bridge matrices for {len(domix_bridge_path_list)} combinations")

            # Ensure model DoMIX buffers match exactly the combinations we actually load
            try:
                # Derive pairs strictly from the actual gate files we will load, preserve order
                raw_pairs = []
                skipped_self_pairs = []
                for gp in gate_path_list:
                    parent = os.path.basename(os.path.dirname(gp))  # e.g., combination_combo_0_1
                    combo_part = parent.replace('combination_', '')
                    if combo_part.startswith('combo_'):
                        combo_part = combo_part.replace('combo_', '')
                    a1, a2 = map(int, combo_part.split('_'))
                    # Normalize pair so (i,j) == (j,i)
                    i, j = (a1, a2) if a1 <= a2 else (a2, a1)
                    if i == j:
                        skipped_self_pairs.append((i, j, parent))
                        continue
                    raw_pairs.append((i, j))

                # Make ordered-unique pairs to avoid duplicate combos
                seen = set()
                pairs = []
                idx_map = []  # map from unique pair index to original gate_path_list index
                for idx, p in enumerate(raw_pairs):
                    if p not in seen:
                        seen.add(p)
                        pairs.append(p)
                        idx_map.append(idx)

                # Reduce gate_path_list and domix_bridge_path_list to unique-pair-aligned lists
                gate_path_list = [gate_path_list[i] for i in idx_map]
                if domix_bridge_path_list:
                    # Build a map from combo directory to bridge path for quick lookup
                    bridge_map = {}
                    for bp in domix_bridge_path_list:
                        bparent = os.path.basename(os.path.dirname(bp))
                        bcombo = bparent.replace('combination_', '').replace('combo_', '')
                        ba1, ba2 = map(int, bcombo.split('_'))
                        bi, bj = (ba1, ba2) if ba1 <= ba2 else (ba2, ba1)
                        bridge_map[f"{bi}_{bj}"] = bp
                    uniq_bridge_paths = []
                    for p in pairs:
                        key = f"{p[0]}_{p[1]}"
                        # bridge is optional; include only if exists
                        if key in bridge_map:
                            uniq_bridge_paths.append(bridge_map[key])
                    domix_bridge_path_list = uniq_bridge_paths if len(uniq_bridge_paths) > 0 else None

                print(f"Setting DoMIX combinations from valid gates (ordered-unique): {len(pairs)}")
                if skipped_self_pairs:
                    print(f"Warning: Skipped self-combo dirs (i==j): {skipped_self_pairs[:3]} ... total {len(skipped_self_pairs)}")
                # Debug: print a few head/tail pairs
                if len(pairs) > 0:
                    print(f"First 3 pairs: {pairs[:3]}")
                    print(f"Last 3 pairs: {pairs[-3:]}")
                    # Print all gates and their parsed normalized pairs
                    print("All gate files and parsed pairs (index: pair -> path):")
                    for idx, gp in enumerate(gate_path_list):
                        parent = os.path.basename(os.path.dirname(gp))
                        combo_part = parent.replace('combination_', '').replace('combo_', '')
                        a1, a2 = map(int, combo_part.split('_'))
                        i, j = (a1, a2) if a1 <= a2 else (a2, a1)
                        print(f"  {idx:03d}: ({i},{j}) -> {gp}")
                    print(f"Total gates listed: {len(gate_path_list)}, Total unique normalized pairs: {len(pairs)}")
                if args.use_domix and len(pairs) > 0:
                    model.set_anchor_combinations(pairs)
                    # Debug: verify one module sees the same C
                    try:
                        first_lora = None
                        for m in model.modules():
                            from llama.model import LoraInjectedLinear as _LIL
                            if isinstance(m, _LIL):
                                first_lora = m
                                break
                        if first_lora is not None and getattr(first_lora, 'lora_As_stacked', None) is not None:
                            print(f"Model resized for C_alloc={len(pairs)}, r={first_lora.lora_r}")
                    except Exception as _:
                        pass
            except Exception as e:
                print(f"Warning: failed to set anchor combinations from valid gate paths: {e}")
        else:
            # Fallback to per-anchor user_* directories for both lists; combinations used internally
            user_dirs = [d for d in files if d.startswith('user_')]
            print(f"No valid combination_* pairs found; loading per-anchor checkpoints for {len(user_dirs)} anchors")
            if args.model_type == "hf_standard":
                # For HF standard models, use PEFT format (directory with adapter_model.safetensors)
                lora_path_list = [os.path.join(args.anchor_dir, d) for d in user_dirs]
            else:
                lora_path_list = [os.path.join(args.anchor_dir, d, 'lora_ckpt.pt') for d in user_dirs]
            gate_path_list = [os.path.join(args.gate_dir, d, 'gate_ckpt.pt') for d in user_dirs]
            # Filter to existing files/directories
            pairs_user = []
            for lp, gp in zip(lora_path_list, gate_path_list):
                if args.model_type == "hf_standard":
                    # Check if directory exists and contains adapter_model.safetensors, and gate file exists
                    adapter_file = os.path.join(lp, 'adapter_model.safetensors')
                    if os.path.isdir(lp) and os.path.isfile(adapter_file) and os.path.isfile(gp):
                        pairs_user.append((lp, gp))
                else:
                    # Check if both files exist
                    if os.path.isfile(lp) and os.path.isfile(gp):
                        pairs_user.append((lp, gp))
            lora_path_list = [p[0] for p in pairs_user]
            gate_path_list = [p[1] for p in pairs_user]
            if len(lora_path_list) == 0:
                # Provide more helpful error message
                available_anchors = []
                if os.path.exists(args.anchor_dir):
                    available_anchors = [d for d in os.listdir(args.anchor_dir) if d.startswith('user_')]
                anchor_task_info = f" (anchor_task_name={args.anchor_task_name})" if args.anchor_task_name else ""
                error_msg = (
                    f"No matching LoRA/gate checkpoints found in user_* folders under {args.anchor_dir} and {args.gate_dir}{anchor_task_info}\n"
                    f"  Found {len(user_dirs)} user_* directories in anchor_dir\n"
                    f"  But only {len(pairs_user)} valid LoRA/gate pairs after filtering\n"
                )
                if available_anchors:
                    error_msg += f"  Available anchors in anchor_dir: {sorted(available_anchors)[:10]}"
                    if len(available_anchors) > 10:
                        error_msg += f" ... (and {len(available_anchors) - 10} more)"
                raise RuntimeError(error_msg)
            # No DoMIX bridge matrices in fallback mode
            domix_bridge_path_list = None
    else:
        # Original behavior: use whatever is under gate_dir to infer user subdirs
        user_dirs = [d for d in files if d.startswith('user_')]
        
        # Check if anchor_task_name is set and provide info
        if args.anchor_task_name:
            print(f"Using anchor_task_name={args.anchor_task_name} (task_name={args.task_name})")
        
        if args.model_type == "hf_standard":
            # For HF standard models, use PEFT format (directory with adapter_model.safetensors)
            lora_path_list = [os.path.join(args.anchor_dir, d) for d in user_dirs]
            print(f"Loading HF standard checkpoints for {len(user_dirs)} users from {args.anchor_dir}")
        else:
            lora_path_list = [os.path.join(args.anchor_dir, d, 'lora_ckpt.pt') for d in user_dirs]
            print(f"Loading LoRA checkpoints for {len(user_dirs)} users from {args.anchor_dir}")
        gate_path_list = [os.path.join(args.gate_dir, d, 'gate_ckpt.pt') for d in user_dirs]
        
        # Verify that anchor directories actually exist
        missing_anchors = []
        for lp in lora_path_list:
            if args.model_type == "hf_standard":
                if not os.path.isdir(lp):
                    missing_anchors.append(lp)
            else:
                if not os.path.isfile(lp):
                    missing_anchors.append(lp)
        
        if missing_anchors:
            print(f"Warning: {len(missing_anchors)} anchor(s) not found in {args.anchor_dir}")
            if len(missing_anchors) <= 5:
                for missing in missing_anchors:
                    print(f"  Missing: {missing}")
            else:
                for missing in missing_anchors[:5]:
                    print(f"  Missing: {missing}")
                print(f"  ... and {len(missing_anchors) - 5} more")
            
            # Filter out missing anchors
            valid_pairs = []
            for lp, gp in zip(lora_path_list, gate_path_list):
                if args.model_type == "hf_standard":
                    adapter_file = os.path.join(lp, 'adapter_model.safetensors')
                    if os.path.isdir(lp) and os.path.isfile(adapter_file) and os.path.isfile(gp):
                        valid_pairs.append((lp, gp))
                else:
                    if os.path.isfile(lp) and os.path.isfile(gp):
                        valid_pairs.append((lp, gp))
            
            if len(valid_pairs) == 0:
                available_anchors = []
                if os.path.exists(args.anchor_dir):
                    available_anchors = [d for d in os.listdir(args.anchor_dir) if d.startswith('user_')]
                error_msg = (
                    f"No valid anchor checkpoints found!\n"
                    f"  Expected {len(user_dirs)} anchors from gate_dir\n"
                    f"  But none exist in anchor_dir: {args.anchor_dir}\n"
                )
                if available_anchors:
                    error_msg += f"  Available anchors in anchor_dir: {sorted(available_anchors)[:10]}"
                    if len(available_anchors) > 10:
                        error_msg += f" ... (and {len(available_anchors) - 10} more)"
                raise RuntimeError(error_msg)
            
            lora_path_list = [p[0] for p in valid_pairs]
            gate_path_list = [p[1] for p in valid_pairs]
            print(f"Using {len(lora_path_list)} valid anchor(s) after filtering")
        
        # Create DoMIX bridge matrix paths if using DoMIX
        domix_bridge_path_list = None
        if args.use_domix:
            # For DoMIX, we need to load bridge matrices from combination directories
            combo_dirs = [d for d in files if d.startswith('combination_')]
            if combo_dirs:
                domix_bridge_path_list = [os.path.join(args.gate_dir, d, 'domix_bridge_ckpt.pt') for d in combo_dirs]
                print(f"Loading DoMIX bridge matrices for {len(combo_dirs)} combinations")
            else:
                print("Warning: No combination directories found for DoMIX bridge matrices")
                domix_bridge_path_list = None
    ##################################################################################################################################
    for idx, user in tqdm(enumerate(test_users), total=len(test_users)):

        # user_out_dir = os.path.join(args.output_dir, 'user_{}'.format(idx))

        # Path(user_out_dir).mkdir(parents=True, exist_ok=True)
        
        # Reset GPU memory statistics for each user
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

        model.reset_lora_parameters()

        # If using DoMIX and model has anchor combinations and current user maps to a pair,
        # interleave recent samples from two users; otherwise use single user's data
        if args.use_domix and hasattr(model, 'anchor_pairs_for_user') and model.anchor_pairs_for_user is not None and user_id in model.anchor_pairs_for_user:
            half1 = max(1, args.recent_k // 2)
            half2 = max(1, args.recent_k - half1)

            pair = model.anchor_pairs_for_user[user_id]  # tuple of (user1_id, user2_id) or indices
            # Fallback: if mapping not resolvable, use current user only
            try:
                # Resolve users from stored mapping
                if model.all_user_data is not None:
                    u1 = model.all_user_data[pair[0]] if isinstance(pair[0], int) else model.all_user_data[int(pair[0])]
                    u2 = model.all_user_data[pair[1]] if isinstance(pair[1], int) else model.all_user_data[int(pair[1])]
                else:
                    raise Exception("all_user_data not available")
                dl1 = process_train_data(u1, args.k_list, recent_k=half1)
                dl2 = process_train_data(u2, args.k_list, recent_k=half2)
                # Interleave
                data_list_tmp = []
                for i in range(max(len(dl1), len(dl2))):
                    if i < len(dl1):
                        data_list_tmp.append(dl1[i])
                    if i < len(dl2):
                        data_list_tmp.append(dl2[i])
                data_list = data_list_tmp
            except Exception:
                data_list = process_train_data(user, args.k_list, recent_k=args.recent_k)
        else:
            data_list = process_train_data(user, args.k_list, recent_k=args.recent_k)
        # print(len(data_list))

        tokenizer_for_dataset = args.hf_model_path if args.model_type == "hf_standard" else args.tokenizer_path
        input_ids, labels = get_all_history_id(data_list, tokenizer_for_dataset, args.max_seq_len, args.model_type)
        print(input_ids.size())
        print(f"Input device: {input_ids.device}")  # GPU 확인
        print(f"Start selecting")
        start_time = time.time()
        
        # Enable anchor tracking for this user
        user_id = str(user['user_id'])
        model.enable_anchor_tracking(user_id=user_id)
        model.clear_anchor_usage_log()  # Clear previous logs
        
        # Enable evolutionary refinement if requested
        if hasattr(args, 'use_evolutionary_refinement') and args.use_evolutionary_refinement:
            model._evolutionary_refinement_enabled = True
        
        model.get_new_lora(
            lora_path_list=lora_path_list,
            gate_path_list=gate_path_list,
            input_ids=input_ids, 
            labels=labels,
            batch_size=args.batch_size,
            topk=args.topk,
            epoch=args.epochs,
            temperature=args.agg_temperature,
            sample=args.sample, 
            sample_topk=args.sample_topk,
            sample_temperature=args.sample_temperature,
            sample_top_p = args.sample_top_p,
            shared_ratio = args.shared_ratio,
            domix_bridge_path_list=domix_bridge_path_list,
            anchor_dir=args.anchor_dir if args.use_domix else None
        )
        
        # Save LoRA checkpoint (if needed)
        # For HuggingFace standard models, use PEFT format (adapter_model.safetensors, adapter_config.json)
        # For legacy LLaMA-2 models, use .pt format (backward compatibility)
        # Note: Currently commented out as composition doesn't typically save per-user LoRA
        # Uncomment if you need to save composed LoRA for each user
        # if args.model_type == "hf_standard":
        #     # Use HuggingFace PEFT standard save_pretrained method
        #     model.save_pretrained(user_out_dir)
        #     print(f"✓ Saved PEFT adapter to: {user_out_dir}")
        # else:
        #     # Legacy LLaMA-2: save as .pt file
        #     torch.save(model.lora_state_dict(), os.path.join(user_out_dir, 'lora_ckpt.pt'))
        #     print(f"✓ Saved LoRA checkpoint to: {os.path.join(user_out_dir, 'lora_ckpt.pt')}")
        
        # Collect anchor usage data for this user
        anchor_usage_log = model.get_anchor_usage_log()

        # === Ensure DoMIX concatenated LoRAs and bridges are present for PriME ===
        if args.use_domix:
            try:
                # Normalize gate paths to actual gate_ckpt.pt files (preserve order used in selection)
                normalized_gate_paths = []
                for p in gate_path_list:
                    if os.path.isdir(p):
                        cand = os.path.join(p, 'gate_ckpt.pt')
                        if os.path.isfile(cand):
                            normalized_gate_paths.append(cand)
                    elif os.path.isfile(p):
                        normalized_gate_paths.append(p)
                # Build combo directory list aligned with gate paths
                combo_dirs = [os.path.dirname(p) for p in normalized_gate_paths]

                # Collect only selected combination indices from usage log
                selected_combo_indices = set()
                for entry in anchor_usage_log:
                    if 'selected_anchors' in entry:
                        for idx_sel in entry['selected_anchors']:
                            if isinstance(idx_sel, int) and 0 <= idx_sel < len(combo_dirs):
                                selected_combo_indices.add(idx_sel)
                selected_combo_indices = sorted(list(selected_combo_indices))

                # Helper: parse pair indices from combination directory name
                def parse_pair_from_dir(d):
                    base = os.path.basename(d)
                    combo_part = base.replace('combination_', '')
                    if combo_part.startswith('combo_'):
                        combo_part = combo_part.replace('combo_', '')
                    a1, a2 = map(int, combo_part.split('_'))
                    return (a1, a2)

                # For each module, construct full concatenated LoRA list and domix bridge list in the same order
                for mod_name, mod in model.named_modules():
                    from llama.model import LoraInjectedLinear as _LIL
                    if isinstance(mod, _LIL):
                        # Pre-size lists to total combos but only fill selected positions
                        total_combos = len(combo_dirs)
                        concatenated_list = [None] * total_combos
                        domix_bridge_list = [None] * total_combos

                        for combo_idx in selected_combo_indices:
                            combo_dir = combo_dirs[combo_idx]
                            try:
                                a1, a2 = parse_pair_from_dir(combo_dir)
                            except Exception:
                                # Skip if not a combination directory
                                concatenated_list[combo_idx] = {}
                                domix_bridge_list[combo_idx] = {}
                                continue

                            # Build concatenated LoRA for this module using model's helper
                            try:
                                concatenated = model._construct_concatenated_lora(
                                    {}, mod_name, {}, a1, a2, args.anchor_dir, args.model_type,
                                    getattr(model, 'anchor_idx', None), getattr(model, 'all_user_data', None)
                                )
                            except Exception:
                                concatenated = {}
                            concatenated_list[combo_idx] = concatenated

                            # Load DoMIX bridge for this combo if exists
                            bridge_dict = {}
                            bridge_path = os.path.join(combo_dir, 'domix_bridge_ckpt.pt')
                            if os.path.isfile(bridge_path):
                                try:
                                    bridge_sd = torch.load(bridge_path, map_location='cpu')
                                    for k, v in bridge_sd.items():
                                        if mod_name in k:
                                            bridge_dict[k] = v
                                except Exception:
                                    pass
                            domix_bridge_list[combo_idx] = bridge_dict

                        # Attach into corpus for PriME consumption
                        if not hasattr(mod, 'corpus') or mod.corpus is None:
                            mod.corpus = {}
                        mod.corpus['loras'] = concatenated_list
                        mod.corpus['domix_bridge'] = domix_bridge_list
            except Exception as _e:
                print(f"Warning: Failed to construct DoMIX concatenated LoRAs for PriME: {_e}")
        
        # === Evolutionary Weight Refinement ===
        if hasattr(args, 'use_evolutionary_refinement') and args.use_evolutionary_refinement:
            print(f"\n=== Starting Evolutionary Weight Refinement for User {user_id} ===")
            
            # For DoMIX, LoRAs should already be loaded by get_new_lora_gate_first
            # Just verify and proceed
            from llama.model import LoraInjectedLinear
            
            # Verify LoRA loading status
            loras_loaded = False
            total_modules = 0
            loaded_modules = 0
            
            for name, module in model.named_modules():
                if isinstance(module, LoraInjectedLinear):
                    total_modules += 1
                    if hasattr(module, 'corpus') and module.corpus is not None:
                        if 'loras' in module.corpus and module.corpus['loras'] is not None:
                            if len(module.corpus['loras']) > 0:
                                loaded_modules += 1
                                loras_loaded = True
            
            print(f"LoRA loading status: {loaded_modules}/{total_modules} modules have LoRAs")
            
            if not loras_loaded:
                print("Error: No LoRAs found in any module corpus after get_new_lora")
                print("This indicates a problem with the LoRA loading mechanism")
                print("Skipping evolutionary refinement for this user")
                
                anchor_usage_data[user_id] = {
                    'user_id': user_id,
                    'anchor_usage_log': anchor_usage_log,
                    'total_samples': len(anchor_usage_log),
                    'anchor_selection_summary': {},
                    'evolutionary_refinement': {
                        'enabled': False,
                        'error': 'LoRAs not loaded in corpus'
                    }
                }
            else:
                print(f"Proceeding with evolutionary refinement on {loaded_modules} modules")
            
            # Prepare target history for evaluation
            from prime_optimizer import prepare_target_history
            
            # Calculate evaluation samples based on percentage of user's history
            total_user_history = len(user['profile'])
            eval_samples = max(1, int(total_user_history * args.evo_eval_percentage / 100.0))
            print(f"Using {args.evo_eval_percentage}% of user's history: {eval_samples}/{total_user_history} samples")
            
            target_history = prepare_target_history(user, args, max_samples=eval_samples)
            
            if target_history:
                # Import evolutionary optimizer
                from prime_optimizer import evolutionary_weight_refinement, apply_refined_weights_to_model
                
                # === Prime Optimization with Per-Module Anchor Selection ===
                print(f"=== Prime Optimization ===")
                print(f"Anchor usage log: {len(anchor_usage_log)} modules")
                print("Using per-module anchor selection (each module keeps its own selected anchors)")
                
                # Run evolutionary refinement on all modules with their individual anchor selections
                refinement_results = evolutionary_weight_refinement(
                    model=model,
                    task_name=args.task_name,
                    anchor_usage_log=anchor_usage_log,  # Use original log with per-module selections
                    target_history=target_history,
                    optimization_budget=args.evo_budget,
                    privacy_coefficient=args.evo_privacy_coeff,
                    max_modules=args.evo_max_modules
                )
                
                # Apply refined weights to model
                apply_refined_weights_to_model(model, refinement_results)
                
                # Update anchor usage data with refinement info
                anchor_usage_data[user_id] = {
                    'user_id': user_id,
                    'anchor_usage_log': anchor_usage_log,
                    'total_samples': len(anchor_usage_log),
                    'anchor_selection_summary': {},
                    'evolutionary_refinement': {
                        'enabled': True,
                        'total_modules_refined': len(refinement_results),
                        'improved_modules': len([r for r in refinement_results if r['improvement'] > 0]),
                        'total_improvement': sum([r['improvement'] for r in refinement_results]),
                        'refinement_results': refinement_results
                    }
                }
                
                print(f"=== Evolutionary Refinement Completed for User {user_id} ===\n")
            else:
                print(f"Warning: No target history samples generated for user {user_id}")
                print(f"  - User profile length: {len(user['profile'])}")
                print(f"  - Requested eval samples: {eval_samples}")
                print(f"  - This may be due to profile data format issues")
                print(f"  - Skipping evolutionary refinement for this user")
                anchor_usage_data[user_id] = {
                    'user_id': user_id,
                    'anchor_usage_log': anchor_usage_log,
                    'total_samples': len(anchor_usage_log),
                    'anchor_selection_summary': {}
                }
        else:
            anchor_usage_data[user_id] = {
                'user_id': user_id,
                'anchor_usage_log': anchor_usage_log,
                'total_samples': len(anchor_usage_log),
                'anchor_selection_summary': {}
            }
        
        # Create summary of anchor usage
        anchor_counts = {}
        if anchor_usage_log:
            all_selected_anchors = []
            all_weights = []
            all_cosine_scores = []
            selected_cosine_scores = []  # Only cosine scores of selected anchors
            
            for entry in anchor_usage_log:
                all_selected_anchors.extend(entry['selected_anchors'])
                all_weights.extend(entry['anchor_weights'])
                all_cosine_scores.extend(entry['all_cosine_scores'])
                
                # Extract cosine scores of only selected anchors
                selected_anchors = entry['selected_anchors']
                all_scores = entry['all_cosine_scores']
                for anchor_idx in selected_anchors:
                    if anchor_idx < len(all_scores):
                        selected_cosine_scores.append(all_scores[anchor_idx])
            
            # Count anchor usage frequency
            for anchor_idx in all_selected_anchors:
                anchor_counts[anchor_idx] = anchor_counts.get(anchor_idx, 0) + 1
            
            anchor_usage_data[user_id]['anchor_selection_summary'] = {
                'most_used_anchors': sorted(anchor_counts.items(), key=lambda x: x[1], reverse=True)[:10],
                'average_weights': np.mean(all_weights) if all_weights else 0,
                'average_cosine_scores': np.mean(selected_cosine_scores) if selected_cosine_scores else 0,  # Changed to selected anchors only
                'total_anchor_selections': len(all_selected_anchors),
                'anchor_counts': anchor_counts
            }
        
        # Disable tracking to save memory
        model.disable_anchor_tracking()

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print("Selecting time {}".format(total_time_str))

        # Clear memory after each user
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Inference stage
        
        # Use appropriate tokenizer path based on model type
        tokenizer_path = args.hf_model_path if args.model_type == "hf_standard" else args.tokenizer_path
        generator = load_generator_from_trained(model, tokenizer_path, args.model_type)
        test_batch_list, test_id_list, test_user_id_list, test_question_list = process_test_data(user, batch_size=args.batch_size, k_list=args.k_list)


        for idx, setting in enumerate(test_batch_list):
            all_results = []

            for batch in setting:
                results = generator.generate(batch, max_gen_len=args.max_gen_len, temperature=args.temperature, top_p=args.top_p)
                all_results += results
                # print(results)

            for i in range(len(all_results)):
                output = all_results[i].replace(test_question_list[idx][i], "")
                pred_all[idx].append({
                    "id": test_id_list[i],
                    "user_id": test_user_id_list[i],  # Add user ID
                    "output": output,
                    })

        test_batch_list, test_id_list, test_user_id_list, test_question_list = process_profile_test_data(user, batch_size=args.batch_size, k_list=args.k_list)


        for idx, setting in enumerate(test_batch_list):
            all_results = []

            for batch in setting:
                results = generator.generate(batch, max_gen_len=args.max_gen_len, temperature=args.temperature, top_p=args.top_p)
                all_results += results
                # print(results)

            for i in range(len(all_results)):
                output = all_results[i].replace(test_question_list[idx][i], "")
                retrieval_pred_all[idx].append({
                    "id": test_id_list[i],
                    "user_id": test_user_id_list[i],  # Add user ID
                    "output": output,
                    })


    name_list = ['NP'] + args.k_list

    for idx, name in enumerate(name_list):
        output_file = {
            'task': name2taskid[args.task_name],
            'golds': pred_all[idx],
            'anchor_usage_data': anchor_usage_data,  # Add anchor usage data
        }
        if args.sample:
            with open(os.path.join(args.output_dir, 'output-Composition-topk{}-k{}-epoch{}-aggtemp{}-sample-topk{}-temp{}-recent{}.json'.format(args.topk, name, args.epochs, args.agg_temperature, args.sample_topk, args.sample_temperature, args.recent_k)), 'w') as f:
                json.dump(output_file, f, indent=4)
        elif args.sample_top_p is not None:
            with open(os.path.join(args.output_dir, 'output-Composition-topk{}-k{}-epoch{}-aggtemp{}-topp{}-sampletemp{}-recent{}.json'.format(args.topk, name, args.epochs, args.agg_temperature, args.sample_top_p, args.sample_temperature, args.recent_k)), 'w') as f:
                json.dump(output_file, f, indent=4)
        else:
            with open(os.path.join(args.output_dir, 'output-Composition-topk{}-k{}-epoch{}-aggtemp{}-greedy-recent{}.json'.format(args.topk, name, args.epochs, args.agg_temperature, args.sample_top_p, args.sample_temperature, args.recent_k)), 'w') as f:
                json.dump(output_file, f, indent=4)

    for idx, name in enumerate(name_list):
        output_file = {
            'task': name2taskid[args.task_name],
            'golds': retrieval_pred_all[idx],
            'anchor_usage_data': anchor_usage_data,  # Add anchor usage data
        }
        if args.sample:
            with open(os.path.join(args.output_dir, 'output-Composition-topk{}-k{}-epoch{}-aggtemp{}-sample-topk{}-temp{}-recent{}-profile.json'.format(args.topk, name, args.epochs, args.agg_temperature, args.sample_topk, args.sample_temperature, args.recent_k)), 'w') as f:
                json.dump(output_file, f, indent=4)
        elif args.sample_top_p is not None:
            with open(os.path.join(args.output_dir, 'output-Composition-topk{}-k{}-epoch{}-aggtemp{}-topp{}-sampletemp{}-recent{}-profile.json'.format(args.topk, name, args.epochs, args.agg_temperature, args.sample_top_p, args.sample_temperature, args.recent_k)), 'w') as f:
                json.dump(output_file, f, indent=4)
        else:
            with open(os.path.join(args.output_dir, 'output-Composition-topk{}-k{}-epoch{}-aggtemp{}-greedy-recent{}-profile.json'.format(args.topk, name, args.epochs, args.agg_temperature, args.recent_k)), 'w') as f:
                json.dump(output_file, f, indent=4)


if __name__ == "__main__":

    # args = get_args_parser()
    # args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
