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

def extract_article(text):
    marker = "] description: "
    # Find the position of the marker in the text
    marker_pos = text.find(marker)
    # Check if the marker is found
    if marker_pos == -1:
        raise ValueError()

    # Extract the string after the marker
    extracted_string = text[marker_pos + len(marker):]

    return extracted_string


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
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--max_step", default=100, type=int)

    parser.add_argument("--warmup_epochs", default=0, type=int)

    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)",
    )

    # Model parameters
    parser.add_argument("--model_type", default="llama", type=str, choices=["llama", "hf_standard"], help="type of model to use: 'llama' (legacy LLaMA-2) or 'hf_standard' (Gemma/LLaMA-3/Qwen/etc.)")
    parser.add_argument("--llama_model_path", default="None", type=str, help="path of llama model")
    parser.add_argument("--tokenizer_path", default="None", type=str, help="path of llama model tokenizer")
    parser.add_argument("--hf_model_path", default="google/gemma-2b", type=str, help="path or hub id of HF standard model (Gemma/LLaMA-3/Qwen/etc.)")

    parser.add_argument("--task_name", default="movie_tagging", type=str, metavar="MODEL", help="name of the task")

    parser.add_argument("--model", default="llama7B_lora", type=str, metavar="MODEL", help="Name of model to train")
    parser.add_argument("--max_seq_len", type=int, default=3000, metavar="LENGTH", help="the maximum sequence length")
    parser.add_argument("--max_length", type=int, default=3000, metavar="LENGTH", help="the maximum length for HuggingFace models")
    
    parser.add_argument("--w_lora", type=bool, default=True, help="use lora or not")
    parser.add_argument("--lora_alpha", type=int, default=8, help="lora alpha parameter for scaling")
    parser.add_argument("--use_bridge", type=str, default="none", choices=['xavier', 'uniform', 'none'],
                       help="Bridge matrix initialization method: 'xavier' for xavier initialization, 'uniform' for uniform initialization, 'none' for no bridge")
    parser.add_argument("--bridge_dim", type=int, default=None, help="bridge matrix dimension (defaults to lora_r if None)")

    # Optimizer parameters
    parser.add_argument("--weight_decay", type=float, default=0.01, help="weight decay (default: 0.05)")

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


    # Dataset parameters
    parser.add_argument("--output_dir", default="./output/movie_tagging/Anchor_PEFT/LoRA", help="path where to save, empty for no saving")

    parser.add_argument("--log_dir", default="./output", help="path where to tensorboard log")
    parser.add_argument("--device", default="cuda", help="device to use for training / testing")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--lora_ckpt", default='./output/movie_tagging/task-base_LLM/lora_ckpt.pt', help="resume lora from checkpoint")
    parser.add_argument("--grad_ckpt", type=bool, default=True, help="whether to user gradient checkpoint, recommend TRUE!!")

    parser.add_argument("--anchor_path", default='./anchor_selection/history_avg/anchor_user_idx.pt', help="resume lora from checkpoint")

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
    parser.add_argument("--recent_k", type=int, default=50, help="number of recent profile items to use for training (None = use all)")

    return parser


# Initialize args as None - will be set in __main__ block
args = None
all_profile = None

import random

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
    
    with open('./prompt/prompt.json', 'r') as f:
        prompt_template = json.load(f)

    user_profile = all_profile[str(user['user_id'])]
    
    # Decide how many recent samples to use
    _recent_k = args.recent_k if recent_k_override is None else recent_k_override
    # Use all profile items if recent_k is None, otherwise use recent_k items
    profile_slice = user['profile'][-_recent_k:] if _recent_k is not None else user['profile']
    
    for idx, q in enumerate(profile_slice):
        for key, value in q.items():
            q[key] = get_first_k_tokens(q[key], 768)

        prompt = prompt_template[args.task_name]['OPPU_input'].format(**q)
        full_prompt = prompt_template[args.task_name]['OPPU_full'].format(**q)
        
        if idx != 0 and format_flag==True:
            # k = random.sample([1,2,4], 1)[0]
            # for k in k_list:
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
    
    for q in profile_slice:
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
    
    anchor_data = torch.load(args.anchor_path, map_location='cpu', weights_only=False)
    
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
            use_bridge=args.use_bridge,
            bridge_dim=args.bridge_dim,
            lora_alpha=args.lora_alpha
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
            use_bridge=args.use_bridge,
            bridge_dim=args.bridge_dim,
            lora_alpha=args.lora_alpha
        )

    model.to(device)
    model.print_trainable_params()
    
    # Merge LoRA parameters (verification is done inside merge_lora_parameters)
    model.merge_lora_parameters()
    print('✓ LoRA parameters merged')

    sample_q_proj_name = "model.layers.0.self_attn.q_proj.weight"
    sample_q_proj_param = next((p for n, p in model.named_parameters() if sample_q_proj_name in n), None)
    if sample_q_proj_param is not None:
        final_norm = sample_q_proj_param.data.norm().item()
        print(f"Final Base Model Q_proj Norm: {final_norm:.6f}")
    else:
        print(f"Could not find Q_proj weight in merged model.")


    # print("Model = %s" % str(model))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)

    pred_all = [[] for _ in range(len(args.k_list)+1)]

    for idx in tqdm(range(len(anchor_idx))):
        idx_all_test = anchor_idx[idx]
        user = all_user_data[idx_all_test]

        user_out_dir = os.path.join(args.output_dir, 'user_{}'.format(user['user_id']))

        Path(user_out_dir).mkdir(parents=True, exist_ok=True)
        
        # Reset GPU memory statistics for each user
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

        model.reset_lora_parameters()
        # Make bridge trainable when use_bridge is enabled; otherwise keep LoRA-only
        if args.use_bridge != "none":
            # For both llama2 and hf_standard, manually set trainable parameters
            for name, param in model.named_parameters():
                if ("lora" in name) or ("bridge_matrix" in name and "domix_bridge_matrix" not in name):
                    param.requires_grad = True
                else:
                    param.requires_grad = False
        else:
            # Use the model's set_lora_trainable() method (works for both llama2 and hf_standard)
            model.set_lora_trainable()
        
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
        # param_groups = optim_factory.param_groups_weight_decay(model_without_ddp, args.weight_decay)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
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

        # 1) Live model bridge norms before saving
        try:
            printed = 0
            for name, param in model.named_parameters():
                if "bridge_matrix" in name and "domix_bridge_matrix" not in name:
                    n = param.data.float().norm().item()
                    print(f"[PEFT][user {user['user_id']}] bridge param norm {name}: {n:.6f}")
                    printed += 1
                    if printed >= 5:
                        break
            if printed == 0:
                print(f"[PEFT][user {user['user_id']}] No per-anchor bridge_matrix parameters found")
        except Exception as e:
            print(f"[PEFT] Error printing bridge norms: {e}")

        # Save LoRA checkpoint
        # For HuggingFace standard models, use PEFT format (adapter_model.safetensors, adapter_config.json)
        # For legacy LLaMA-2 models, use .pt format (backward compatibility)
        if args.model_type == "hf_standard":
            # Use HuggingFace PEFT standard save_pretrained method
            model.save_pretrained(user_out_dir)
            print(f"✓ Saved PEFT adapter to: {user_out_dir}")
            
            # Verify saved PEFT adapter has bridge tensors (if use_bridge is enabled)
            if args.use_bridge != "none":
                try:
                    from safetensors.torch import load_file
                    safetensors_path = os.path.join(user_out_dir, 'adapter_model.safetensors')
                    if os.path.exists(safetensors_path):
                        sd = load_file(safetensors_path)
                        keys = [k for k in sd.keys() if 'bridge_matrix' in k and 'domix_bridge_matrix' not in k]
                        tail = ' ...' if len(keys) > 5 else ''
                        print(f"[PEFT][user {user['user_id']}] saved bridge keys: {keys[:5]}{tail}")
                        for k in keys[:5]:
                            n = sd[k].float().norm().item()
                            print(f"[PEFT][user {user['user_id']}] saved bridge norm {k}: {n:.6f}")
                        if not keys:
                            print(f"[PEFT][user {user['user_id']}] No bridge_matrix keys in saved checkpoint!")
                except Exception as e:
                    print(f"[PEFT] Error verifying saved bridge matrices: {e}")
        else:
            # Legacy LLaMA-2: save as .pt file
            torch.save(model.lora_state_dict(), os.path.join(user_out_dir, 'lora_ckpt.pt'))
            print(f"✓ Saved LoRA checkpoint to: {os.path.join(user_out_dir, 'lora_ckpt.pt')}")
            
            # Verify saved file has bridge tensors and print first few norms
            try:
                ckpt_path = os.path.join(user_out_dir, 'lora_ckpt.pt')
                sd = torch.load(ckpt_path, map_location='cpu')
                keys = [k for k in sd.keys() if 'bridge_matrix' in k and 'domix_bridge_matrix' not in k]
                tail = ' ...' if len(keys) > 5 else ''
                print(f"[PEFT][user {user['user_id']}] saved bridge keys: {keys[:5]}{tail}")
                for k in keys[:5]:
                    n = sd[k].float().norm().item()
                    print(f"[PEFT][user {user['user_id']}] saved bridge norm {k}: {n:.6f}")
                if not keys:
                    print(f"[PEFT][user {user['user_id']}] No bridge_matrix keys in saved checkpoint!")
            except Exception as e:
                print(f"[PEFT] Error verifying saved bridge matrices: {e}")
    
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print("Training time {}".format(total_time_str))


if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    # args.test_data_path = f"./data/{args.task_name}/test_100/user_test_100.json"
    args.train_data_path = f"./data/{args.task_name}/user_base_LLM.json"
    args.test_data_path = f"./data/{args.task_name}/user_anchor_candidate.json"

    with open(f'./data/{args.task_name}/profile-id2text.json', 'r') as f:
        all_profile = json.load(f)
    
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
