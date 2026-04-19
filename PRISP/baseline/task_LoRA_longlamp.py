"""
LongLaMP version of task_LoRA.py.

- Training: uses real training data (LongLaMP train set) — (input, output) pairs with profile
  to build (prompt, full_prompt) and train LoRA.
- Inference: uses test data's query (input) to predict output; no test gold used at inference.
"""

import sys
import os
_PRISP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PRISP_ROOT, 'util'))
sys.path.insert(0, _PRISP_ROOT)
import importlib.util
_original_find_spec = importlib.util.find_spec

def _patched_find_spec(name, package=None):
    if name and 'flash_attn' in name:
        return None
    return _original_find_spec(name, package)

importlib.util.find_spec = _patched_find_spec

import argparse
import datetime
import json
import logging
import time
from pathlib import Path
from functools import partial

logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from engine_finetuning import train_one_epoch, load_model, load_generator_from_trained
from torch.utils.data import Dataset

from data_util import InstructionDataset, collate_fn
from data_util_longlamp import (
    load_longlamp_data,
    convert_longlamp_to_user_format,
    process_longlamp_train_data,
    process_longlamp_test_data,
    flatten_user_train_to_samples,
    flatten_user_test_to_samples,
)

torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_flash_sdp(True)
from tqdm import trange, tqdm



def get_args_parser():
    parser = argparse.ArgumentParser("LoRA training on LongLaMP (train data = real train, inference = test query)", add_help=False)
    parser.add_argument("--batch_size", default=6, type=int)
    parser.add_argument(
        "--batch_size_infer",
        default=None,
        type=int,
        help="Batch size for inference. If not set, defaults to --batch_size.",
    )
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--warmup_epochs", default=0, type=int)
    parser.add_argument("--accum_iter", default=1, type=int)

    parser.add_argument("--model_type", default="llama", type=str, choices=["llama", "hf_standard"])
    parser.add_argument("--llama_model_path", default=None, type=str)
    parser.add_argument("--tokenizer_path", default=None, type=str)
    parser.add_argument("--hf_model_path", default="google/gemma-2b", type=str)

    parser.add_argument(
        "--task_name",
        default="generation_abstract",
        type=str,
        choices=["generation_abstract", "topic_writing", "product_review_writing"],
        help="LongLaMP task name",
    )
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--w_lora", type=bool, default=True)
    parser.add_argument("--lora_alpha", type=int, default=16)

    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=0.3)
    parser.add_argument("--min_lr", type=float, default=0.0)

    # LongLaMP data
    parser.add_argument("--longlamp_train_data", type=str, default=None,
                        help="Path to LongLaMP training data (dir with train-*.parquet, or JSON). If None, set from task_name.")
    parser.add_argument("--longlamp_test_data", type=str, default=None,
                        help="Path to LongLaMP test data. If None, set from task_name.")
    parser.add_argument("--longlamp_user_train_data", type=str, default=None,
                        help="Optional: user-level train JSON (list of {user_id, profile, query}). Overrides longlamp_train_data.")
    parser.add_argument("--longlamp_user_test_data", type=str, default=None,
                        help="Optional: user-level test JSON. Overrides longlamp_test_data.")
    parser.add_argument("--longlamp_retriever", type=str, default="bm25", choices=["bm25", "contriver", "random", "rec"])
    parser.add_argument("--longlamp_num_support_profile", type=int, default=1)
    parser.add_argument("--recent_k", type=int, default=50, help="Max profile items per sample for training")

    parser.add_argument("--output_dir", default="./output/task_LoRA_longlamp", type=str)
    parser.add_argument("--log_dir", default="./output", type=str)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--lora_ckpt", default=None, help="Resume or load LoRA checkpoint")
    parser.add_argument("--resume_from_ckpt", action="store_true", help="Continue training from lora_ckpt")
    parser.add_argument("--grad_ckpt", type=bool, default=True)

    parser.add_argument("--pin_mem", action="store_true", default=True)
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")

    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max_gen_len", type=int, default=256, help="Max new tokens for LongLaMP (abstract/review can be long)")
    parser.add_argument("--k_list", type=list, default=[1])

    parser.add_argument("--infer", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument("--base_model_only", action="store_true", help="Inference with base model only (no LoRA)")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_train_samples_strategy", type=str, default="first", choices=["first", "random"])

    return parser


def main(args):
    torch.set_default_device("cuda")
    print("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(", ", ",\n"))

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True

    # ----- Load training data (real training data); skip when inference-only -----
    data_list = []
    if not args.infer:
        if args.longlamp_user_train_data:
            with open(args.longlamp_user_train_data, "r") as f:
                train_user_data = json.load(f)
            train_data_flat = flatten_user_train_to_samples(train_user_data)
            print(f"Loaded user-level train JSON: {len(train_user_data)} users -> {len(train_data_flat)} samples")
        else:
            train_data_raw = load_longlamp_data(args.longlamp_train_data, data_type="train", task_name=args.task_name)
            train_data_flat = train_data_raw
            print(f"Loaded LongLaMP train data: {len(train_data_flat)} samples")

        data_list = process_longlamp_train_data(train_data_flat, args)
        print(f"Processed training examples: {len(data_list)}")

        if args.max_train_samples is not None and args.max_train_samples > 0:
            original_count = len(data_list)
            if original_count > args.max_train_samples:
                if getattr(args, "max_train_samples_strategy", "first") == "random":
                    sampled_idx = np.random.choice(original_count, size=args.max_train_samples, replace=False)
                    data_list = [data_list[i] for i in sampled_idx.tolist()]
                else:
                    data_list = data_list[: args.max_train_samples]
                print(f"Limited to {len(data_list)} training samples (from {original_count})")
            else:
                print(f"Using all {len(data_list)} samples (requested {args.max_train_samples})")

    # ----- Model -----
    use_lora = args.w_lora and not args.base_model_only
    lora_path = None if args.base_model_only else args.lora_ckpt

    if args.model_type == "hf_standard":
        model = load_model(
            ckpt_dir=args.hf_model_path,
            tokenizer_path=args.hf_model_path,
            max_seq_len=args.max_seq_len,
            max_batch_size=args.batch_size,
            lora_path=lora_path,
            w_lora=use_lora,
            grad_ckpt=args.grad_ckpt,
            lora_alpha=args.lora_alpha,
        )
    else:
        model = load_model(
            ckpt_dir=args.llama_model_path,
            tokenizer_path=args.tokenizer_path,
            max_seq_len=args.max_seq_len,
            max_batch_size=args.batch_size,
            lora_path=lora_path,
            w_lora=use_lora,
            grad_ckpt=args.grad_ckpt,
            lora_alpha=args.lora_alpha,
        )

    model.to(device)
    model.print_trainable_params()

    out_dir = args.output_dir
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    output_subdir = os.path.join(out_dir, "output")
    Path(output_subdir).mkdir(parents=True, exist_ok=True)

    if not args.infer:
        if args.resume_from_ckpt:
            if args.lora_ckpt is None:
                raise ValueError("--resume_from_ckpt requires --lora_ckpt")
            print(f"Resuming from checkpoint: {args.lora_ckpt}")
        else:
            print("Starting fresh training (resetting LoRA parameters)")
            model.reset_lora_parameters()

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
        print(f"Start training for {args.epochs} epochs")

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

        start_time = time.time()
        tokenizer_for_dataset = args.hf_model_path if args.model_type == "hf_standard" else args.tokenizer_path

        # Dataset/tokenization can be built once and reused across epochs.
        dataset_train = InstructionDataset(
            data_list=data_list,
            tokenizer_path=tokenizer_for_dataset,
            max_tokens=args.max_seq_len,
            model_type=args.model_type,
        )

        for epoch in trange(args.epochs):
            # Shuffle indices on CPU; no need to create them on CUDA and move back.
            indices = torch.randperm(len(dataset_train)).cpu().numpy()
            sampler = torch.utils.data.SubsetRandomSampler(indices)
            data_loader_train = torch.utils.data.DataLoader(
                dataset_train,
                sampler=sampler,
                batch_size=args.batch_size,
                drop_last=False,
                collate_fn=partial(collate_fn, max_length=args.max_seq_len, model_type=args.model_type),
            )
            train_stats = train_one_epoch(model, data_loader_train, optimizer, device, epoch, None, log_writer=None, args=args)

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                "epoch": epoch,
            }
            if "closs" in train_stats:
                log_stats["training_loss"] = train_stats["closs"]
                log_stats["learning_rate"] = train_stats.get("lr", 0.0)

            if out_dir:
                with open(os.path.join(out_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                    f.write(json.dumps(log_stats) + "\n")

        if args.model_type == "hf_standard":
            model.save_pretrained(out_dir)
            print(f"Saved PEFT adapter to: {out_dir}")
        else:
            torch.save(model.lora_state_dict(), os.path.join(out_dir, "lora_ckpt.pt"))
            print(f"Saved LoRA checkpoint to: {os.path.join(out_dir, 'lora_ckpt.pt')}")

        total_time = time.time() - start_time
        print("Training time {}".format(str(datetime.timedelta(seconds=int(total_time)))))

    # ----- Inference: test data query -> predict output -----
    model.eval()
    model.train(False)
    is_hf_standard = hasattr(model, "config") and hasattr(model.config, "model_type")
    if is_hf_standard:
        generator = model
    else:
        generator = load_generator_from_trained(model, args.tokenizer_path)

    # Load test data (for inference only; test query input -> predict output)
    if args.longlamp_user_test_data:
        with open(args.longlamp_user_test_data, "r") as f:
            test_user_data = json.load(f)
        test_data_flat = flatten_user_test_to_samples(test_user_data)
        print(f"Loaded user-level test JSON: {len(test_user_data)} users -> {len(test_data_flat)} test samples")
    else:
        test_data_flat = load_longlamp_data(args.longlamp_test_data, data_type="test", task_name=args.task_name)
        print(f"Loaded LongLaMP test data: {len(test_data_flat)} samples")

    test_batch_list, test_id_list, test_user_id_list, all_test_question_list = process_longlamp_test_data(
        test_data_flat, batch_size=args.batch_size_infer, k_list=args.k_list, args=args
    )
    name_list = ["NP"] + args.k_list

    for idx, setting in enumerate(test_batch_list):
        all_results = []
        pred_all = []
        with torch.no_grad():
            for batch in tqdm(setting, desc=f"Inference k={name_list[idx]}"):
                if is_hf_standard:
                    # test_batch_list entries are lists of prompt strings; always tokenize here.
                    encoded = generator._hf_tokenizer(
                        batch,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        add_special_tokens=True,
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
                        pad_token_id=getattr(generator.config, "pad_token_id", None),
                        eos_token_id=getattr(generator.config, "eos_token_id", None),
                    )
                    input_length = input_ids.shape[1]
                    new_sequences = full_sequences[:, input_length:]
                    results = [generator._hf_tokenizer.decode(seq, skip_special_tokens=True) for seq in new_sequences]
                else:
                    results = generator.generate(batch, max_gen_len=args.max_gen_len, temperature=args.temperature, top_p=args.top_p)
                all_results += results

        for i in range(len(all_results)):
            output = all_results[i].strip() if is_hf_standard else all_results[i].replace(all_test_question_list[idx][i], "")
            pred_all.append({
                "id": test_id_list[i],
                "user_id": test_user_id_list[i],
                "output": output.strip(),
            })

        # LongLaMP has no LaMP-style "profile" (user summary); only NP + k_list settings.
        task_id = args.task_name  # LongLaMP uses task name as id
        output_file = {"task": task_id, "golds": pred_all}
        out_path = os.path.join(out_dir, "output", f"output-task-k{name_list[idx]}-no-profile.json")
        with open(out_path, "w") as f:
            json.dump(output_file, f, indent=4)
        print(f"Saved {len(pred_all)} predictions to {out_path}")

    if is_hf_standard:
        try:
            from engine_finetuning import clear_torch_cache
            clear_torch_cache()
        except Exception:
            pass
    print("Done.")


if __name__ == "__main__":
    args = get_args_parser().parse_args()

    task_to_dir = {
        "generation_abstract": "abstract_generation_user",
        "product_review_writing": "product_review_user",
        "topic_writing": "topic_writing_user",
    }
    if args.longlamp_train_data is None:
        if args.task_name in task_to_dir:
            args.longlamp_train_data = f"./data/LongLaMP/{task_to_dir[args.task_name]}"
        else:
            raise ValueError(f"Unknown task_name '{args.task_name}'. Set --longlamp_train_data.")
    if args.longlamp_test_data is None:
        if args.task_name in task_to_dir:
            args.longlamp_test_data = f"./data/LongLaMP/{task_to_dir[args.task_name]}"
        else:
            raise ValueError(f"Unknown task_name '{args.task_name}'. Set --longlamp_test_data.")

    if not hasattr(args, "output_dir") or args.output_dir == "./output/task_LoRA_longlamp":
        args.output_dir = f"./output/{args.task_name}/task_LoRA_longlamp"

    # Default inference batch size to training batch size if not explicitly set
    if args.batch_size_infer is None:
        args.batch_size_infer = args.batch_size

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
