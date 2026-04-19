"""
DoMIX bridge training data utilities.

This module intentionally contains *task/data/prompt* dependent logic, so that
`engine_finetuning.py` stays generic and `task_domix_bridge_train.py` can stay
as a thin experiment entrypoint.
"""

from __future__ import annotations

import copy
import json
import os
from functools import partial
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from rank_bm25 import BM25Okapi

from utils import (
    split_batch,
    get_first_k_tokens,
    extract_citation_title,
    extract_option,
    extract_movie,
    extract_news_cat,
    extract_news_headline,
    extract_product_review,
    extract_scholarly_title,
    extract_tweet_paraphrasing,
)


class InstructionDataset(Dataset):
    def __init__(
        self,
        data_list: List[Dict[str, str]],
        tokenizer_path: str,
        max_tokens: int = 2048,
        model_type: str = "llama",
    ):
        self.ann = data_list
        self.max_words = max_tokens
        self.model_type = model_type

        if model_type == "hf_standard":
            try:
                from transformers import AutoTokenizer
            except ImportError as e:
                raise ImportError(
                    "transformers is required for HF standard models. pip install transformers"
                ) from e

            self.tokenizer1 = AutoTokenizer.from_pretrained(tokenizer_path)
            if self.tokenizer1.pad_token is None:
                self.tokenizer1.pad_token = self.tokenizer1.eos_token
        elif model_type == "llama":
            from llama import Tokenizer

            self.tokenizer1 = Tokenizer(model_path=tokenizer_path + "/tokenizer.model")
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

    def __len__(self) -> int:
        return len(self.ann)

    def _truncate_prompt_string(self, prompt_str, output_str, max_tokens):
        """Truncate prompt string from the left so that prompt + output fits in max_tokens.

        Measures token lengths to decide how many characters to remove from the
        prompt.  Returns the (possibly truncated) prompt string.
        """
        if self.model_type == "llama":
            prompt_tok_len = len(self.tokenizer1.encode(prompt_str, bos=True, eos=False))
            output_tok_len = len(self.tokenizer1.encode(output_str, bos=False, eos=True))
        else:
            prompt_tok_len = len(self.tokenizer1(prompt_str, add_special_tokens=True)["input_ids"])
            output_tok_len = len(self.tokenizer1(output_str, add_special_tokens=False)["input_ids"])

        if prompt_tok_len + output_tok_len <= max_tokens:
            return prompt_str  # fits, no truncation needed

        # If output alone exceeds max_tokens, drop prompt entirely so output
        # fills the space (it will be truncated from the right by the tokenizer,
        # but at least some output labels will exist for loss computation).
        if output_tok_len >= max_tokens:
            return ""

        # Binary search for the longest prompt suffix that keeps total <= max_tokens.
        # We always keep at least a small prefix for the BOS / context.
        lo, hi = 0, len(prompt_str)
        best = lo
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = prompt_str[mid:]
            if self.model_type == "llama":
                cand_len = len(self.tokenizer1.encode(candidate, bos=True, eos=False))
            else:
                cand_len = len(self.tokenizer1(candidate, add_special_tokens=True)["input_ids"])
            if cand_len + output_tok_len <= max_tokens:
                best = mid
                hi = mid - 1  # try keeping more (smaller mid)
            else:
                lo = mid + 1  # need to cut more
        return prompt_str[best:]

    def __getitem__(self, index: int):
        ann = self.ann[index]
        prompt_str = ann["prompt"]
        full_prompt_str = ann["full_prompt"]

        # Extract the output string (portion of full_prompt after prompt)
        if full_prompt_str.startswith(prompt_str):
            output_str = full_prompt_str[len(prompt_str):]
        else:
            output_str = full_prompt_str

        # Truncate prompt string from left if prompt + output exceeds max_seq_len
        truncated_prompt_str = self._truncate_prompt_string(prompt_str, output_str, self.max_words)

        # Rebuild full_prompt with the (possibly truncated) prompt
        truncated_full_str = truncated_prompt_str + output_str

        if self.model_type == "llama":
            prompt = torch.tensor(self.tokenizer1.encode(truncated_prompt_str, bos=True, eos=False), dtype=torch.int64)
            example = torch.tensor(self.tokenizer1.encode(truncated_full_str, bos=True, eos=True), dtype=torch.int64)
        else:
            ids_full = self.tokenizer1(
                truncated_full_str,
                return_tensors="pt",
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_words,
            )["input_ids"][0]

            ids_prompt = self.tokenizer1(
                truncated_prompt_str,
                return_tensors="pt",
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_words,
            )["input_ids"][0]

            prompt_len = len(ids_prompt)

            # Verify prompt is a prefix of full; if not, use prompt length as-is
            if prompt_len <= len(ids_full) and torch.equal(ids_prompt, ids_full[:prompt_len]):
                prompt = ids_full[:prompt_len]
            else:
                prompt = ids_prompt

            example = ids_full

        labels = copy.deepcopy(example)
        labels[: len(prompt)] = -1

        return example, labels, prompt


def collate_fn(batch, max_length: int = 2048, model_type: str = "llama"):
    examples, labels, prompts = zip(*batch)

    trimmed_examples = [example[:max_length] for example in examples]
    trimmed_labels = [label[:max_length] for label in labels]

    max_length = min(max([len(example) for example in trimmed_examples]), max_length)

    padded_examples = torch.stack(
        [
            torch.cat((example, torch.zeros(max_length - len(example), dtype=torch.int64) - 1))
            if len(example) < max_length
            else example
            for example in trimmed_examples
        ]
    )
    padded_labels = torch.stack(
        [
            torch.cat((label, torch.zeros(max_length - len(label), dtype=torch.int64) - 1))
            if len(label) < max_length
            else label
            for label in trimmed_labels
        ]
    )

    example_masks = padded_examples.ge(0)
    label_masks = padded_labels.ge(0)

    padded_examples[~example_masks] = 0

    if model_type == "hf_standard":
        padded_labels[padded_labels == -1] = -100
        padded_labels[~label_masks] = -100
    else:
        padded_labels[~label_masks] = 0

    return padded_examples, padded_labels, example_masks.float()


def _get_extract_article_fn(task_name: str):
    if task_name == "movie_tagging":
        return extract_movie, True
    if task_name == "news_categorize":
        return extract_news_cat, True
    if task_name == "news_headline":
        return extract_news_headline, True
    if task_name == "product_rating":
        return extract_product_review, True
    if task_name == "scholarly_title":
        return extract_scholarly_title, True
    if task_name == "tweet_paraphrase":
        return extract_tweet_paraphrasing, True
    if task_name == "citation":
        return extract_citation_title, True
    # LongLaMP tasks: return identity function (input is already the article)
    if task_name in ["abstract_generation", "topic_writing", "product_review"]:
        return lambda x: x, True
    raise ValueError(f"Unsupported task_name: {task_name}")


def process_train_data_from_history(
    data: Sequence[Dict[str, Any]],
    args,
    all_profile: Dict[str, str],
    recent_k: int | None = None,
):
    if recent_k is None:
        recent_k = args.recent_k

    train_data: List[Dict[str, str]] = []
    _, format_flag = _get_extract_article_fn(args.task_name)

    prompt_file = "./prompt/prompt.json"
    with open(prompt_file, "r") as f:
        prompt_template = json.load(f)

    for user in tqdm(data, desc="Processing target user history"):
        user_profile = all_profile[str(user["user_id"])]

        if not getattr(args, "oppu", False):
            for idx, q in enumerate(user["profile"][-recent_k:]):
                for key, value in q.items():
                    q[key] = get_first_k_tokens(q[key], 768)

                prompt = prompt_template[args.task_name]["OPPU_input"].format(**q)
                full_prompt = prompt_template[args.task_name]["OPPU_full"].format(**q)

                if idx != 0 and format_flag:
                    k = 1
                    visible_history_list = user["profile"][:idx]

                    for p in visible_history_list:
                        for key, value in p.items():
                            p[key] = get_first_k_tokens(p[key], 368)

                    history_list = [
                        prompt_template[args.task_name]["retrieval_history"].format(**p)
                        for p in visible_history_list
                    ]
                    tokenized_corpus = [doc.split(" ") for doc in history_list]
                    bm25 = BM25Okapi(tokenized_corpus)

                    tokenized_query = (
                        prompt_template[args.task_name]["retrieval_query"].format(**q).split(" ")
                    )
                    retrieved_history = bm25.get_top_n(tokenized_query, history_list, n=k)
                    history_string = "".join(retrieved_history)

                    prompt = f"### User History:\n{history_string}\n\n" + prompt
                    full_prompt = f"### User History:\n{history_string}\n\n" + full_prompt

                    prompt = f"### User Profile:\n{user_profile}\n\n" + prompt
                    full_prompt = f"### User Profile:\n{user_profile}\n\n" + full_prompt

                train_data.append({"prompt": prompt, "full_prompt": full_prompt})

        for q in user["profile"][-recent_k:]:
            for key, value in q.items():
                q[key] = get_first_k_tokens(q[key], 768)

            prompt = prompt_template[args.task_name]["OPPU_input"].format(**q)
            full_prompt = prompt_template[args.task_name]["OPPU_full"].format(**q)
            train_data.append({"prompt": prompt, "full_prompt": full_prompt})

    return train_data


def process_profile_test_data(data, batch_size: int, k_list: List[int], args, all_profile: Dict[str, str]):
    out_list = []
    test_question_list: List[str] = []
    question_id_list: List[str] = []
    user_id_list: List[str] = []
    retrieval_test_question_list = [[] for _ in range(len(k_list))]

    extract_article, _ = _get_extract_article_fn(args.task_name)

    prompt_file = "./prompt/prompt.json"
    with open(prompt_file, "r") as f:
        prompt_template = json.load(f)

    for user in data:
        user_profile = all_profile[str(user["user_id"])]

        for q in user["query"]:
            if args.task_name == "citation":
                test_question = q["input"]
                test_article = extract_citation_title(test_question)
                option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                test_article = get_first_k_tokens(test_article, 768) if test_article else ""
                test_prompt = prompt_template[args.task_name]["prompt"].format(test_article, option1, option2)
            else:
                test_question = q["input"]
                test_article = extract_article(test_question)
                test_prompt = prompt_template[args.task_name]["prompt"].format(test_article)

            test_prompt = f"### User Profile:\n{user_profile}\n\n" + test_prompt
            test_question_list.append(test_prompt)
            question_id_list.append(q["id"])
            user_id_list.append(str(user["user_id"]))

        visible_history_list = user["profile"]
        for p in visible_history_list:
            for key, value in p.items():
                p[key] = get_first_k_tokens(p[key], 368)

        history_list = [prompt_template[args.task_name]["retrieval_history"].format(**p) for p in visible_history_list]
        tokenized_corpus = [doc.split(" ") for doc in history_list]
        bm25 = BM25Okapi(tokenized_corpus)

        for idx, k in enumerate(k_list):
            for q in user["query"]:
                test_question = q["input"]
                test_article = extract_article(test_question)
                tokenized_query = prompt_template[args.task_name]["retrieval_query_wokey"].format(test_article).split(" ")
                retrieved_history = bm25.get_top_n(tokenized_query, history_list, n=k)
                history_string = "".join(retrieved_history)

                if args.task_name == "citation":
                    option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                    test_prompt = prompt_template[args.task_name]["prompt"].format(test_article, option1, option2)
                else:
                    test_prompt = prompt_template[args.task_name]["prompt"].format(test_article)

                test_prompt = f"### User History:\n{history_string}\n\n" + test_prompt
                test_prompt = f"### User Profile:\n{user_profile}\n\n" + test_prompt
                retrieval_test_question_list[idx].append(test_prompt)

    test_batch_list = split_batch(test_question_list, batch_size)
    out_list.append(test_batch_list)
    for i, k in enumerate(k_list):
        out_list.append(split_batch(retrieval_test_question_list[i], batch_size))

    all_test_question_list = [test_question_list] + retrieval_test_question_list
    return out_list, question_id_list, user_id_list, all_test_question_list


def process_test_data(data, batch_size: int, k_list: List[int], args, all_profile: Dict[str, str]):
    out_list = []
    test_question_list: List[str] = []
    question_id_list: List[str] = []
    user_id_list: List[str] = []
    retrieval_test_question_list = [[] for _ in range(len(k_list))]

    extract_article, _ = _get_extract_article_fn(args.task_name)

    prompt_file = "./prompt/prompt.json"
    with open(prompt_file, "r") as f:
        prompt_template = json.load(f)

    for user in data:
        _ = all_profile.get(str(user["user_id"]), "")

        for q in user["query"]:
            if args.task_name == "citation":
                test_question = q["input"]
                test_article = extract_citation_title(test_question)
                option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                test_article = get_first_k_tokens(test_article, 768) if test_article else ""
                test_prompt = prompt_template[args.task_name]["prompt"].format(test_question, option1, option2)
            else:
                test_question = q["input"]
                test_article = extract_article(test_question)
                test_prompt = prompt_template[args.task_name]["prompt"].format(test_article)

            test_question_list.append(test_prompt)
            question_id_list.append(q["id"])
            user_id_list.append(str(user["user_id"]))

        visible_history_list = user["profile"]
        for p in visible_history_list:
            for key, value in p.items():
                p[key] = get_first_k_tokens(p[key], 368)

        history_list = [prompt_template[args.task_name]["retrieval_history"].format(**p) for p in visible_history_list]
        tokenized_corpus = [doc.split(" ") for doc in history_list]
        bm25 = BM25Okapi(tokenized_corpus)

        for idx, k in enumerate(k_list):
            for q in user["query"]:
                test_question = q["input"]
                test_article = extract_article(test_question)
                tokenized_query = prompt_template[args.task_name]["retrieval_query_wokey"].format(test_article).split(" ")
                retrieved_history = bm25.get_top_n(tokenized_query, history_list, n=k)
                history_string = "".join(retrieved_history)

                if args.task_name == "citation":
                    option1, option2 = extract_option(test_question, 1), extract_option(test_question, 2)
                    test_prompt = prompt_template[args.task_name]["prompt"].format(test_article, option1, option2)
                else:
                    test_prompt = prompt_template[args.task_name]["prompt"].format(test_article)

                test_prompt = f"### User History:\n{history_string}\n\n" + test_prompt
                retrieval_test_question_list[idx].append(test_prompt)

    test_batch_list = split_batch(test_question_list, batch_size)
    out_list.append(test_batch_list)
    for i, k in enumerate(k_list):
        out_list.append(split_batch(retrieval_test_question_list[i], batch_size))

    all_test_question_list = [test_question_list] + retrieval_test_question_list
    return out_list, question_id_list, user_id_list, all_test_question_list


