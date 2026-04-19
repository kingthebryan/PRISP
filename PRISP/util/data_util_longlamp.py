"""
LongLaMP dataset utilities for task_domix_bridge_train_longlamp.py
"""

import json
import os
import random
from typing import Dict, List, Any, Sequence
from functools import partial

from tqdm import tqdm
from rank_bm25 import BM25Okapi
from data_util import split_batch, InstructionDataset, collate_fn


def extract_first_750_words(text):
    """Extract first 750 words from text."""
    words = text.split()
    first_750_words = words[:750]
    extracted_text = ' '.join(first_750_words)
    return extracted_text


def extract_input_string(input_string):
    """Extract input string (returns as-is for LongLaMP)."""
    return input_string


def extract_before_bullets(input_string):
    """Extract text after 'items:' marker."""
    bullet_points_index = input_string.find("items:")
    if bullet_points_index == -1:
        return input_string  # Return full string if "items:" not found
    return input_string[bullet_points_index + len('items:'):].strip()


def generate_query_for_topic_writing(inp, profile):
    """Generate query and corpus for topic writing retrieval."""
    corpus = []
    for x in profile:
        # LongLaMP topic-writing profiles can vary by preprocessing/version.
        # Prefer (input, output) pairs, but fall back to other common fields or stringification.
        if isinstance(x, dict):
            inp_part = str(x.get("input", "") or x.get("summary", "") or x.get("prompt", "") or "")
            out_part = str(x.get("output", "") or x.get("text", "") or x.get("content", "") or "")
            if inp_part or out_part:
                corpus.append(f"{inp_part} {out_part}".strip())
            else:
                # If dict has unexpected schema, concatenate all values as retrieval text
                corpus.append(" ".join(str(v) for v in x.values() if v is not None))
        else:
            corpus.append(str(x))
    query = extract_input_string(inp)
    return corpus, query


def generate_query_for_product_review_writing(inp, profile):
    """Generate query and corpus for product review writing retrieval."""
    corpus = [f'{x.get("overall", "")} {x.get("summary", "")} {x.get("description", "")} {x.get("reviewText", "")}' for x in profile]
    query = inp
    return corpus, query


def generation_abstract_query_corpus_maker(inp, profile):
    """Generate query and corpus for abstract generation retrieval."""
    corpus = [f'{x.get("title", "")} {x.get("abstract", "")}' for x in profile]
    query = extract_before_bullets(inp)
    return corpus, query


def create_generation_topic_prompt(inp, profile, max_length=None, tokenizer=None):
    """Create prompt for topic writing task."""
    prompts = []
    for p in profile:
        if isinstance(p, dict):
            output_text = p.get("output", "") or p.get("text", "") or p.get("content", "") or ""
            input_text = p.get("input", "") or p.get("summary", "") or p.get("prompt", "") or ""
        else:
            # Fallback: no structured fields
            output_text = str(p)
            input_text = ""
        if tokenizer and max_length:
            # Tokenize and decode to ensure proper truncation
            tokens = tokenizer(output_text, max_length=max_length, truncation=True, return_tensors="pt")
            # Extract input_ids tensor and convert to list for decode
            input_ids = tokens['input_ids'][0].tolist()
            content = tokenizer.decode(input_ids, skip_special_tokens=True)
        else:
            content = output_text
        prompt = f'"{input_text}" is a summary for "{content}" '
        prompts.append(prompt)
    return f'{", and ".join(prompts)}. Following the given patterns, {inp}'


def create_generation_product_review_prompt(inp, profile, max_length=None, tokenizer=None):
    """Create prompt for product review writing task."""
    prompts = []
    for p in profile:
        review_text = p.get("reviewText", "")
        if tokenizer and max_length:
            # Tokenize and decode to ensure proper truncation
            tokens = tokenizer(review_text, max_length=max_length, truncation=True, return_tensors="pt")
            # Extract input_ids tensor and convert to list for batch_decode
            input_ids = tokens['input_ids'][0].tolist()
            review_text = tokenizer.decode(input_ids, skip_special_tokens=True)
        prompt = f'"{p.get("overall", "")}" is a rating for the product with description "{p.get("description", "")}". "{p.get("summary", "")}" is summary for "{review_text}" '
        prompts.append(prompt)
    return f'{", and ".join(prompts)}. Following the given patterns {inp}'


def create_abstract_paper_prompt(inp, profile, max_length=None, tokenizer=None):
    """Create prompt for abstract generation task."""
    prompts = []
    for p in profile:
        abstract_text = p.get("abstract", "")
        extracted_text = extract_first_750_words(abstract_text)
        if tokenizer and max_length:
            # Tokenize and decode to ensure proper truncation
            tokens = tokenizer(extracted_text, max_length=max_length, truncation=True, return_tensors="pt")
            # Extract input_ids tensor and convert to list for decode
            input_ids = tokens['input_ids'][0].tolist()
            abstract_text = tokenizer.decode(input_ids, skip_special_tokens=True)
        else:
            abstract_text = extracted_text
        promptStr = f'"{abstract_text}" is the abstract for the title "{p.get("title", "")}"'
        prompts.append(promptStr)
    return f'{", and ".join(prompts)}. Use the above title and abstracts as context to understand the style and language of the user and, {inp}'

def retrieve_profile_items(profile, query, corpus, num_retrieve, retriever_type="bm25", is_ranked=False):
    """Retrieve profile items based on retriever type."""
    if not profile or num_retrieve <= 0:
        return []
    if is_ranked:
        return profile[:num_retrieve]
    
    if retriever_type == "bm25":
        # Guard: BM25 cannot be constructed on an empty corpus.
        if not corpus or not query:
            return profile[:num_retrieve]
        tokenized_corpus = [x.split() for x in corpus]
        if len(tokenized_corpus) == 0:
            return profile[:num_retrieve]
        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = query.split()
        selected_profs = bm25.get_top_n(tokenized_query, profile, n=num_retrieve)
        return selected_profs
    elif retriever_type == "random":
        return random.choices(profile, k=num_retrieve)
    elif retriever_type == "rec":
        return profile[-num_retrieve:][::-1]
    else:
        # Default: return first num_retrieve items
        return profile[:num_retrieve]


def create_longlamp_prompt(inp, profile, task, num_support_profile, retriever_type="bm25", is_ranked=False, max_length=None, tokenizer=None):
    """Create LongLaMP prompt based on task type."""
    # Generate query and corpus for retrieval
    if task == "topic_writing":
        corpus, query = generate_query_for_topic_writing(inp, profile)
    elif task == "product_review_writing":
        corpus, query = generate_query_for_product_review_writing(inp, profile)
    elif task == "generation_abstract":
        corpus, query = generation_abstract_query_corpus_maker(inp, profile)
    else:
        corpus, query = [f'{x}' for x in profile], inp
    
    # Retrieve profile items
    selected_profs = retrieve_profile_items(profile, query, corpus, num_support_profile, retriever_type, is_ranked)
    
    # Create task-specific prompt
    if task == "topic_writing":
        return create_generation_topic_prompt(inp, selected_profs, max_length, tokenizer)
    elif task == "product_review_writing":
        return create_generation_product_review_prompt(inp, selected_profs, max_length, tokenizer)
    elif task == "generation_abstract":
        return create_abstract_paper_prompt(inp, selected_profs, max_length, tokenizer)
    else:
        # Default: just return input
        return inp


def load_longlamp_data(data_path: str, data_type: str = None, task_name: str = None):
    """Load LongLaMP data from JSON file or parquet file(s).
    
    Args:
        data_path: Path to JSON file, parquet file, directory, or glob pattern.
                   - If directory: automatically detects train/test based on path or data_type
                   - If glob pattern (e.g., "train-*.parquet"): loads matching files
        data_type: Optional. "train" or "test" to filter files when loading from directory.
                   If None and data_path is a directory, tries to auto-detect from path.
        task_name: Optional. Task name to determine user ID field name.
                   - "generation_abstract": uses "name"
                   - "product_review_writing": uses "reviewerId"
                   - "topic_writing": uses "author"
    
    Returns:
        List of data samples, each with keys: user_id, input, output, profile, id
    """
    import glob
    from pathlib import Path
    
    data_path_obj = Path(data_path)
    
    # Check if it's a parquet file or directory containing parquet files
    if data_path.endswith('.parquet') or (data_path_obj.is_dir() and any(data_path_obj.glob('*.parquet'))):
        # Load parquet file(s)
        try:
            import pyarrow.parquet as pq
        except ImportError:
            try:
                import pandas as pd
                use_pandas = True
            except ImportError:
                raise ImportError("Neither pyarrow nor pandas is available. Please install one of them to read parquet files.")
        else:
            use_pandas = False
        
        # Collect all parquet files to load
        if data_path_obj.is_file() and data_path.endswith('.parquet'):
            parquet_files = [data_path]
        elif data_path_obj.is_dir():
            # Auto-detect data_type from path if not provided
            if data_type is None:
                path_str = str(data_path_obj).lower()
                if 'train' in path_str or '/train' in path_str:
                    data_type = 'train'
                elif 'test' in path_str or '/test' in path_str:
                    data_type = 'test'
            
            # Load parquet files based on data_type
            if data_type == 'train':
                # Load only train-*.parquet files
                parquet_files = sorted(glob.glob(str(data_path_obj / 'train-*.parquet')))
                if not parquet_files:
                    raise FileNotFoundError(f"No train-*.parquet files found in directory: {data_path}")
            elif data_type == 'test':
                # Load only test_sampled_100-*.parquet files (100 sampled test users)
                parquet_files = sorted(glob.glob(str(data_path_obj / 'test_sampled_100-*.parquet')))
                if not parquet_files:
                    raise FileNotFoundError(f"No test_sampled_100-*.parquet files found in directory: {data_path}")
            else:
                # Load all parquet files if data_type is not specified
                parquet_files = sorted(glob.glob(str(data_path_obj / '*.parquet')))
                if not parquet_files:
                    raise FileNotFoundError(f"No parquet files found in directory: {data_path}")
        else:
            # Try glob pattern (e.g., "train-*.parquet" or "test-*.parquet")
            parquet_files = sorted(glob.glob(data_path))
            if not parquet_files:
                raise FileNotFoundError(f"No parquet files found matching: {data_path}")
        
        print(f"Loading {len(parquet_files)} parquet file(s)...")
        
        # Determine user ID field name based on task_name
        user_id_field_map = {
            "generation_abstract": "name",
            "product_review_writing": "reviewerId",
            "topic_writing": "author"
        }
        
        # Try to auto-detect task from path if task_name not provided
        if task_name is None:
            path_str = str(parquet_files[0] if parquet_files else "").lower()
            if "abstract" in path_str or "generation" in path_str:
                task_name = "generation_abstract"
            elif "product" in path_str or "review" in path_str:
                task_name = "product_review_writing"
            elif "topic" in path_str:
                task_name = "topic_writing"
        
        user_id_field = user_id_field_map.get(task_name, "name")  # Default to "name"
        
        all_data = []
        for parquet_file in parquet_files:
            if use_pandas:
                df = pd.read_parquet(parquet_file)
                # Convert DataFrame to list of dicts
                for _, row in df.iterrows():
                    # Try to get user_id from appropriate field
                    user_id = 'unknown'
                    for field in [user_id_field, 'name', 'reviewerId', 'author', 'user_id']:
                        if field in df.columns and pd.notna(row.get(field)):
                            user_id = str(row.get(field))
                            break
                    
                    sample = {
                        'user_id': user_id,
                        'input': row.get('input', ''),
                        'output': row.get('output', ''),
                        'profile': row.get('profile', []),
                        'id': f"{user_id}_{len(all_data)}"
                    }
                    all_data.append(sample)
            else:
                table = pq.read_table(parquet_file)
                # Convert to list of dicts
                for i in range(len(table)):
                    # Try to get user_id from appropriate field
                    user_id = 'unknown'
                    for field in [user_id_field, 'name', 'reviewerId', 'author', 'user_id']:
                        if field in table.column_names:
                            value = table[field][i].as_py()
                            if value is not None:
                                user_id = str(value)
                                break
                    
                    sample = {
                        'user_id': user_id,
                        'input': table['input'][i].as_py() if 'input' in table.column_names else '',
                        'output': table['output'][i].as_py() if 'output' in table.column_names else '',
                        'profile': table['profile'][i].as_py() if 'profile' in table.column_names else [],
                        'id': f"{user_id}_{len(all_data)}"
                    }
                    all_data.append(sample)
        
        print(f"✓ Loaded {len(all_data)} samples from parquet file(s)")
        return all_data
    else:
        # Load JSON file (original behavior)
        with open(data_path, 'r') as f:
            data = json.load(f)
        return data


def process_longlamp_train_data(data: Sequence[Dict[str, Any]], args, all_profile: Dict[str, List] = None, recent_k: int = None):
    """Process LongLaMP training data."""
    if recent_k is None:
        recent_k = args.recent_k
    
    train_data = []
    
    # Get tokenizer for prompt creation if needed
    tokenizer = None
    max_length = None
    if args.model_type == "hf_standard":
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.hf_model_path)
            max_length = args.max_seq_len
        except:
            pass
    
    for sample in tqdm(data, desc="Processing LongLaMP training data"):
        user_id = sample.get('user_id', 'unknown')
        input_text = sample.get('input', '')
        output_text = sample.get('output', '')
        profile = sample.get('profile', [])
        
        # Skip samples with empty input or output
        if not input_text or not output_text:
            continue
        
        # Use recent_k items from profile
        if len(profile) > recent_k:
            profile = profile[-recent_k:]
        
        # Create prompt with profile
        prompt = create_longlamp_prompt(
            input_text,
            profile,
            args.task_name,
            args.longlamp_num_support_profile,
            args.longlamp_retriever,
            is_ranked=False,
            max_length=max_length,
            tokenizer=tokenizer
        )
        
        # Skip if prompt is empty
        if not prompt or not prompt.strip():
            continue
        
        # Full prompt includes the output
        # Ensure proper spacing between prompt and output
        if prompt and not prompt.endswith((' ', '\n')):
            full_prompt = prompt + " " + output_text
        else:
            full_prompt = prompt + output_text
        
        # Skip if full_prompt is empty
        if not full_prompt or not full_prompt.strip():
            continue
        
        train_data.append({
            "prompt": prompt,
            "full_prompt": full_prompt
        })
    
    return train_data


def _longlamp_profile_item_to_io(item: Dict[str, Any], task_name: str) -> tuple[str, str]:
    """
    Convert a single LongLaMP profile item (history) into a supervised (input, output) pair.

    This is used for *test-user adaptation* / per-user training from profile only,
    avoiding leakage from the test queries' gold outputs.
    """
    if task_name == "topic_writing":
        # History items are (summary -> long text) pairs.
        # LongLaMP topic-writing profiles can use input/output or summary/text (HuggingFace variant).
        inp = str(item.get("input", "") or item.get("summary", "") or item.get("prompt", "") or "")
        out = str(item.get("output", "") or item.get("text", "") or item.get("content", "") or "")
        return inp, out
    if task_name == "generation_abstract":
        # History items are (title -> abstract) pairs
        return str(item.get("title", "")), str(item.get("abstract", ""))
    if task_name == "product_review_writing":
        # Match Figure 10 / benchmark input template: OVERALL + DESCRIPTION + SUMMARY in one sentence.
        overall = str(item.get("overall", ""))
        description = str(item.get("description", ""))
        summary = str(item.get("summary", ""))
        inp = (
            f"Generate the review text written by a reviewer who has a given overall rating of {overall} "
            f"for a product with description {description}. The summary of the review text is {summary}"
        )
        out = str(item.get("reviewText", ""))
        return inp, out
    # Fallback: best-effort stringification
    return str(item), ""


def process_longlamp_train_data_from_history(
    users: Sequence[Dict[str, Any]],
    args,
    recent_k: int | None = None,
):
    """
    Build LongLaMP training examples *only* from each user's profile (history).

    This mirrors `data_util.process_train_data_from_history` used in
    `task_domix_bridge_train.py`, and is the correct behavior when we want:
      - adapt/train on (test) users' profiles/history
      - evaluate on their held-out test queries

    Crucially, this does NOT use the test queries' gold outputs.
    """
    if recent_k is None:
        recent_k = args.recent_k

    train_data: List[Dict[str, str]] = []

    # Get tokenizer for prompt creation if needed
    tokenizer = None
    max_length = None
    if args.model_type == "hf_standard":
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.hf_model_path)
            max_length = args.max_seq_len
        except Exception:
            tokenizer = None
            max_length = None

    for user in tqdm(users, desc="Processing LongLaMP user profile(history)"):
        full_profile: List[Dict[str, Any]] = list(user.get("profile", []) or [])
        if not full_profile:
            continue

        # Supervised targets: last recent_k items (recency-limited adaptation)
        start_idx = max(0, len(full_profile) - recent_k)
        target_indices = list(range(start_idx, len(full_profile)))
        if not target_indices:
            continue

        # Leave-one-out: each profile item becomes a supervised target, conditioned
        # on the remaining profile items as context/examples.
        #
        # Retrieval pool control:
        # - full_profile (default): retrieval candidates come from the user's entire history
        # - recent_k: restrict both targets and retrieval candidates to last recent_k
        pool_mode = getattr(args, "longlamp_retrieval_pool", "full_profile")

        if pool_mode == "recent_k":
            pool_profile = full_profile[start_idx:]
            # In this mode, indices are relative to pool_profile
            for rel_i, target_item in enumerate(pool_profile):
                input_text, output_text = _longlamp_profile_item_to_io(target_item, args.task_name)
                if not input_text or not output_text:
                    continue

                context_profile = pool_profile[:rel_i] + pool_profile[rel_i + 1 :]

                prompt = create_longlamp_prompt(
                    input_text,
                    context_profile,
                    args.task_name,
                    args.longlamp_num_support_profile,
                    args.longlamp_retriever,
                    is_ranked=False,
                    max_length=max_length,
                    tokenizer=tokenizer,
                )

                if not prompt or not prompt.strip():
                    continue

                if prompt and not prompt.endswith((" ", "\n")):
                    full_prompt = prompt + " " + output_text
                else:
                    full_prompt = prompt + output_text

                if not full_prompt or not full_prompt.strip():
                    continue

                train_data.append({"prompt": prompt, "full_prompt": full_prompt})
            continue

        # pool_mode == "full_profile": targets are recent_k, retrieval candidates are full history
        for idx in target_indices:
            target_item = full_profile[idx]
            input_text, output_text = _longlamp_profile_item_to_io(target_item, args.task_name)
            if not input_text or not output_text:
                continue

            if pool_mode == "prefix":
                # Temporal-style: only use history strictly before the target (no future within profile)
                context_profile = full_profile[:idx]
            else:
                # full_profile: use entire history except the target itself
                context_profile = full_profile[:idx] + full_profile[idx + 1 :]

            prompt = create_longlamp_prompt(
                input_text,
                context_profile,
                args.task_name,
                args.longlamp_num_support_profile,
                args.longlamp_retriever,
                is_ranked=False,
                max_length=max_length,
                tokenizer=tokenizer,
            )

            if not prompt or not prompt.strip():
                continue

            if prompt and not prompt.endswith((" ", "\n")):
                full_prompt = prompt + " " + output_text
            else:
                full_prompt = prompt + output_text

            if not full_prompt or not full_prompt.strip():
                continue

            train_data.append({"prompt": prompt, "full_prompt": full_prompt})

    return train_data


def process_longlamp_test_data(data: Sequence[Dict[str, Any]], batch_size: int, k_list: List[int], args, all_profile: Dict[str, List] = None):
    """Process LongLaMP test data for inference."""
    out_list = []
    test_question_list = []
    question_id_list = []
    user_id_list = []
    retrieval_test_question_list = [[] for _ in range(len(k_list))]
    
    # Get tokenizer for prompt creation if needed
    tokenizer = None
    max_length = None
    if args.model_type == "hf_standard":
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.hf_model_path)
            max_length = args.max_seq_len
        except:
            pass
    
    for sample in data:
        user_id = str(sample.get('user_id', 'unknown'))
        question_id = sample.get('id', f'q_{len(test_question_list)}')
        input_text = sample.get('input', '')
        profile = sample.get('profile', [])
        
        # Without profile
        test_question_list.append(input_text)
        question_id_list.append(question_id)
        user_id_list.append(user_id)
        
        # With profile for each k
        for idx, k in enumerate(k_list):
            # Use k items from profile
            if len(profile) > k:
                selected_profile = profile[:k]
            else:
                selected_profile = profile
            
            # Create prompt with profile
            prompt_with_profile = create_longlamp_prompt(
                input_text,
                selected_profile,
                args.task_name,
                min(k, args.longlamp_num_support_profile),
                args.longlamp_retriever,
                is_ranked=False,
                max_length=max_length,
                tokenizer=tokenizer
            )
            
            retrieval_test_question_list[idx].append(prompt_with_profile)
    
    # Split into batches
    test_batch_list = split_batch(test_question_list, batch_size)
    out_list.append(test_batch_list)
    for i, k in enumerate(k_list):
        out_list.append(split_batch(retrieval_test_question_list[i], batch_size))
    
    all_test_question_list = [test_question_list] + retrieval_test_question_list
    return out_list, question_id_list, user_id_list, all_test_question_list


def process_longlamp_test_data_from_user(
    user: Dict[str, Any],
    batch_size: int,
    k_list: List[int],
    args,
    tokenizer=None,
):
    """
    Build LongLaMP inference batches from a *user-level* record:
      { user_id, profile (history list), query (list of {id,input,...}) }.

    This matches the LaMP-style `user_test_100.json` structure used elsewhere in this repo.
    """
    out_list = []
    test_question_list: List[str] = []
    question_id_list: List[str] = []
    user_id_list: List[str] = []
    retrieval_test_question_list = [[] for _ in range(len(k_list))]

    # Get tokenizer for prompt creation if needed (use cached tokenizer if provided)
    max_length = None
    if tokenizer is None and args.model_type == "hf_standard":
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.hf_model_path)
        except Exception:
            tokenizer = None
    if tokenizer is not None:
        max_length = args.max_seq_len

    uid = str(user.get("user_id", "unknown"))
    profile: List[Dict[str, Any]] = list(user.get("profile", []) or [])
    queries: List[Dict[str, Any]] = list(user.get("query", []) or [])

    for q in queries:
        qid = q.get("id", f"q_{len(question_id_list)}")
        inp = q.get("input", "")
        test_question_list.append(inp)
        question_id_list.append(qid)
        user_id_list.append(uid)

        for idx, k in enumerate(k_list):
            # LaMP-like inference: retrieval candidates are the *full* user profile.
            # The number of retrieved examples is controlled by k (k_list),
            # optionally capped by longlamp_num_support_profile unless align_with_lamp is set.
            selected_profile = profile
            if getattr(args, "longlamp_align_with_lamp", False):
                num_support = min(k, len(selected_profile))
            else:
                # Historical behavior: cap by longlamp_num_support_profile
                num_support = min(k, getattr(args, "longlamp_num_support_profile", k), len(selected_profile))
            prompt_with_profile = create_longlamp_prompt(
                inp,
                selected_profile,
                args.task_name,
                num_support,
                args.longlamp_retriever,
                is_ranked=False,
                max_length=max_length,
                tokenizer=tokenizer,
            )
            retrieval_test_question_list[idx].append(prompt_with_profile)

    test_batch_list = split_batch(test_question_list, batch_size)
    out_list.append(test_batch_list)
    for i, _k in enumerate(k_list):
        out_list.append(split_batch(retrieval_test_question_list[i], batch_size))

    all_test_question_list = [test_question_list] + retrieval_test_question_list
    return out_list, question_id_list, user_id_list, all_test_question_list


def process_longlamp_profile_test_data(data: Sequence[Dict[str, Any]], batch_size: int, k_list: List[int], args, all_profile: Dict[str, List] = None):
    """Process LongLaMP test data with profile for inference."""
    # For LongLaMP, profile is already included in the prompt, so this is similar to test_data
    return process_longlamp_test_data(data, batch_size, k_list, args, all_profile)


def flatten_user_train_to_samples(users: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert user-level train (LaMP-style) to flat list of samples for process_longlamp_train_data.
    Each sample has user_id, input, output, profile, id.
    """
    samples = []
    for user in users:
        uid = user.get("user_id", "unknown")
        profile = list(user.get("profile") or [])
        for q in user.get("query") or []:
            samples.append({
                "user_id": uid,
                "id": q.get("id", f"q_{len(samples)}"),
                "input": q.get("input", ""),
                "output": q.get("output", ""),
                "profile": profile,
            })
    return samples


def flatten_user_test_to_samples(users: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert user-level test (LaMP-style) to flat list of samples for process_longlamp_test_data.
    Each sample has user_id, id, input, profile (no output).
    """
    samples = []
    for user in users:
        uid = user.get("user_id", "unknown")
        profile = list(user.get("profile") or [])
        for q in user.get("query") or []:
            samples.append({
                "user_id": uid,
                "id": q.get("id", f"q_{len(samples)}"),
                "input": q.get("input", ""),
                "profile": profile,
            })
    return samples


def convert_longlamp_to_user_format(data: List[Dict[str, Any]]):
    """Convert LongLaMP data format to user-based format for compatibility."""
    users_dict = {}
    
    for sample in data:
        user_id = sample.get('user_id', 'unknown')
        if user_id not in users_dict:
            users_dict[user_id] = {
                'user_id': user_id,
                'profile': [],
                'query': []
            }
        
        # Add to profile if it has profile data.
        #
        # NOTE: In LongLaMP, each query sample typically carries the *same* user profile(history).
        # If we naively `extend` for every sample, the user's profile will be duplicated many times.
        # We therefore set the profile once per user (first non-empty occurrence).
        if 'profile' in sample and sample['profile'] and not users_dict[user_id]['profile']:
            users_dict[user_id]['profile'] = list(sample['profile'])
        
        # Add to query
        query_item = {
            'id': sample.get('id', f'q_{len(users_dict[user_id]["query"])}'),
            'input': sample.get('input', ''),
            'output': sample.get('output', '')
        }
        users_dict[user_id]['query'].append(query_item)
    
    return list(users_dict.values())


def load_longlamp_profile_map(data: List[Dict[str, Any]]):
    """Load profile text map from LongLaMP data."""
    profile_map = {}
    
    for sample in data:
        user_id = str(sample.get('user_id', 'unknown'))
        if user_id not in profile_map:
            # Create a summary of user's profile
            profile_items = sample.get('profile', [])
            if profile_items:
                # For abstract generation
                if 'title' in profile_items[0]:
                    profile_text = "\n".join([f"Title: {p.get('title', '')}\nAbstract: {p.get('abstract', '')[:200]}..." for p in profile_items[:5]])
                # For topic writing
                elif 'input' in profile_items[0]:
                    profile_text = "\n".join([f"Summary: {p.get('input', '')[:100]}...\nText: {p.get('output', '')[:100]}..." for p in profile_items[:5]])
                # For product review
                elif 'overall' in profile_items[0]:
                    profile_text = "\n".join([f"Rating: {p.get('overall', '')}\nSummary: {p.get('summary', '')[:100]}..." for p in profile_items[:5]])
                else:
                    profile_text = str(profile_items[:3])
            else:
                profile_text = ""
            profile_map[user_id] = profile_text
    
    return profile_map
