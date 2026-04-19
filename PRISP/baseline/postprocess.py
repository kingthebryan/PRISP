"""Script to combine json result files from merging runs."""

import argparse
import glob
import json
import os
import numpy as np
from collections import defaultdict
import warnings

from eval import evaluate_task_predictions
from eval.evaluation import get_labels, postprocess_text_classification
from utils import name2taskid
from sklearn.metrics import accuracy_score, f1_score
import re

# Suppress sklearn warnings about classification vs regression
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')


def get_args_parser():
    parser = argparse.ArgumentParser("Post-processing of merging results.", add_help=False)
    parser.add_argument("--task_name", default="movie_tagging", type=str, metavar="MODEL", help="name of the task")
    parser.add_argument("--output_dir", default="./output/movie_tagging/evo-LoRA-Composition", help="path where to save, empty for no saving")
    return parser


def extract_final_tag_movie_tagging(output_text):
    """
    Movie tagging output에서 태그만 추출합니다.
    postprocess_tags.py의 extract_final_tag 함수와 동일한 로직입니다.
    """
    if output_text is None:
        return output_text

    text = str(output_text)

    # 1) 먼저 "Tag: [태그명]" 패턴을 찾습니다 (raw output용)
    pattern = r'Tag:\s*([^\n\r]+?)(?:\s*(?:\n|Tag:|$))'
    match = re.search(pattern, text, re.MULTILINE)

    if match:
        first_tag = match.group(1).strip()
        if 'Tag:' in first_tag:
            first_tag = first_tag.split('Tag:')[0].strip()
        tag_only = first_tag.split('\n')[0].split('###')[0].strip()
        return tag_only

    # 2) 15개 태그 리스트에서 가장 먼저 등장하는 태그를 찾습니다
    TAGS = [
        "sci-fi", "based on a book", "comedy", "action", "twist ending",
        "dystopia", "dark comedy", "classic", "psychology", "fantasy",
        "romance", "thought-provoking", "social commentary", "violence", "true story",
    ]
    lower_text = text.lower()
    first_pos = None
    first_tag_name = None
    for tag in TAGS:
        idx = lower_text.find(tag)
        if idx != -1 and (first_pos is None or idx < first_pos):
            first_pos = idx
            first_tag_name = tag

    if first_tag_name is not None:
        # canonical 태그명을 그대로 사용
        return first_tag_name

    # 3) 위 두 방식으로도 못 찾으면, fallback: 앞부분의 짧은 구를 태그처럼 자르기
    stripped = text.strip()
    # 줄 단위로 첫 줄만 보고, 특수 토큰 전까지만
    first_line = stripped.split('\n')[0]
    first_line = first_line.split('###')[0]
    first_line = re.split(r'(?:Description:|User Instruction:|Tag:)', first_line)[0].strip()

    if first_line and len(first_line) < 50:
        return first_line

    # 그래도 못 찾으면 원본 유지
    return output_text.strip()


def postprocess_movie_tagging_predictions(preds_dict):
    """
    Movie tagging predictions를 후처리합니다.
    
    Args:
        preds_dict: Dictionary with 'task' and 'golds' keys (predictions)
    
    Returns:
        후처리된 predictions dictionary
    """
    processed_preds = {"task": preds_dict["task"], "golds": []}
    
    for item in preds_dict["golds"]:
        processed_item = item.copy()
        if 'output' in processed_item:
            original_output = processed_item['output']
            cleaned_output = extract_final_tag_movie_tagging(original_output)
            processed_item['output'] = cleaned_output
        processed_preds["golds"].append(processed_item)
    
    return processed_preds


def compute_user_rouge_scores(preds_dict, golds_dict, task_name):
    """
    Compute ROUGE scores per user.
    
    Args:
        preds_dict: Dictionary with 'task' and 'golds' keys (predictions)
        golds_dict: Dictionary with 'task' and 'golds' keys (gold labels)
        task_name: Task name for determining metric type
    
    Returns:
        Dictionary mapping user_id to {'rouge-1': score, 'rouge-L': score}
    """
    from rouge_score import rouge_scorer
    
    # Only compute ROUGE for text generation tasks
    if task_name in ["LaMP_1", "LaMP_2N", "LaMP_2M", "LaMP_3"]:
        return {}  # Skip classification/regression tasks
    
    # Create id -> output mappings
    golds_by_id = {y["id"]: y["output"] for y in golds_dict["golds"]}
    preds_by_id = {x["id"]: x["output"] for x in preds_dict["golds"]}
    
    # Create question_id -> user_id mapping from test data
    question_to_user = {}
    with open(args.test_data_path, "r") as f:
        test_users = json.load(f)
        for user in test_users:
            user_id = str(user["user_id"])
            for q in user["query"]:
                question_to_user[q["id"]] = user_id
    
    # Group predictions by user
    user_preds = defaultdict(list)
    user_golds = defaultdict(list)
    
    for pred_id, pred_output in preds_by_id.items():
        if pred_id in question_to_user:
            user_id = question_to_user[pred_id]
            user_preds[user_id].append(pred_output)
            if pred_id in golds_by_id:
                user_golds[user_id].append(golds_by_id[pred_id])
    
    # Compute ROUGE scores per user
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    user_rouge_scores = {}
    
    for user_id in user_preds.keys():
        if user_id not in user_golds or len(user_preds[user_id]) != len(user_golds[user_id]):
            continue
        
        rouge1_scores = []
        rougeL_scores = []
        
        for pred, gold in zip(user_preds[user_id], user_golds[user_id]):
            scores = scorer.score(gold.strip(), pred.strip())
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)
        
        if rouge1_scores:
            user_rouge_scores[user_id] = {
                'rouge-1': np.mean(rouge1_scores),
                'rouge-L': np.mean(rougeL_scores)
            }
    
    return user_rouge_scores


def compute_user_classification_scores(preds_dict, golds_dict, task_name):
    """
    Compute accuracy and F1 scores per user for classification tasks.
    
    Args:
        preds_dict: Dictionary with 'task' and 'golds' keys (predictions)
        golds_dict: Dictionary with 'task' and 'golds' keys (gold labels)
        task_name: Task name (e.g., "LaMP_2M" for movie_tagging)
    
    Returns:
        Dictionary mapping user_id to {'accuracy': score, 'f1': score}
    """
    # Only compute for classification tasks
    if task_name not in ["LaMP_1", "LaMP_2N", "LaMP_2M"]:
        return {}
    
    # Get labels for the task
    all_labels = get_labels(task_name)
    
    # Create id -> output mappings
    golds_by_id = {y["id"]: y["output"] for y in golds_dict["golds"]}
    preds_by_id = {x["id"]: x["output"] for x in preds_dict["golds"]}
    
    # Create question_id -> user_id mapping from test data
    question_to_user = {}
    with open(args.test_data_path, "r") as f:
        test_users = json.load(f)
        for user in test_users:
            user_id = str(user["user_id"])
            for q in user["query"]:
                question_to_user[q["id"]] = user_id
    
    # Group predictions by user
    user_preds = defaultdict(list)
    user_golds = defaultdict(list)
    
    for pred_id, pred_output in preds_by_id.items():
        if pred_id in question_to_user:
            user_id = question_to_user[pred_id]
            user_preds[user_id].append(pred_output)
            if pred_id in golds_by_id:
                user_golds[user_id].append(golds_by_id[pred_id])
    
    # Compute accuracy and F1 per user
    def create_mapping(x):
        try:
            return all_labels.index(x)
        except:
            return -1
    
    user_classification_scores = {}
    
    for user_id in user_preds.keys():
        if user_id not in user_golds or len(user_preds[user_id]) != len(user_golds[user_id]):
            continue
        
        # Postprocess and map to indices
        cleaned_preds, cleaned_golds = postprocess_text_classification(user_preds[user_id], user_golds[user_id])
        pred_indices = [create_mapping(x) for x in cleaned_preds]
        gold_indices = [create_mapping(x) for x in cleaned_golds]
        
        # Filter out invalid predictions (index -1)
        valid_pairs = [(p, g) for p, g in zip(pred_indices, gold_indices) if p != -1 and g != -1]
        if not valid_pairs:
            continue
        
        valid_preds, valid_golds = zip(*valid_pairs)
        
        # Calculate accuracy and F1 with warnings suppressed
        # All users are included regardless of sample size
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
            accuracy = accuracy_score(valid_golds, valid_preds)
            f1 = f1_score(valid_golds, valid_preds, labels=list(range(len(all_labels))), average="macro", zero_division=0)
        
        user_classification_scores[user_id] = {
            'accuracy': float(accuracy),
            'f1': float(f1)
        }
    
    return user_classification_scores


def main(args):
    print(f"Start postprocessing: {args.output_dir}")

    # Not ideal, as it needs to be kept consistent with the merging scripts but do sth quick for now.
    tmp_dir = os.path.join(args.output_dir, "tmp")

    # Read all prediction files.
    pred_dicts_read, pred_profile_dicts_read = [], []
    for fname_pattern, out_data in zip(
        ["*-pred.json", "*-pred-profile.json"],
        [pred_dicts_read, pred_profile_dicts_read],
    ):
        for fname in glob.glob(os.path.join(tmp_dir, fname_pattern)):
            with open(fname, "r") as f:
                out_data.append(json.load(f))

    with open(args.test_gold_data_path, "r") as f:
        test_user_golds = json.load(f)

    k_list = list(pred_dicts_read[0].keys())

    # Merge predictions and evaluate.
    # Note that json treats keys as strings and hence str(idx).
    for k in k_list:
        pred_all_out = {"task": name2taskid[args.task_name], "golds": []}
        for pred_dict in pred_dicts_read:
            for user_pred in pred_dict[k].values():
                pred_all_out["golds"].extend(user_pred)

        pred_profile_all_out = {"task": name2taskid[args.task_name], "golds": []}
        for pred_profile_dict in pred_profile_dicts_read:
            for user_pred in pred_profile_dict[k].values():
                pred_profile_all_out["golds"].extend(user_pred)

        # Movie tagging task인 경우 predictions 후처리
        if args.task_name == "movie_tagging":
            print(f"Postprocessing movie_tagging predictions for k={k}...")
            pred_all_out = postprocess_movie_tagging_predictions(pred_all_out)
            pred_profile_all_out = postprocess_movie_tagging_predictions(pred_profile_all_out)
        
        with open(os.path.join(args.output_dir, f"output-k{k}.json"), "w") as f:
            json.dump(pred_all_out, f, indent=4)
        with open(os.path.join(args.output_dir, f"output-k{k}-profile.json"), "w") as f:
            json.dump(pred_profile_all_out, f, indent=4)

        # 후처리된 predictions로 평가
        pred_eval = evaluate_task_predictions(test_user_golds, pred_all_out)
        pred_profile_eval = evaluate_task_predictions(test_user_golds, pred_profile_all_out)
        with open(os.path.join(args.output_dir, f"eval-k{k}.json"), "w") as f:
            json.dump(pred_eval, f, indent=4)
        with open(os.path.join(args.output_dir, f"eval-k{k}-profile.json"), "w") as f:
            json.dump(pred_profile_eval, f, indent=4)
        
        # Compute user-level scores and plot histograms
        task_id = name2taskid[args.task_name]
        
        # For classification tasks (movie_tagging, news_categorize, citation)
        if task_id in ["LaMP_1", "LaMP_2N", "LaMP_2M"]:
            # For no-profile version (k{k})
            user_classification_scores_no_profile = compute_user_classification_scores(pred_all_out, test_user_golds, task_id)
            if user_classification_scores_no_profile:
                # Save user-level scores to JSON
                scores_path = os.path.join(args.output_dir, f"user_classification_scores_k{k}.json")
                with open(scores_path, "w") as f:
                    json.dump(user_classification_scores_no_profile, f, indent=2)
                print(f"Saved user classification scores to: {scores_path}")
            
            # For profile version (k{k}-profile)
            user_classification_scores_profile = compute_user_classification_scores(pred_profile_all_out, test_user_golds, task_id)
            if user_classification_scores_profile:
                # Save user-level scores to JSON
                scores_path = os.path.join(args.output_dir, f"user_classification_scores_k{k}-profile.json")
                with open(scores_path, "w") as f:
                    json.dump(user_classification_scores_profile, f, indent=2)
                print(f"Saved user classification scores to: {scores_path}")
        
        # For text generation tasks (news_headline, scholarly_title, tweet_paraphrase)
        else:
            # For no-profile version (k{k})
            user_rouge_scores_no_profile = compute_user_rouge_scores(pred_all_out, test_user_golds, task_id)
            if user_rouge_scores_no_profile:
                # Save user-level scores to JSON
                scores_path = os.path.join(args.output_dir, f"user_rouge_scores_k{k}.json")
                with open(scores_path, "w") as f:
                    json.dump(user_rouge_scores_no_profile, f, indent=2)
                print(f"Saved user ROUGE scores to: {scores_path}")
            
            # For profile version (k{k}-profile)
            user_rouge_scores_profile = compute_user_rouge_scores(pred_profile_all_out, test_user_golds, task_id)
            if user_rouge_scores_profile:
                # Save user-level scores to JSON
                scores_path = os.path.join(args.output_dir, f"user_rouge_scores_k{k}-profile.json")
                with open(scores_path, "w") as f:
                    json.dump(user_rouge_scores_profile, f, indent=2)
                print(f"Saved user ROUGE scores to: {scores_path}")

    print(f"Done postprocessing: {args.output_dir}")


if __name__ == "__main__":
    repo_base = os.path.dirname(os.path.realpath(__name__))
    args = get_args_parser()
    args = args.parse_args()
    args.test_gold_data_path = f"./data/{args.task_name}/test_100/user_test_100_label.json"
    args.test_data_path = f"./data/{args.task_name}/test_100/user_test_100.json"
    print(args)
    main(args)
