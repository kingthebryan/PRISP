"""
Evaluate LongLaMP task predictions with ROUGE (same style as LaMP_4, LaMP_5, LaMP_7).

- Predictions: JSON from task_LoRA_longlamp.py inference:
  {"task": "generation_abstract"|"topic_writing"|"product_review_writing", "golds": [{"id": ..., "output": "..."}, ...]}
- Golds: from --golds_json, or built from --test_data (parquet path or JSON).
  test_data as parquet: path to a .parquet file or directory containing test-*.parquet (same as task_LoRA_longlamp).
"""

import argparse
import glob
import json
import os
import sys

# `evaluate.load("rouge")` can fail depending on the installed `datasets/evaluate` versions.
# Keep it optional and provide a robust fallback implementation via `rouge-score`.
try:
    import evaluate  # type: ignore
except Exception:  # pragma: no cover
    evaluate = None


LONGLAMP_TASKS = ("generation_abstract", "topic_writing", "product_review_writing")


def postprocess_text_generation(preds, labels):
    preds = [p.strip() if p is not None else "" for p in preds]
    labels = [[l.strip() if l is not None else ""] for l in labels]
    return preds, labels


def create_metric_rouge():
    """
    Return a callable(preds: list[str], labels: list[str]|list[list[str]]) -> dict.

    Preferred backend: HuggingFace `evaluate` ROUGE.
    Fallback backend: `rouge-score` (local computation; avoids HF download/version issues).
    """

    # ----- Backend 1: HuggingFace evaluate -----
    if evaluate is not None:
        try:
            rouge_metric = evaluate.load("rouge")

            def compute_metrics(decoded_preds, decoded_labels):
                decoded_preds, decoded_labels = postprocess_text_generation(decoded_preds, decoded_labels)
                result_rouge = rouge_metric.compute(predictions=decoded_preds, references=decoded_labels)
                return {
                    "rouge-1": result_rouge["rouge1"],
                    "rouge-2": result_rouge["rouge2"],
                    "rouge-L": result_rouge["rougeL"],
                    "rouge-Lsum": result_rouge.get("rougeLsum", result_rouge["rougeL"]),
                }

            return compute_metrics
        except Exception as e:
            print(f"[eval_longlamp] Warning: evaluate ROUGE backend failed ({type(e).__name__}: {e}). "
                  f"Falling back to `rouge-score`.", file=sys.stderr)

    # ----- Backend 2: rouge-score -----
    try:
        from rouge_score import rouge_scorer
    except ImportError as e:
        raise ImportError(
            "ROUGE backend not available.\n"
            "- Option A (recommended): pip install rouge-score\n"
            "- Option B: upgrade HF stack: pip install -U datasets evaluate huggingface_hub\n"
        ) from e

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True)

    def compute_metrics(decoded_preds, decoded_labels):
        decoded_preds, decoded_labels = postprocess_text_generation(decoded_preds, decoded_labels)
        refs = [x[0] if isinstance(x, list) and x else "" for x in decoded_labels]

        sums = {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-L": 0.0, "rouge-Lsum": 0.0}
        n = max(1, len(decoded_preds))
        for pred, ref in zip(decoded_preds, refs):
            # rouge-score expects (target/reference, prediction)
            s = scorer.score(ref, pred)
            sums["rouge-1"] += s["rouge1"].fmeasure
            sums["rouge-2"] += s["rouge2"].fmeasure
            sums["rouge-L"] += s["rougeL"].fmeasure
            sums["rouge-Lsum"] += s["rougeLsum"].fmeasure

        return {k: v / n for k, v in sums.items()}

    return compute_metrics


def _read_parquet_as_rows(parquet_path: str, task_name: str = None):
    """Read parquet file(s) and yield (user_id, output, row_index) so id can be built like data_util_longlamp."""
    path = os.path.abspath(parquet_path)
    if os.path.isfile(path) and path.endswith(".parquet"):
        parquet_files = [path]
    elif os.path.isdir(path):
        parquet_files = sorted(glob.glob(os.path.join(path, "test_sampled_100-*.parquet")))
        if not parquet_files:
            parquet_files = sorted(glob.glob(os.path.join(path, "*.parquet")))
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found in directory: {parquet_path}")
    else:
        raise FileNotFoundError(f"test_data path is not a file or directory: {parquet_path}")

    user_id_field_map = {
        "generation_abstract": "name",
        "product_review_writing": "reviewerId",
        "topic_writing": "author",
    }
    user_id_field = user_id_field_map.get(task_name or "", "user_id")
    global_idx = 0

    try:
        import pandas as pd
        for f in parquet_files:
            df = pd.read_parquet(f)
            for _, row in df.iterrows():
                user_id = "unknown"
                for field in [user_id_field, "name", "reviewerId", "author", "user_id"]:
                    if field in df.columns and pd.notna(row.get(field)):
                        user_id = str(row.get(field))
                        break
                output = row.get("output", "")
                output = "" if output is None else str(output)
                yield user_id, output, global_idx
                global_idx += 1
    except ImportError:
        import pyarrow.parquet as pq
        for f in parquet_files:
            table = pq.read_table(f)
            for i in range(len(table)):
                user_id = "unknown"
                for field in [user_id_field, "name", "reviewerId", "author", "user_id"]:
                    if field in table.column_names:
                        val = table[field][i].as_py()
                        if val is not None:
                            user_id = str(val)
                            break
                output = table["output"][i].as_py() if "output" in table.column_names else ""
                yield user_id, output if output is not None else "", global_idx
                global_idx += 1


def build_golds_from_parquet(parquet_path: str, task_name: str = None) -> list:
    """
    Build list of {id, output} from LongLaMP test parquet (file or dir with test-*.parquet).
    Id is built as user_id_{index} to match task_LoRA_longlamp / data_util_longlamp.
    """
    golds = []
    for user_id, output, idx in _read_parquet_as_rows(parquet_path, task_name):
        golds.append({
            "id": f"{user_id}_{idx}",
            "output": output if output is not None else "",
        })
    return golds


def build_golds_from_test_data_json(test_data_path: str) -> list:
    """
    Build list of {id, output} from LongLaMP test data JSON.
    - User-level JSON: list of {user_id, profile, query: [{id, input, output}, ...]} -> one (id, output) per query.
    - Flat JSON: list of {id, output, ...} -> use as-is.
    """
    with open(test_data_path, "r") as f:
        data = json.load(f)

    golds = []
    if not isinstance(data, list):
        raise ValueError("test_data JSON must be a list (user-level or flat samples)")

    if not data:
        return golds

    first = data[0]
    # User-level: each item has "query" list (and usually "user_id", "profile")
    if "query" in first:
        for user in data:
            for q in user.get("query") or []:
                golds.append({
                    "id": q.get("id", ""),
                    "output": q.get("output", ""),
                })
        return golds

    # Flat: each item has "id" and "output"
    if "id" in first and "output" in first:
        for sample in data:
            golds.append({
                "id": sample.get("id", ""),
                "output": sample.get("output", ""),
            })
        return golds

    raise ValueError(
        "test_data JSON: each element must have either 'query' (user-level) or 'id' and 'output' (flat)"
    )


def _is_parquet_path(path: str) -> bool:
    if not path:
        return False
    path = path.strip()
    if path.endswith(".parquet"):
        return True
    if os.path.isdir(path):
        return bool(glob.glob(os.path.join(path, "*.parquet")))
    return False


def load_golds(golds_json_path: str = None, test_data_path: str = None, task_name_hint: str = None) -> tuple:
    """
    Return (task_name, list of {id, output}).
    task_name from golds_json if provided; else None (caller can use preds task).
    test_data_path can be a parquet file/dir or a JSON file. task_name_hint is used for parquet user_id field.
    """
    if golds_json_path:
        with open(golds_json_path, "r") as f:
            obj = json.load(f)
        task = obj.get("task")
        golds = list(obj.get("golds", []))
        # Normalize to {id, output}
        out = []
        for g in golds:
            out.append({"id": g.get("id", ""), "output": g.get("output", "")})
        return task, out

    if test_data_path:
        if _is_parquet_path(test_data_path):
            golds = build_golds_from_parquet(test_data_path, task_name=task_name_hint)
            return task_name_hint, golds
        golds = build_golds_from_test_data_json(test_data_path)
        return None, golds

    raise ValueError("Provide either --golds_json or --test_data")


def load_preds(preds_json_path: str) -> tuple:
    """Return (task_name, list of {id, output})."""
    with open(preds_json_path, "r") as f:
        obj = json.load(f)
    task = obj.get("task")
    preds_raw = obj.get("golds", [])  # task_LoRA_longlamp saves predictions under "golds"
    preds = []
    for p in preds_raw:
        preds.append({
            "id": p.get("id", ""),
            "output": p.get("output", ""),
        })
    return task, preds


def evaluate_longlamp(preds_json_path: str, golds_json_path: str = None, test_data_path: str = None, output_file: str = None):
    """
    Run ROUGE evaluation for LongLaMP predictions.
    One of golds_json_path or test_data_path must be provided.
    test_data_path: parquet file/dir (test-*.parquet) or JSON (user-level or flat).
    """
    task_pred, preds = load_preds(preds_json_path)
    task_gold, golds = load_golds(
        golds_json_path=golds_json_path,
        test_data_path=test_data_path,
        task_name_hint=task_pred,
    )

    task_name = task_pred or task_gold
    if task_name and task_name not in LONGLAMP_TASKS:
        print(f"Warning: task '{task_name}' is not in {LONGLAMP_TASKS}; continuing anyway.")

    gold_by_id = {g["id"]: g["output"] for g in golds}
    pred_by_id = {p["id"]: p["output"] for p in preds}

    gold_ids = set(gold_by_id.keys())
    pred_ids = set(pred_by_id.keys())

    if gold_ids != pred_ids:
        missing_in_pred = gold_ids - pred_ids
        missing_in_gold = pred_ids - gold_ids
        if missing_in_pred:
            print(f"Warning: {len(missing_in_pred)} gold ids have no prediction; skipping.")
        if missing_in_gold:
            print(f"Warning: {len(missing_in_gold)} prediction ids have no gold; skipping.")
        common_ids = sorted(gold_ids & pred_ids)
    else:
        common_ids = sorted(gold_ids)

    if not common_ids:
        raise ValueError("No matching (gold_id, pred_id) pairs. Check id alignment.")

    ordered_golds = [gold_by_id[i] for i in common_ids]
    ordered_preds = [pred_by_id[i] for i in common_ids]

    metric_fn = create_metric_rouge()
    results = metric_fn(ordered_preds, ordered_golds)
    results["task"] = task_name
    results["num_samples"] = len(common_ids)

    if output_file:
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results written to {output_file}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate LongLaMP predictions with ROUGE (LaMP_4/5/7 style)."
    )
    parser.add_argument("--preds_json", required=True, help="Predictions JSON from task_LoRA_longlamp.py inference")
    parser.add_argument("--golds_json", default=None, help="Gold labels JSON: {task, golds: [{id, output}]}")
    parser.add_argument("--test_data", default=None, help="LongLaMP test data: parquet path (file or dir with test-*.parquet) or JSON (user-level/flat) to build golds from")
    parser.add_argument("--output_file", required=True, help="Path to write evaluation results JSON")

    args = parser.parse_args()

    if not args.golds_json and not args.test_data:
        parser.error("Provide either --golds_json or --test_data")
    if args.golds_json and args.test_data:
        parser.error("Provide only one of --golds_json or --test_data")

    if args.golds_json and not os.path.isfile(args.golds_json):
        print(f"Error: golds_json not found: {args.golds_json}", file=sys.stderr)
        sys.exit(1)
    if args.test_data and not (os.path.isfile(args.test_data) or os.path.isdir(args.test_data)):
        print(f"Error: test_data not found (file or directory): {args.test_data}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.preds_json):
        print(f"Error: preds_json not found: {args.preds_json}", file=sys.stderr)
        sys.exit(1)

    results = evaluate_longlamp(
        preds_json_path=args.preds_json,
        golds_json_path=args.golds_json,
        test_data_path=args.test_data,
        output_file=args.output_file,
    )
    print("ROUGE results:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
