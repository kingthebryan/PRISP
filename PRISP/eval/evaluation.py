import json
import zipfile
import glob
import os
import shutil
from collections import defaultdict

import os

os.environ['HF_EVALUATE_OFFLINE'] = '1'

import evaluate
from sklearn.metrics import accuracy_score, f1_score


def get_labels(task_name):
    """Get labels for classification tasks."""
    if task_name == "LaMP_1":
        return ["[1]", "[2]"]
    elif task_name == "LaMP_2N":
        return ["food & drink", "sports", "education", "parents", "religion", "travel", "business", "crime", "science & technology", "culture & arts", "entertainment", "politics", "women", "style & beauty", "healthy living"]
    elif task_name == "LaMP_2M":
        return ["sci-fi", "based on a book", "comedy", "action", "twist ending", "dystopia", "dark comedy", "classic", "psychology", "fantasy", "romance", "thought-provoking", "social commentary", "violence", "true story"]        
    elif task_name == "LaMP_3":
        return ["1", "2", "3", "4", "5"]
    else:
        raise ValueError("Invalid task_name")


def evaluate_task_predictions(golds_dict, preds_dict):
    """
    Evaluate task predictions against gold standard.
    
    Args:
        golds_dict: Dictionary with 'task' and 'golds' keys
        preds_dict: Dictionary with 'task' and 'golds' keys
    
    Returns:
        Dictionary with evaluation metrics
    """
    assert golds_dict["task"] == preds_dict["task"]
    task_name = golds_dict["task"]

    golds_dict = {y["id"]: y["output"] for y in golds_dict["golds"]}
    preds_dict = {x["id"]: x["output"] for x in preds_dict["golds"]}

    gold_ids = set(golds_dict.keys())
    pred_ids = set(preds_dict.keys())
    assert gold_ids >= pred_ids, "Unexpected predictions ids exist. {}".format(pred_ids-gold_ids)

    if task_name in ["LaMP_1", "LaMP_2N", "LaMP_2M"]:
        metric = create_metric_f1_accuracy(get_labels(task_name))
    elif task_name == "LaMP_3":
        metric = create_metric_mae_rmse()
    else:
        metric = create_metric_rouge()

    pred_ids = list(pred_ids)
    golds = [golds_dict[id] for id in pred_ids]
    preds = [preds_dict[id] for id in pred_ids]
    return metric(preds, golds)


def postprocess_text_classification(preds, labels):
    preds = [str(pred).strip() for pred in preds]
    labels = [str(label).strip() for label in labels]
    return preds, labels

def postprocess_text_generation(preds, labels):
    preds = [pred.strip() for pred in preds]
    labels = [[label.strip()] for label in labels]

    return preds, labels

def create_metric_f1_accuracy(all_labels):
    def create_mapping(x):
        try:
            return all_labels.index(x)
        except:
            return -1
    def compute_metrics(decoded_preds, decoded_labels):
        decoded_preds, decoded_labels = postprocess_text_classification(decoded_preds, decoded_labels)
        decoded_preds = [create_mapping(x) for x in decoded_preds]
        decoded_labels = [create_mapping(x) for x in decoded_labels]
        # Use sklearn directly instead of evaluate.load() to avoid version compatibility issues
        result_acc = accuracy_score(decoded_labels, decoded_preds)
        result_f1 = f1_score(decoded_labels, decoded_preds, labels=list(range(len(all_labels))), average="macro", zero_division=0)
        result = {"accuracy": result_acc, "f1": result_f1}
        return result
    return compute_metrics

def create_metric_mae_rmse():
    def create_mapping(x, y):
        try:
            return float(x)
        except:
            y = float(y)
            if abs(1 - y) > abs(5 - y):
                return 1.0
            else:
                return 5.0
    def compute_metrics(decoded_preds, decoded_labels):
        decoded_preds, decoded_labels = postprocess_text_classification(decoded_preds, decoded_labels)
        decoded_preds = [create_mapping(x,y) for x,y in zip(decoded_preds, decoded_labels)]
        decoded_labels = [create_mapping(x,x) for x in decoded_labels]
        
        # Calculate MAE and RMSE using scikit-learn
        from sklearn.metrics import mean_absolute_error, mean_squared_error
        import numpy as np
        mae = mean_absolute_error(decoded_labels, decoded_preds)
        mse = mean_squared_error(decoded_labels, decoded_preds)
        rmse = np.sqrt(mse)
        
        result = {"MAE": mae, "RMSE": rmse}
        return result
    return compute_metrics

def create_metric_rouge():
    def compute_metrics(decoded_preds, decoded_labels):
        # Clean predictions and labels directly without postprocess_text_generation
        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [label.strip() for label in decoded_labels]
        
        # Calculate ROUGE scores using rouge_score library
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        
        rouge1_scores = []
        rougeL_scores = []
        
        for pred, gold in zip(decoded_preds, decoded_labels):
            scores = scorer.score(gold, pred)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)
        
        avg_rouge1 = sum(rouge1_scores) / len(rouge1_scores) if rouge1_scores else 0
        avg_rougeL = sum(rougeL_scores) / len(rougeL_scores) if rougeL_scores else 0
        
        result = {"rouge-1": avg_rouge1, "rouge-L": avg_rougeL}
        return result
    return compute_metrics

class LaMPEvaluation(object):
    
    def __init__(self, all_golds_zip_file_addr = None, single_gold_json_file_addr = None, extract_addr = "./tmp") -> None:
        assert all_golds_zip_file_addr or single_gold_json_file_addr, "The golds should be provided for all datasets or at least one."
        assert not (all_golds_zip_file_addr and single_gold_json_file_addr), "The golds should be provided using zip file or json file not both."
        self.tasks_golds = dict()
        self.extract_addr = extract_addr
        self.evaluate_all_is_possible = False
        if all_golds_zip_file_addr:
            os.makedirs(self.extract_addr, exist_ok=True)
            with zipfile.ZipFile(all_golds_zip_file_addr, 'r') as zobj:
                zobj.extractall(path = extract_addr)
            for file_addr in glob.glob(os.path.join(self.extract_addr, "**/*.json"), recursive=True):
                with open(file_addr) as file:
                    task = json.load(file)
                    self.tasks_golds[task['task']] = task['golds']
            self._empty_dir(self.extract_addr)
            self.evaluate_all_is_possible = True
        if single_gold_json_file_addr:
            with open(single_gold_json_file_addr) as file:
                    task = json.load(file)
                    self.tasks_golds[task['task']] = task['golds']
    
    def _empty_dir(self, directory_path):
        for filename in os.listdir(directory_path):
            file_path = os.path.join(directory_path, filename)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f'Failed to delete {file_path}. Reason: {e}')

    def _get_all_gold_ids(self, task_name):
        return set([sample['id'] for sample in self.tasks_golds[task_name]])
    
    def _get_all_ids(self, input):
        return set([sample['id'] for sample in input])
    
    def evaluate_all(self, predicts_zipfile_addr):
        assert self.evaluate_all_is_possible, "You did not provide golds for all tasks."
        with zipfile.ZipFile(predicts_zipfile_addr, 'r') as zobj:
            zobj.extractall(path = self.extract_addr)
        results_raw = dict()
        all_task_names = set()
        for file_addr in glob.glob(os.path.join(self.extract_addr, "**/*.json"), recursive=True):
            with open(file_addr) as file:
                preds = json.load(file)
            all_task_names.add(preds['task'])
            results_raw[preds['task']] = self._evaluate_task(preds['golds'], preds['task'])
        self._empty_dir(self.extract_addr)
        assert len(all_task_names) == 7, "The provided results do not cover all the tasks in the benchmark."
        return results_raw

    def evaluate_task(self, predicts_json_addr, task_name):
        with open(predicts_json_addr) as file:
            preds = json.load(file)
        assert preds['task'] == task_name, "The provided task_name and the results do not match."
        assert preds['task'] in self.tasks_golds.keys(), "The provided golds cannot be used to evaluate this task."
        return self._evaluate_task(preds['golds'], task_name)

    def _evaluate_task(self, predictions, task_name):
        golds_dict = {y['id']:y['output'] for y in self.tasks_golds[task_name]}
        preds_dict = {x['id']:x['output'] for x in predictions}
        
        gold_ids = self._get_all_gold_ids(task_name)
        pred_ids = self._get_all_ids(predictions)

        assert gold_ids == pred_ids, "Predictions ids and gold ids do not match. {}".format(gold_ids-pred_ids)

        if task_name in ["LaMP_1", "LaMP_2N", "LaMP_2M"]:
            metric = create_metric_f1_accuracy(self._get_labels(task_name))
        elif task_name == "LaMP_3":
            metric = create_metric_mae_rmse()
        else:
            metric = create_metric_rouge()
        
        gold_ids = list(gold_ids)
        golds = [golds_dict[id] for id in gold_ids]
        preds = [preds_dict[id] for id in gold_ids]
        return metric(preds, golds)
    
    def _get_labels(self, task_name):
        if task_name == "LaMP_1":
            return ["[1]", "[2]"]
        elif task_name == "LaMP_2N":
            return ["food & drink", "sports", "education", "parents", "religion", "travel", "business", "crime", "science & technology", "culture & arts", "entertainment", "politics", "women", "style & beauty", "healthy living"]
        elif task_name == "LaMP_2M":
            return ["sci-fi", "based on a book", "comedy", "action", "twist ending", "dystopia", "dark comedy", "classic", "psychology", "fantasy", "romance", "thought-provoking", "social commentary", "violence", "true story"]        
        elif task_name == "LaMP_3":
            return ["1", "2", "3", "4", "5"]
        else:
            raise ValueError("Invalid task_name")
    
    def evaluate_task_per_user(self, predicts_json_addr, task_name, test_data_json_addr, anchor_tracking_data=None):
        """Evaluate task with per-user metrics and optional anchor tracking analysis."""
        with open(predicts_json_addr) as file:
            preds = json.load(file)
        assert preds['task'] == task_name, "The provided task_name and the results do not match."
        assert preds['task'] in self.tasks_golds.keys(), "The provided golds cannot be used to evaluate this task."
        
        # Load test data to get user-sample mapping
        with open(test_data_json_addr) as file:
            test_data = json.load(file)
        
        # Create user-sample mapping
        sample_to_user = {}
        for user in test_data:
            user_id = str(user['user_id'])
            for query in user['query']:
                sample_id = str(query['id'])
                sample_to_user[sample_id] = user_id
        
        #print(f"DEBUG: Created mapping for {len(sample_to_user)} samples to {len(set(sample_to_user.values()))} users")
        
        return self._evaluate_task_per_user(preds['golds'], task_name, sample_to_user, anchor_tracking_data)
    
    def _evaluate_task_per_user(self, predictions, task_name, sample_to_user_mapping, anchor_tracking_data=None):
        """Calculate per-user metrics with optional anchor tracking analysis."""
        # Use the golds from the single gold file, not from tasks_golds
        golds_dict = {y['id']: y['output'] for y in self.tasks_golds[task_name]}
        
        # Check if predictions have user_id field (new format) or need mapping (old format)
        has_user_ids = 'user_id' in predictions[0] if predictions else False
        
        if has_user_ids:
            # New format: predictions have user_id field
            preds_dict = {x['id']: {'output': x['output'], 'user_id': x['user_id']} for x in predictions}
            #print(f"DEBUG: Using user IDs from prediction file")
        else:
            # Old format: need to use mapping
            preds_dict = {x['id']: {'output': x['output']} for x in predictions}
            #print(f"DEBUG: Using sample-to-user mapping")
        
        #print(f"DEBUG: Number of gold samples: {len(golds_dict)}")
        #print(f"DEBUG: Number of prediction samples: {len(preds_dict)}")
        #print(f"DEBUG: Number of sample-to-user mappings: {len(sample_to_user_mapping)}")
        
        # Check if we have the right golds
        if len(golds_dict) == 0:
            print("ERROR: No gold samples found!")
            return {}
        
        # Group by user ID
        user_predictions = defaultdict(list)
        user_golds = defaultdict(list)
        
        matched_count = 0
        for sample_id in golds_dict.keys():
            if sample_id in preds_dict:
                if has_user_ids:
                    # New format: get user_id from prediction
                    user_id = preds_dict[sample_id]['user_id']
                    user_predictions[user_id].append(preds_dict[sample_id]['output'])
                    user_golds[user_id].append(golds_dict[sample_id])
                    matched_count += 1
                else:
                    # Old format: use mapping
                    if sample_id in sample_to_user_mapping:
                        user_id = sample_to_user_mapping[sample_id]
                        user_predictions[user_id].append(preds_dict[sample_id]['output'])
                        user_golds[user_id].append(golds_dict[sample_id])
                        matched_count += 1
        
        #print(f"DEBUG: Successfully matched {matched_count} samples")
        #print(f"DEBUG: Number of users with predictions: {len(user_predictions)}")
        
        # Show first few matches (debug only)
        # NOTE: keep a real statement inside the `if` block to avoid IndentationError
        for i, (user_id, preds) in enumerate(user_predictions.items()):
            if i < 3:  # Show first 3 users
                pass
                # print(f"DEBUG: User {user_id}: {len(preds)} predictions")
                # print(f"DEBUG:   First prediction: '{preds[0]}' vs gold: '{user_golds[user_id][0]}'")
        
        # Calculate metrics for each user based on task type
        per_user_results = {}
        
        for user_id in user_predictions.keys():
            if len(user_predictions[user_id]) > 0:
                # Clean predictions and golds for comparison
                cleaned_preds = [pred.strip() for pred in user_predictions[user_id]]
                cleaned_golds = [gold.strip() for gold in user_golds[user_id]]
                
                if task_name == "LaMP_3":  # product_rating - calculate MAE and RMSE
                    # Convert to numeric values for regression metrics
                    def create_mapping(x, y):
                        try:
                            return float(x)
                        except:
                            print(f"Warning: Could not convert prediction '{x}' to float")
                            y = float(y)
                            if abs(1 - y) > abs(5 - y):
                                return 1.0
                            else:
                                return 5.0
                    
                    numeric_preds = [create_mapping(x, y) for x, y in zip(cleaned_preds, cleaned_golds)]
                    numeric_golds = [float(y) for y in cleaned_golds]
                    
                    from sklearn.metrics import mean_absolute_error, mean_squared_error
                    import numpy as np
                    mae = mean_absolute_error(numeric_golds, numeric_preds)
                    mse = mean_squared_error(numeric_golds, numeric_preds)
                    rmse = np.sqrt(mse)
                    
                    per_user_results[user_id] = {
                        'mae': mae,
                        'rmse': rmse,
                        'num_samples': len(user_predictions[user_id])
                    }
                    
                elif task_name in ["LaMP_1", "LaMP_2N", "LaMP_2M"]:  # citation, news_categorize, movie_tagging - calculate accuracy and F1
                    all_labels = self._get_labels(task_name)
                    accuracy = accuracy_score(cleaned_golds, cleaned_preds)
                    
                    try:
                        f1 = f1_score(cleaned_golds, cleaned_preds, 
                                     labels=all_labels, average='macro', zero_division=0)
                    except Exception as e:
                        #print(f"DEBUG: F1 calculation failed for user {user_id}: {e}")
                        #print(f"DEBUG: Predictions: {cleaned_preds}")
                        #print(f"DEBUG: Golds: {cleaned_golds}")
                        #print(f"DEBUG: Labels: {all_labels}")
                        f1 = 0.0
                    
                    per_user_results[user_id] = {
                        'accuracy': accuracy,
                        'f1_score': f1,
                        'num_samples': len(user_predictions[user_id])
                    }
                    
                elif task_name in ["LaMP_4", "LaMP_5", "LaMP_7"]:  # news_headline, scholarly_title, tweet_paraphrase - calculate ROUGE
                    from rouge_score import rouge_scorer
                    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
                    
                    rouge1_scores = []
                    rougeL_scores = []
                    
                    for pred, gold in zip(cleaned_preds, cleaned_golds):
                        scores = scorer.score(gold, pred)
                        rouge1_scores.append(scores['rouge1'].fmeasure)
                        rougeL_scores.append(scores['rougeL'].fmeasure)
                    
                    avg_rouge1 = sum(rouge1_scores) / len(rouge1_scores) if rouge1_scores else 0
                    avg_rougeL = sum(rougeL_scores) / len(rougeL_scores) if rougeL_scores else 0
                    
                    per_user_results[user_id] = {
                        'rouge1': avg_rouge1,
                        'rougeL': avg_rougeL,
                        'num_samples': len(user_predictions[user_id])
                    }
        
        # Calculate summary statistics based on task type
        if task_name == "LaMP_3":  # product_rating
            maes = [user_data['mae'] for user_data in per_user_results.values()]
            rmses = [user_data['rmse'] for user_data in per_user_results.values()]
            
            summary_stats = {
                'num_users': len(per_user_results),
                'mean_mae': sum(maes) / len(maes) if maes else 0,
                'std_mae': (sum((x - sum(maes)/len(maes))**2 for x in maes) / len(maes))**0.5 if maes else 0,
                'mean_rmse': sum(rmses) / len(rmses) if rmses else 0,
                'std_rmse': (sum((x - sum(rmses)/len(rmses))**2 for x in rmses) / len(rmses))**0.5 if rmses else 0,
                'min_mae': min(maes) if maes else 0,
                'max_mae': max(maes) if maes else 0,
                'min_rmse': min(rmses) if rmses else 0,
                'max_rmse': max(rmses) if rmses else 0
            }
            
        elif task_name in ["LaMP_1", "LaMP_2N", "LaMP_2M"]:  # citation, news_categorize, movie_tagging
            accuracies = [user_data['accuracy'] for user_data in per_user_results.values()]
            f1_scores = [user_data['f1_score'] for user_data in per_user_results.values()]
            
            summary_stats = {
                'num_users': len(per_user_results),
                'mean_accuracy': sum(accuracies) / len(accuracies) if accuracies else 0,
                'std_accuracy': (sum((x - sum(accuracies)/len(accuracies))**2 for x in accuracies) / len(accuracies))**0.5 if accuracies else 0,
                'mean_f1': sum(f1_scores) / len(f1_scores) if f1_scores else 0,
                'std_f1': (sum((x - sum(f1_scores)/len(f1_scores))**2 for x in f1_scores) / len(f1_scores))**0.5 if f1_scores else 0,
                'min_accuracy': min(accuracies) if accuracies else 0,
                'max_accuracy': max(accuracies) if accuracies else 0,
                'min_f1': min(f1_scores) if f1_scores else 0,
                'max_f1': max(f1_scores) if f1_scores else 0
            }
            
        elif task_name in ["LaMP_4", "LaMP_5", "LaMP_7"]:  # news_headline, scholarly_title, tweet_paraphrase
            rouge1_scores = [user_data['rouge1'] for user_data in per_user_results.values()]
            rougeL_scores = [user_data['rougeL'] for user_data in per_user_results.values()]
            
            summary_stats = {
                'num_users': len(per_user_results),
                'mean_rouge1': sum(rouge1_scores) / len(rouge1_scores) if rouge1_scores else 0,
                'std_rouge1': (sum((x - sum(rouge1_scores)/len(rouge1_scores))**2 for x in rouge1_scores) / len(rouge1_scores))**0.5 if rouge1_scores else 0,
                'mean_rougeL': sum(rougeL_scores) / len(rougeL_scores) if rougeL_scores else 0,
                'std_rougeL': (sum((x - sum(rougeL_scores)/len(rougeL_scores))**2 for x in rougeL_scores) / len(rougeL_scores))**0.5 if rougeL_scores else 0,
                'min_rouge1': min(rouge1_scores) if rouge1_scores else 0,
                'max_rouge1': max(rouge1_scores) if rouge1_scores else 0,
                'min_rougeL': min(rougeL_scores) if rougeL_scores else 0,
                'max_rougeL': max(rougeL_scores) if rougeL_scores else 0
            }
        
        # Merge anchor information directly into per-user metrics if data is provided
        if anchor_tracking_data and 'anchor_usage_data' in anchor_tracking_data:
            anchor_usage_data = anchor_tracking_data['anchor_usage_data']
            
            # Merge anchor data into per-user metrics
            for user_id in per_user_results.keys():
                if user_id in anchor_usage_data:
                    user_anchor_data = anchor_usage_data[user_id]
                    anchor_log = user_anchor_data.get('anchor_usage_log', [])
                    anchor_summary = user_anchor_data.get('anchor_selection_summary', {})
                    
                    # Calculate anchor metrics
                    all_selected_anchors = []
                    for entry in anchor_log:
                        all_selected_anchors.extend(entry.get('selected_anchors', []))
                    
                    unique_anchors = len(set(all_selected_anchors)) if all_selected_anchors else 0
                    total_selections = len(all_selected_anchors)
                    
                    # Calculate anchor consistency
                    anchor_counts = {}
                    for anchor_idx in all_selected_anchors:
                        anchor_counts[anchor_idx] = anchor_counts.get(anchor_idx, 0) + 1
                    
                    if anchor_counts:
                        most_used_count = max(anchor_counts.values())
                        most_used_percentage = (most_used_count / total_selections) * 100
                    else:
                        most_used_percentage = 0
                    
                    # Add detailed anchor usage information to per-user results
                    per_user_results[user_id].update({
                        'anchor_usage_log': anchor_log,  # Include the full anchor usage log
                        'unique_anchors_used': unique_anchors,
                        'total_anchor_selections': total_selections,
                        'most_used_anchor_percentage': most_used_percentage,
                        'average_anchor_weight': anchor_summary.get('average_weights', 0),
                        'average_cosine_score': anchor_summary.get('average_cosine_scores', 0),
                        'anchor_diversity': unique_anchors / max(total_selections, 1),
                        'anchor_consistency': 1 - (unique_anchors / max(total_selections, 1))
                    })
            
            # Also create anchor analysis for summary
            anchor_analysis = self._analyze_anchor_usage_with_performance(
                per_user_results, anchor_usage_data
            )
        else:
            anchor_analysis = None
        
        result = {
            'per_user_metrics': per_user_results,
            'summary_statistics': summary_stats
        }
        
        if anchor_analysis:
            result['anchor_analysis'] = anchor_analysis
        
        return result
    
    def _analyze_anchor_usage_with_performance(self, per_user_results, anchor_usage_data):
        """
        Analyze anchor usage patterns in relation to user performance.
        """
        import numpy as np
        
        # Merge performance data with anchor usage data
        anchor_analysis = []
        
        for user_id, user_data in anchor_usage_data.items():
            if user_id in per_user_results:
                performance_data = per_user_results[user_id]
                anchor_summary = user_data.get('anchor_selection_summary', {})
                
                # Calculate anchor diversity metrics
                anchor_log = user_data.get('anchor_usage_log', [])
                all_selected_anchors = []
                for entry in anchor_log:
                    all_selected_anchors.extend(entry.get('selected_anchors', []))
                
                unique_anchors = len(set(all_selected_anchors)) if all_selected_anchors else 0
                total_selections = len(all_selected_anchors)
                
                # Calculate anchor consistency
                anchor_counts = {}
                for anchor_idx in all_selected_anchors:
                    anchor_counts[anchor_idx] = anchor_counts.get(anchor_idx, 0) + 1
                
                if anchor_counts:
                    most_used_count = max(anchor_counts.values())
                    most_used_percentage = (most_used_count / total_selections) * 100
                else:
                    most_used_percentage = 0
                
                # Determine primary metric based on task type
                if 'accuracy' in performance_data:
                    primary_metric = 'accuracy'
                    primary_value = performance_data['accuracy']
                elif 'mae' in performance_data:
                    primary_metric = 'mae'
                    primary_value = performance_data['mae']
                elif 'rouge1' in performance_data:
                    primary_metric = 'rouge1'
                    primary_value = performance_data['rouge1']
                else:
                    primary_metric = 'unknown'
                    primary_value = 0
                
                anchor_analysis.append({
                    'user_id': user_id,
                    'performance': {
                        'primary_metric': primary_metric,
                        'primary_value': primary_value,
                        'num_samples': performance_data.get('num_samples', 0)
                    },
                    'anchor_usage': {
                        'unique_anchors_used': unique_anchors,
                        'total_anchor_selections': total_selections,
                        'most_used_anchor_percentage': most_used_percentage,
                        'average_anchor_weight': anchor_summary.get('average_weights', 0),
                        'average_cosine_score': anchor_summary.get('average_cosine_scores', 0),
                        'anchor_diversity': unique_anchors / max(total_selections, 1),
                        'anchor_consistency': 1 - (unique_anchors / max(total_selections, 1))
                    }
                })
        
        if not anchor_analysis:
            return None
        
        # Calculate correlations and statistics
        primary_values = [item['performance']['primary_value'] for item in anchor_analysis]
        diversities = [item['anchor_usage']['anchor_diversity'] for item in anchor_analysis]
        consistencies = [item['anchor_usage']['anchor_consistency'] for item in anchor_analysis]
        cosine_scores = [item['anchor_usage']['average_cosine_score'] for item in anchor_analysis]
        anchor_weights = [item['anchor_usage']['average_anchor_weight'] for item in anchor_analysis]
        
        # Calculate correlations
        def safe_correlation(x, y):
            if len(x) < 2 or len(y) < 2:
                return 0.0
            try:
                return np.corrcoef(x, y)[0, 1] if not np.isnan(np.corrcoef(x, y)[0, 1]) else 0.0
            except:
                return 0.0
        
        correlations = {
            'diversity_performance': safe_correlation(diversities, primary_values),
            'consistency_performance': safe_correlation(consistencies, primary_values),
            'cosine_performance': safe_correlation(cosine_scores, primary_values),
            'weight_performance': safe_correlation(anchor_weights, primary_values)
        }
        
        # Identify problematic and successful users
        problematic_users = []
        successful_users = []
        
        for item in anchor_analysis:
            primary_value = item['performance']['primary_value']
            diversity = item['anchor_usage']['anchor_diversity']
            consistency = item['anchor_usage']['anchor_consistency']
            
            # Define thresholds based on metric type
            if item['performance']['primary_metric'] == 'accuracy':
                low_threshold = 0.3
                high_threshold = 0.6
            elif item['performance']['primary_metric'] == 'mae':
                low_threshold = 2.0  # Higher MAE is worse
                high_threshold = 1.0
                # For MAE, we need to invert the logic
                if primary_value > low_threshold and diversity > np.median(diversities):
                    problematic_users.append(item['user_id'])
                elif primary_value < high_threshold and consistency > np.median(consistencies):
                    successful_users.append(item['user_id'])
                continue
            else:  # rouge or other metrics
                low_threshold = 0.3
                high_threshold = 0.6
            
            # For accuracy and other metrics where higher is better
            if primary_value < low_threshold and diversity > np.median(diversities):
                problematic_users.append(item['user_id'])
            elif primary_value > high_threshold and consistency > np.median(consistencies):
                successful_users.append(item['user_id'])
        
        return {
            'total_users_analyzed': len(anchor_analysis),
            'correlations': correlations,
            'problematic_users': problematic_users,
            'successful_users': successful_users,
            'detailed_analysis': anchor_analysis,
            'summary_statistics': {
                'mean_diversity': np.mean(diversities),
                'mean_consistency': np.mean(consistencies),
                'mean_cosine_score': np.mean(cosine_scores),
                'mean_anchor_weight': np.mean(anchor_weights)
            }
        }