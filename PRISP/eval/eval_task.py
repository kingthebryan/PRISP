from evaluation import LaMPEvaluation
import argparse
import json
import warnings
import os

warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser()

parser.add_argument("--golds_json", required=True, help="Address to all gold labels for the task as a json file")
parser.add_argument("--preds_json", required=True, help="Address to all predictions for the task as a json file")
parser.add_argument("--task_name", required=True, help="[LaMP_1, LaMP_2, LaMP_3, LaMP_4, LaMP_5, LaMP_6, LaMP_7]")
parser.add_argument("--output_file", required=True, help="Address to the results file")
parser.add_argument("--test_data_json", type=str, help="Path to test data JSON file (for per-user evaluation)")
parser.add_argument("--per_user", action="store_true", help="Enable per-user evaluation")
parser.add_argument("--anchor_tracking_file", type=str, help="Path to anchor tracking JSON file (for anchor analysis)")

if __name__ == "__main__":

    opts = parser.parse_args()

    evaluator = LaMPEvaluation(single_gold_json_file_addr=opts.golds_json)
    results = evaluator.evaluate_task(opts.preds_json, opts.task_name)
    
    # Load anchor tracking data if provided
    anchor_tracking_data = None
    if opts.anchor_tracking_file:
        try:
            with open(opts.anchor_tracking_file, 'r') as f:
                anchor_tracking_data = json.load(f)
            print(f"Loaded anchor tracking data from: {opts.anchor_tracking_file}")
        except Exception as e:
            print(f"Warning: Could not load anchor tracking data: {e}")
            anchor_tracking_data = None
    
    # Add per-user evaluation if requested
    if opts.per_user and opts.test_data_json:
        per_user_results = evaluator.evaluate_task_per_user(
            opts.preds_json, 
            opts.task_name, 
            opts.test_data_json,
            anchor_tracking_data
        )
        results['per_user_metrics'] = per_user_results
        
        # If anchor tracking data is available, include it in results for enhanced analysis
        if anchor_tracking_data and 'anchor_usage_data' in anchor_tracking_data:
            print(f"Including anchor usage data in results for enhanced analysis")
            results['anchor_usage_data'] = anchor_tracking_data['anchor_usage_data']
    
    with open(opts.output_file, "w") as file:
        json.dump(results, file, indent=2)
