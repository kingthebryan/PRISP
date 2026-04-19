import argparse
import torch
from sklearn.cluster import KMeans
import numpy as np
import random
import json

parser = argparse.ArgumentParser()
parser.add_argument("--anchor_candidate_path", type=str, required=True,
                    help="Path to user_anchor_candidate.json for the target task")
parser.add_argument("--emb_path", type=str, default="user_history_emb.pt",
                    help="Path to user history embedding .pt file")
parser.add_argument("--output_path", type=str, default="anchor_user_idx.pt",
                    help="Path to save the anchor user index .pt file")
parser.add_argument("--n_clusters", type=int, default=50,
                    help="Number of K-means clusters (= number of anchor users)")
parser.add_argument("--min_profile_len", type=int, default=10,
                    help="Minimum profile length to be selected as an anchor user")
args = parser.parse_args()

with open(args.anchor_candidate_path, 'r') as f:
    anchor_candidate = json.load(f)

emb = torch.load(args.emb_path)
emb = emb.numpy()

k = args.n_clusters
kmeans = KMeans(n_clusters=k, random_state=0, max_iter=3000).fit(emb)
labels = kmeans.labels_

selected_indices = []

for i in range(k):
    cluster_indices = np.where(labels == i)[0]
    max_len = 0
    for idx in cluster_indices:
        if len(anchor_candidate[idx]['profile']) > max_len:
            max_len = len(anchor_candidate[idx]['profile'])
            selected_index = idx

    if max_len > args.min_profile_len:
        selected_indices.append(selected_index)

print(f"Selected {len(selected_indices)} anchor users")

torch.save(selected_indices, args.output_path)

print('Done!')
