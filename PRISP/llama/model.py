# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
import torch.utils.checkpoint
from tqdm import trange
import random
from collections import defaultdict
import json
import os
import time


# class EarlyReturnException(Exception):
#     def __init__(self, output):
#         super().__init__()
#         self.output = output

class LoraInjectedLinear(nn.Module):
    def __init__(
        self, in_features, out_features, lora_r, lora_alpha, lora_dropout=0.05, w_gate=False, use_bridge="none", bridge_dim=None, 
        use_domix=False, num_anchor_combinations=None, combo_k=2
    ):
        super().__init__()

        if lora_r > min(in_features, out_features):
            raise ValueError(
                f"LoRA rank {lora_r} must be less or equal than {min(in_features, out_features)}"
            )
        self.lora_r = lora_r
        self.lora_down = nn.Linear(in_features, lora_r, bias=False)
        self.dropout = nn.Dropout(lora_dropout)
        self.lora_up = nn.Linear(lora_r, out_features, bias=False)
        self.scale = 1. * lora_alpha / lora_r

        # Add bridge matrix support (BCA-style)
        self.use_bridge = use_bridge
        if use_bridge == "xavier":
            if bridge_dim is None:
                bridge_dim = lora_r  # Default to same as lora_r
            self.bridge_matrix = nn.Parameter(torch.zeros(lora_r, bridge_dim, dtype=self.lora_up.weight.dtype))
            self.bridge_dim = bridge_dim
            # Initialize bridge matrix with identity-like structure
            nn.init.xavier_uniform_(self.bridge_matrix)
            
        elif use_bridge == "uniform":
            # Initialize as diagonal matrix where each diagonal element sums to 1
            if bridge_dim is None:
                bridge_dim = lora_r
            self.bridge_matrix = nn.Parameter(torch.zeros(lora_r, bridge_dim, dtype=self.lora_up.weight.dtype))
            self.bridge_dim = bridge_dim
            min_dim = min(lora_r, bridge_dim)

            val = 1.0 / float(min_dim)
            
            # Set diagonal elements
            diagonal_values = torch.full((min_dim,), val, dtype=self.lora_up.weight.dtype)
            self.bridge_matrix.data[:min_dim, :min_dim] = torch.diag(diagonal_values)
            # Scale down the bridge matrix
            #self.bridge_matrix.data *= 0.1
        else:
            self.bridge_matrix = None
            self.bridge_dim = None

        # Add DoMIX support
        self.use_domix = use_domix
        self.num_anchor_combinations = num_anchor_combinations
        self.combo_k = combo_k
        
        if use_domix and num_anchor_combinations is not None:
            # Create concatenated LoRA parameters and bridge matrix in 2,4 quadrants
            # Create stacked parameters for DoMIX (combo_k-1 combinations, excluding base)
            self.lora_As_stacked = nn.Parameter(torch.zeros(combo_k - 1, lora_r, in_features, dtype=self.lora_up.weight.dtype))
            self.lora_Bs_stacked = nn.Parameter(torch.zeros(combo_k - 1, out_features, lora_r, dtype=self.lora_up.weight.dtype))
            self.lora_As_stacked.requires_grad = False
            self.lora_Bs_stacked.requires_grad = False
            
            # Create concatenated parameters (combo_k * lora_r total)
            self.lora_As_cat = nn.Parameter(torch.zeros(combo_k * lora_r, in_features, dtype=self.lora_up.weight.dtype))
            self.lora_Bs_cat = nn.Parameter(torch.zeros(out_features, combo_k * lora_r, dtype=self.lora_up.weight.dtype))
            self.lora_As_cat.requires_grad = False
            self.lora_Bs_cat.requires_grad = True
            
            # Create bridge matrix for selected k combinations
            # total_r = combo_k * lora_r (where combo_k is the size of each combination)
            # num_anchor_combinations is the total number of combinations (nCk)
            total_r = combo_k * lora_r
            
            # Learn full matrix
            self.domix_bridge_matrix = nn.Parameter(torch.zeros(total_r, total_r, dtype=self.lora_up.weight.dtype))
            
            # Initialize bridge matrix with block-diagonal structure for k combinations
            # Matrix structure: block diagonal where each block is lora_r x lora_r
            # [B1   0    0   ...]
            # [0   B2    0   ...]  
            # [0    0   B3   ...]
            # [...  ...  ... ...]
            
            # Initialize as diagonal matrix with uniform values 1/(2*r)
            diagonal_value = 1.0 / (combo_k * lora_r)
            self.domix_bridge_matrix.data.fill_(0.0)  # Fill with zeros first
            self.domix_bridge_matrix.data.fill_diagonal_(diagonal_value)  # Set diagonal
            
            self.domix_bridge_matrix.requires_grad = True
            
            # Flag to track if concatenation has been done
            self.cated = False
        else:
            self.domix_bridge_matrix = None
            self.lora_As_stacked = None
            self.lora_Bs_stacked = None
            self.lora_As_cat = None
            self.lora_Bs_cat = None
            self.cated = False

        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

        self.w_gate = w_gate
        self.name = None
        self.return_flag = False
        self.corpus = None
        self.label = None
        self.topk = None
        self.temperature = None
        self.sample = False
        self.sample_topk = None
        self.sample_temperature = None
        self.sample_top_p = None
        
        # Initialize anchor tracking attributes
        self.track_anchor_usage = False
        self.anchor_usage_log = []
        self.current_user_id = None
        self.current_sample_id = None
        
        # self.gate_layer_norm = nn.LayerNorm(
        #     self.params.dim, elementwise_affine=False
        # )
        # self.input_layer_norm = nn.LayerNorm(
        #     self.params.dim, elementwise_affine=False
        # )

        if w_gate:
            self.input_gate = nn.Parameter(torch.zeros(in_features, 1))
            # torch.nn.init.kaiming_uniform_(self.input_gate, nonlinearity='sigmoid')
            # torch.nn.init.xavier_normal_(self.input_gate)
            # torch.nn.init.xavier_uniform_(self.input_ga   te)


    def forward(self, x: torch.Tensor):
        previous_dtype = x.dtype
        x = x.to(self.lora_up.weight.dtype)

        if self.return_flag:

            dim = x.size(-1)
            normalized_shape = (dim,)

            hidden_state = torch.nn.functional.layer_norm(x, normalized_shape=normalized_shape)  # (B, S, D)

            # Safety check for corpus and gates
            if self.corpus is None or 'gate' not in self.corpus:
                raise RuntimeError(f"Corpus not properly initialized. Corpus: {self.corpus}")

            # Handle both tensor and list cases for gate
            gate_data = self.corpus['gate']
            if isinstance(gate_data, list):
                # Convert list to tensor if needed
                gate_tensor = torch.stack(gate_data)
            else:
                gate_tensor = gate_data
            
            # Ensure tensor is on correct device and has correct shape
            if not isinstance(gate_tensor, torch.Tensor):
                raise RuntimeError(f"Gate data is not a tensor: {type(gate_tensor)}")
            
            gate_state = torch.nn.functional.layer_norm(
                gate_tensor.cuda().squeeze(), normalized_shape=normalized_shape
            )  # (G, D)

            # Similarity in model-embedding space (DoMIX concat is only in LoRA params)
            scores = torch.matmul(hidden_state, gate_state.T)  # (B, S, G)
            scores = scores * math.sqrt(1 / dim)

            # Align with next-token labels
            scores = scores[:, :-1, :]               # (B, S-1, G)
            label = self.label[:, 1:]                # (B, S-1)
            label_mask = label.gt(0)                 # (B, S-1)
            scores[~label_mask] = 0                  # mask out padding

            # Mean-pool over valid positions → (B, G) → average over batch → (G)
            summed = torch.sum(scores, dim=1)        # (B, G)
            count = label_mask.unsqueeze(-1).sum(1)  # (B, 1)
            mean_pooled = summed / count.clamp_min(1)  # (B, G) guard div-by-zero
            scores = mean_pooled.mean(dim=0)         # (G,)

            # Top-k (or nucleus) selection & softmax weighting
            if self.sample:
                if self.sample_top_p is not None:
                    sorted_logits, sorted_indices = torch.sort(scores, descending=True)
                    cumulative_probs = torch.cumsum(
                        torch.softmax(sorted_logits.float() / self.sample_temperature, dim=-1), dim=-1
                    )
                    sorted_indices_to_remove = cumulative_probs > self.sample_top_p
                    sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                    sorted_indices_to_remove[0] = 0
                    if self.topk is not None and self.topk > 0:
                        sorted_indices_to_remove[:self.topk] = 0  # ensure at least topk kept

                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    scores[indices_to_remove] = torch.tensor(float('-inf'), device=scores.device)

                    sample_prob = torch.softmax(scores.float() / self.temperature, dim=0)
                    idx = torch.multinomial(sample_prob, num_samples=self.topk, replacement=False)

                    weights_topk_idx = idx
                    weights_topk_value = scores[weights_topk_idx]      
                else:
                    sample_score, candid_idx = torch.topk(scores, k=self.sample_topk)
                    sample_prob = torch.softmax(sample_score.float() / self.sample_temperature, dim=0)
                    idx = torch.multinomial(sample_prob, num_samples=self.topk, replacement=False)
                    weights_topk_idx = candid_idx[idx]
                    weights_topk_value = scores[weights_topk_idx]
            else:
                if self.sample_top_p is not None:
                    sorted_logits, sorted_indices = torch.sort(scores, descending=True)
                    cumulative_probs = torch.cumsum(
                        torch.softmax(sorted_logits.float() / self.sample_temperature, dim=-1), dim=-1
                    )
                    sorted_indices_to_remove = cumulative_probs > self.sample_top_p
                    sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                    sorted_indices_to_remove[0] = 0

                    sorted_indices_to_keep = ~sorted_indices_to_remove
                    indices_to_keep = sorted_indices[sorted_indices_to_keep]
                    selected_scores = scores[indices_to_keep]

                    weights_topk_idx = indices_to_keep
                    weights_topk_value = selected_scores
                else:
                    weights_topk_value, weights_topk_idx = torch.topk(scores, k=self.topk)

            weights_sfm = torch.softmax(weights_topk_value / self.temperature, dim=0)

            # === DoMIX parameter update path (fixed indentation) ===
            if self.use_domix and self.domix_bridge_matrix is not None:
                # Composition mode: populate from concatenated_loras
                if hasattr(self, 'corpus') and 'concatenated_loras' in self.corpus:
                    self._populate_stacked_from_concatenated()
                else:
                    # Normal training mode – only if we actually have LoRAs available
                    if hasattr(self, 'corpus') and 'loras' in self.corpus and self.corpus['loras'] is not None:
                        pass
                self.update_domix_parameters(weights_sfm.tolist(), weights_topk_idx.tolist())

            # Tracking & logging
            self.record = {
                "weights": weights_sfm.tolist(),
                "idx": weights_topk_idx.tolist(),
                "cosine_scores": scores.tolist(),
                "selected_scores": weights_topk_value.tolist(),
            }
            if getattr(self, 'track_anchor_usage', False):
                if not hasattr(self, 'anchor_usage_log'):
                    self.anchor_usage_log = []
                self.anchor_usage_log.append({
                    "user_id": getattr(self, 'current_user_id', 'unknown'),
                    "sample_id": getattr(self, 'current_sample_id', 'unknown'),
                    "module_name": self.name,
                    "selected_anchors": weights_topk_idx.tolist(),
                    "anchor_weights": weights_sfm.tolist(),
                    "all_cosine_scores": scores.tolist(),
                    "selected_scores": weights_topk_value.tolist(),
                    "temperature": self.temperature,
                    "topk": self.topk,
                })
            
            # Build weighted LoRA state if present
            if hasattr(self, 'corpus') and 'loras' in self.corpus and self.corpus['loras'] is not None:
                all_lora = self.corpus['loras']

                # Skip if LoRAs are not loaded yet (during gate selection phase)
                if len(all_lora) == 0:
                    return result.to(previous_dtype)

                keys = all_lora[0].keys()
                final_state = {}
                for j in range(weights_topk_idx.size(0)):
                    lora = all_lora[weights_topk_idx[j]]
                    if j == 0:
                        for key in keys:
                            lora_piece = lora[key].to(next(iter(self.parameters())).device)
                            final_state[key] = weights_sfm[j] * lora_piece
                    else:
                        for key in keys:
                            lora_piece = lora[key].to(next(iter(self.parameters())).device)
                            final_state[key] = final_state[key] + weights_sfm[j] * lora_piece

                # === Apply composed LoRA to parameters (fixed `del data` placement) ===
                for key, data in final_state.items():
                    if 'lora_up' in key:
                        if self.use_domix and self.domix_bridge_matrix is not None:
                            if data.size(0) == self.lora_up.out_features and data.size(1) == self.lora_r:
                                self.lora_Bs_cat.data[:, :self.lora_r] = data
                            elif data.size(1) > self.lora_r:
                                self.lora_up.weight.data = data[:, :self.lora_r]
                            else:
                                self.lora_up.weight.data = data
                        else:
                            self.lora_up.weight.data = data
                        del data

                    elif 'lora_down' in key:
                        if self.use_domix and self.domix_bridge_matrix is not None:
                            if data.size(0) == self.lora_r and data.size(1) == self.lora_down.in_features:
                                self.lora_As_cat.data[:self.lora_r, :] = data
                            elif data.size(0) > self.lora_r:
                                self.lora_down.weight.data = data[:self.lora_r, :]
                            else:
                                self.lora_down.weight.data = data
                        else:
                            self.lora_down.weight.data = data
                        del data  # ← stays inside branch

                if 'bridge_matrix' in key:
                    if self.use_bridge and not self.use_domix:
                        self.bridge_matrix.data = data
                        del data  # ← stays inside branch

                if 'domix_bridge_matrix' in key:
                    if self.use_domix:
                        if self.domix_bridge_matrix is not None:
                            self.domix_bridge_matrix.data = data
                            del data  # ← stays inside branch
            
            self.return_flag = False

        # Optional input gate
        if self.w_gate:
            input_gate_scores = torch.sum(x * (self.input_gate.squeeze()), dim=-1)
            input_gate_probs = torch.sigmoid(input_gate_scores)
            x = x * input_gate_probs.unsqueeze(-1)

        # === LoRA application paths ===
        if self.use_domix and self.domix_bridge_matrix is not None:
            # Check if we have optimized concatenated LoRA from prime optimizer
            if hasattr(self, 'corpus') and self.corpus is not None and 'optimized_concatenated_lora' in self.corpus:
                # Use optimized concatenated LoRA from prime optimizer
                optimized_lora = self.corpus['optimized_concatenated_lora']
                
                # Extract concatenated A and B matrices
                lora_down_key = f"{self.name}.lora_down.weight"
                lora_up_key = f"{self.name}.lora_up.weight"
                
                if lora_down_key in optimized_lora:
                    concatenated_As = optimized_lora[lora_down_key]
                    self.lora_As_cat.copy_(concatenated_As)
                
                if lora_up_key in optimized_lora:
                    concatenated_Bs = optimized_lora[lora_up_key]
                    self.lora_Bs_cat.copy_(concatenated_Bs)
                
                self.cated = True
            else:
                # Regular DoMIX concatenation
                if not self.cated:
                    with torch.no_grad():
                        # Concatenate A
                        lora_As_stacked_reshaped = self.lora_As_stacked.view(-1, self.lora_down.in_features)
                        concatenated_As = torch.cat([self.lora_down.weight, lora_As_stacked_reshaped], dim=0)

                        # Strict alignment check
                        assert self.lora_As_cat.size(0) == concatenated_As.size(0), (
                            f"DoMIX concat size mismatch for {self.name}: "
                            f"A_cat_rows={self.lora_As_cat.size(0)} vs concat_rows={concatenated_As.size(0)}"
                        )
                        self.lora_As_cat.copy_(concatenated_As)

                        # Concatenate B
                        lora_Bs_stacked_reshaped = (
                            self.lora_Bs_stacked.permute(1, 0, 2).contiguous().view(self.lora_up.out_features, -1)
                        )
                        concatenated_Bs = torch.cat([self.lora_up.weight, lora_Bs_stacked_reshaped], dim=1)
                        self.lora_Bs_cat.copy_(concatenated_Bs)
                        self.cated = True
            
            # Use optimized DoMIX bridge matrix if available
            bridge_matrix = self.domix_bridge_matrix
            if hasattr(self, 'corpus') and self.corpus is not None and 'optimized_domix_bridge' in self.corpus:
                optimized_bridge = self.corpus['optimized_domix_bridge']
                bridge_key = f"{self.name}.domix_bridge_matrix"
                if bridge_key in optimized_bridge:
                    bridge_matrix = optimized_bridge[bridge_key]
            
            # x -> A_cat -> bridge(DoMIX) -> B_cat
            result = ((self.dropout(x) @ self.lora_As_cat.T) @ bridge_matrix.T) @ self.lora_Bs_cat.T * self.scale
            
        elif self.use_bridge and self.bridge_matrix is not None:
            # Standard bridge insertion mode: x -> A -> ( @ bridge ) -> B
            current_input_dim = x.size(-1)
            expected_input_dim = self.lora_down.in_features
            if current_input_dim != expected_input_dim:
                print("WARNING: Input dimension mismatch in LoRA layer:")
                print(f"  Expected: {expected_input_dim}, Got: {current_input_dim}")
                print(f"  Input shape: {x.shape}")
                print(f"  LoRA down weight shape: {self.lora_down.weight.shape}")
                print(f"  Bridge matrix shape: {self.bridge_matrix.shape}")
                
                if current_input_dim <= self.bridge_matrix.size(0):
                    adjusted_bridge = self.bridge_matrix[:current_input_dim, :current_input_dim]
                    result = self.lora_up(self.lora_down(self.dropout(x)) @ adjusted_bridge) * self.scale
                else:
                    # Fallback: plain LoRA
                    result = self.lora_up(self.lora_down(self.dropout(x))) * self.scale
            else:
                result = self.lora_up(self.lora_down(self.dropout(x)) @ self.bridge_matrix) * self.scale

        else:
            # Plain LoRA
            result = self.lora_up(self.lora_down(self.dropout(x))) * self.scale
            
        result = result.to(previous_dtype)
        return result

    
    def re_init_param(self):
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        if self.use_bridge and self.bridge_matrix is not None:
            nn.init.xavier_uniform_(self.bridge_matrix)
            self.bridge_matrix.data *= 0.1
        if self.use_domix:
            if self.domix_bridge_matrix is not None:
                # Initialize bridge matrix with block-diagonal structure
                self.domix_bridge_matrix.data.zero_()
                combo_k = self.domix_bridge_matrix.size(0) // self.lora_r
                
                # Initialize each diagonal block with small random values
                for i in range(combo_k):
                    start_idx = i * self.lora_r
                    end_idx = (i + 1) * self.lora_r
                    self.domix_bridge_matrix.data[start_idx:end_idx, start_idx:end_idx] = torch.randn(self.lora_r, self.lora_r, dtype=self.domix_bridge_matrix.dtype) * 0.1
            
            if self.lora_As_stacked is not None:
                nn.init.kaiming_uniform_(self.lora_As_stacked, a=math.sqrt(5))
            if self.lora_Bs_stacked is not None:
                nn.init.zeros_(self.lora_Bs_stacked)
            if self.lora_Bs_cat is not None:
                nn.init.zeros_(self.lora_Bs_cat)
            # Reset concatenation flag
            self.cated = False
    
    def update_domix_parameters(self, anchor_weights, anchor_indices):
        """Update DoMIX concatenated parameters based on anchor selection"""
        if not self.use_domix or self.domix_bridge_matrix is None:
            return
            
        # Update the stacked parameters based on anchor selection
        # This method should be called after anchor selection to update the concatenated structure
        if hasattr(self, 'corpus') and self.corpus is not None and 'loras' in self.corpus:
            all_lora = self.corpus['loras']
            
            # Skip if LoRAs are not loaded yet (during gate selection phase)
            if all_lora is None or len(all_lora) == 0:
                return
            
            keys = all_lora[0].keys()
            
            # Reset stacked parameters
            if self.lora_As_stacked is not None:
                self.lora_As_stacked.data.zero_()
            if self.lora_Bs_stacked is not None:
                self.lora_Bs_stacked.data.zero_()
            
            # For DoMIX: populate all nC2 combinations, not just selected ones
            if hasattr(self, 'anchor_combinations') and self.anchor_combinations is not None:
                # Use the concatenated LoRAs that are already constructed
                filled_slots = 0
                for i, lora in enumerate(all_lora):
                    if i >= self.num_anchor_combinations:
                        break
                    
                    for key in keys:
                        if 'lora_down' in key and self.lora_As_stacked is not None:
                            # Use the concatenated LoRA A matrix directly
                            self.lora_As_stacked.data[i] = lora[key].to(self.lora_As_stacked.device)
                            filled_slots += 1
                        elif 'lora_up' in key and self.lora_Bs_stacked is not None:
                            # Use the concatenated LoRA B matrix directly
                            self.lora_Bs_stacked.data[i] = lora[key].to(self.lora_Bs_stacked.device)
                
            else:
                # Fallback: Update with selected anchors (original behavior)
                for i, (weight, idx) in enumerate(zip(anchor_weights, anchor_indices)):
                    if i >= self.num_anchor_combinations:
                        break
                        
                    lora = all_lora[idx]
                    for key in keys:
                        if 'lora_down' in key and self.lora_As_stacked is not None:
                            self.lora_As_stacked.data[i] = lora[key].to(self.lora_As_stacked.device) * weight
                        elif 'lora_up' in key and self.lora_Bs_stacked is not None:
                            self.lora_Bs_stacked.data[i] = lora[key].to(self.lora_Bs_stacked.device) * weight
            
            # Reset concatenation flag to trigger re-concatenation
            self.cated = False

            # Clear GPU cache to prevent memory accumulation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Debug: report how many stacked combos are non-empty for this module
            try:
                if self.lora_As_stacked is not None:
                    with torch.no_grad():
                        filled_mask = (self.lora_As_stacked.abs().sum(dim=(1, 2)) > 0)
                        num_filled = int(filled_mask.sum().item())
                        total_slots = int(self.lora_As_stacked.size(0))
            except Exception:
                pass

    def _populate_stacked_from_concatenated(self):
        """Populate stacked parameters from concatenated_loras during composition"""
        if not hasattr(self, 'corpus') or 'concatenated_loras' not in self.corpus:
            return
            
        concatenated_loras = self.corpus['concatenated_loras']
        
        # Check if we need to resize stacked parameters for concatenated LoRAs
        if concatenated_loras and self.lora_As_stacked is not None:
            # Get the first concatenated LoRA to check dimensions
            first_lora = concatenated_loras[0]
            for key, value in first_lora.items():
                if 'lora_down' in key:
                    concatenated_rank = value.size(0)  # This should be 16 (8+8)
                    expected_rank = self.lora_r  # This should be 8
                    
                    if concatenated_rank != expected_rank:
                        # Resize stacked parameters to match concatenated LoRA dimensions
                        new_size = (self.num_anchor_combinations, concatenated_rank, self.lora_down.in_features)
                        self.lora_As_stacked = nn.Parameter(torch.zeros(new_size, dtype=self.lora_As_stacked.dtype, device=self.lora_As_stacked.device))
                        self.lora_As_stacked.requires_grad = False
                        
                        # Also resize the concatenated tensor to match new dimensions
                        new_cat_size = (self.lora_r + self.num_anchor_combinations * concatenated_rank, self.lora_down.in_features)
                        self.lora_As_cat = nn.Parameter(torch.zeros(new_cat_size, dtype=self.lora_As_cat.dtype, device=self.lora_As_cat.device))
                        self.lora_As_cat.requires_grad = False
                        
                        # Also resize the DoMIX bridge matrix to match new total rank
                        new_total_rank = self.lora_r + self.num_anchor_combinations * concatenated_rank
                        new_bridge_size = (new_total_rank, new_total_rank)
                        self.domix_bridge_matrix = nn.Parameter(torch.zeros(new_bridge_size, dtype=self.domix_bridge_matrix.dtype, device=self.domix_bridge_matrix.device))
                        self.domix_bridge_matrix.requires_grad = False
                    break
        
        if concatenated_loras and self.lora_Bs_stacked is not None:
            # Get the first concatenated LoRA to check B dimensions
            first_lora = concatenated_loras[0]
            for key, value in first_lora.items():
                if 'lora_up' in key:
                    concatenated_rank = value.size(1)  # This should be 16 (8+8)
                    expected_rank = self.lora_r  # This should be 8
                    
                    if concatenated_rank != expected_rank:
                        # Resize stacked parameters to match concatenated LoRA dimensions
                        new_size = (self.num_anchor_combinations, self.lora_up.out_features, concatenated_rank)
                        self.lora_Bs_stacked = nn.Parameter(torch.zeros(new_size, dtype=self.lora_Bs_stacked.dtype, device=self.lora_Bs_stacked.device))
                        self.lora_Bs_stacked.requires_grad = False
                        
                        # Also resize the concatenated tensor to match new dimensions
                        new_cat_size = (self.lora_up.out_features, self.lora_r + self.num_anchor_combinations * concatenated_rank)
                        self.lora_Bs_cat = nn.Parameter(torch.zeros(new_cat_size, dtype=self.lora_Bs_cat.dtype, device=self.lora_Bs_cat.device))
                        self.lora_Bs_cat.requires_grad = False
                    break
        
        # Reset stacked parameters
        if self.lora_As_stacked is not None:
            self.lora_As_stacked.data.zero_()
        if self.lora_Bs_stacked is not None:
            self.lora_Bs_stacked.data.zero_()
        
        # Populate from concatenated_loras
        filled_slots = 0
        for i, lora_dict in enumerate(concatenated_loras):
            if i >= self.num_anchor_combinations:
                break
                
            for key, value in lora_dict.items():
                if 'lora_down' in key and self.lora_As_stacked is not None:
                    self.lora_As_stacked.data[i] = value.to(self.lora_As_stacked.device)
                    filled_slots += 1
                elif 'lora_up' in key and self.lora_Bs_stacked is not None:
                    self.lora_Bs_stacked.data[i] = value.to(self.lora_Bs_stacked.device)
        
        
        # Reset concatenation flag to trigger re-concatenation
        self.cated = False
        
        # Clear GPU cache to prevent memory accumulation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    

@dataclass
class ModelArgs:
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: Optional[int] = None
    vocab_size: int = -1  # defined later by tokenizer
    multiple_of: int = 256  # make SwiGLU hidden layer size multiple of large power of 2
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 1e-5

    max_batch_size: int = 4
    max_seq_len: int = 4096

    w_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 8
    lora_dropout: float = 0.05
    target_modules: Tuple[str] = ('q_proj', 'k_proj', 'v_proj', 'o_proj')     # Option

    grad_ckpt: bool = True
    w_gate: bool = False
    use_bridge: str = "none"  # Bridge matrix initialization method: "xavier", "uniform", or "none"
    bridge_dim: Optional[int] = None  # Bridge matrix dimension (defaults to lora_r if None)
    use_domix: bool = False  # Enable DoMIX-style LoRA concatenation
    num_anchor_combinations: Optional[int] = None  # Number of anchor combinations for DoMIX
    combo_k: int = 2  # Size of each combination (e.g., 2 for pairs)


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        """
        Initialize the RMSNorm normalization layer.

        Args:
            dim (int): The dimension of the input tensor.
            eps (float, optional): A small value added to the denominator for numerical stability. Default is 1e-6.

        Attributes:
            eps (float): A small value added to the denominator for numerical stability.
            weight (nn.Parameter): Learnable scaling parameter.

        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        """
        Apply the RMSNorm normalization to the input tensor.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The normalized tensor.

        """
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        """
        Forward pass through the RMSNorm layer.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor after applying RMSNorm.

        """
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    """
    Precompute the frequency tensor for complex exponentials (cis) with given dimensions.

    This function calculates a frequency tensor with complex exponentials using the given dimension 'dim'
    and the end index 'end'. The 'theta' parameter scales the frequencies.
    The returned tensor contains complex values in complex64 data type.

    Args:
        dim (int): Dimension of the frequency tensor.
        end (int): End index for precomputing frequencies.
        theta (float, optional): Scaling factor for frequency computation. Defaults to 10000.0.

    Returns:
        torch.Tensor: Precomputed frequency tensor with complex exponentials.

    
        

    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)  # type: ignore
    freqs = torch.outer(t, freqs).float()  # type: ignore
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    """
    Reshape frequency tensor for broadcasting it with another tensor.

    This function reshapes the frequency tensor to have the same shape as the target tensor 'x'
    for the purpose of broadcasting the frequency tensor during element-wise operations.

    Args:
        freqs_cis (torch.Tensor): Frequency tensor to be reshaped.
        x (torch.Tensor): Target tensor for broadcasting compatibility.

    Returns:
        torch.Tensor: Reshaped frequency tensor.

    Raises:
        AssertionError: If the frequency tensor doesn't match the expected shape.
        AssertionError: If the target tensor 'x' doesn't have the expected number of dimensions.
    """
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings to input tensors using the given frequency tensor.

    This function applies rotary embeddings to the given query 'xq' and key 'xk' tensors using the provided
    frequency tensor 'freqs_cis'. The input tensors are reshaped as complex numbers, and the frequency tensor
    is reshaped for broadcasting compatibility. The resulting tensors contain rotary embeddings and are
    returned as real tensors.

    Args:
        xq (torch.Tensor): Query tensor to apply rotary embeddings.
        xk (torch.Tensor): Key tensor to apply rotary embeddings.
        freqs_cis (torch.Tensor): Precomputed frequency tensor for complex exponentials.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Tuple of modified query tensor and key tensor with rotary embeddings.

        

    """
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )


class Attention(nn.Module):
    """Multi-head attention module."""
    def __init__(self, args: ModelArgs):
        """
        Initialize the Attention module.

        Args:
            args (ModelArgs): Model configuration parameters.

        Attributes:
            n_kv_heads (int): Number of key and value heads.
            n_local_heads (int): Number of local query heads.
            n_local_kv_heads (int): Number of local key and value heads.
            n_rep (int): Number of repetitions for local heads.
            head_dim (int): Dimension size of each attention head.
            wq (ColumnParallelLinear): Linear transformation for queries.
            wk (ColumnParallelLinear): Linear transformation for keys.
            wv (ColumnParallelLinear): Linear transformation for values.
            wo (RowParallelLinear): Linear transformation for output.
            cache_k (torch.Tensor): Cached keys for attention.
            cache_v (torch.Tensor): Cached values for attention.

        """
        super().__init__()
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        # model_parallel_size = fs_init.get_model_parallel_world_size()
        self.n_local_heads = args.n_heads 
        self.n_local_kv_heads = self.n_kv_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = args.dim // args.n_heads

        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False,)
        self.wk = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False,)
        self.wv = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False,)
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False,)
        self.args = args

        if args.w_lora:
            if 'q_proj' in args.target_modules:
                self.lora_wq = LoraInjectedLinear(self.wq.in_features, self.wq.out_features, lora_r=args.lora_r,
                                                  lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, w_gate=args.w_gate,
                                                  use_bridge=args.use_bridge, bridge_dim=args.bridge_dim,
                                                  use_domix=args.use_domix, num_anchor_combinations=args.num_anchor_combinations, combo_k=args.combo_k,
)
            if 'k_proj' in args.target_modules:
                self.lora_wk = LoraInjectedLinear(self.wk.in_features, self.wk.out_features, lora_r=args.lora_r,
                                                  lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, w_gate=args.w_gate,
                                                  use_bridge=args.use_bridge, bridge_dim=args.bridge_dim,
                                                  use_domix=args.use_domix, num_anchor_combinations=args.num_anchor_combinations, combo_k=args.combo_k,
)

            if 'v_proj' in args.target_modules:
                self.lora_wv = LoraInjectedLinear(self.wv.in_features, self.wv.out_features, lora_r=args.lora_r,
                                                  lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, w_gate=args.w_gate,
                                                  use_bridge=args.use_bridge, bridge_dim=args.bridge_dim,
                                                  use_domix=args.use_domix, num_anchor_combinations=args.num_anchor_combinations, combo_k=args.combo_k,
)

            if 'o_proj' in args.target_modules:
                self.lora_wo = LoraInjectedLinear(self.wo.in_features, self.wo.out_features, lora_r=args.lora_r,
                                                  lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, w_gate=args.w_gate,
                                                  use_bridge=args.use_bridge, bridge_dim=args.bridge_dim,
                                                  use_domix=args.use_domix, num_anchor_combinations=args.num_anchor_combinations, combo_k=args.combo_k,
)

        # if not self.training:
        #     self.cache_k = torch.zeros(
        #         (
        #             args.max_batch_size,
        #             args.max_seq_len,
        #             self.n_local_kv_heads,
        #             self.head_dim,
        #         )
        #     ).cuda()
        #     self.cache_v = torch.zeros(
        #         (
        #             args.max_batch_size,
        #             args.max_seq_len,
        #             self.n_local_kv_heads,
        #             self.head_dim,
        #         )
        #     ).cuda()

    def train(self, mode: bool = True):
        if mode:
            self.cache_k = None
            self.cache_v = None
        else:
            self.cache_k = torch.zeros(
                (self.args.max_batch_size, self.args.max_seq_len, self.n_local_heads, self.head_dim)
            ).cuda()
            self.cache_v = torch.zeros(
                (self.args.max_batch_size, self.args.max_seq_len, self.n_local_heads, self.head_dim)
            ).cuda()
        return super().train(mode)


    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor],
    ):
        """
        Forward pass of the attention module.

        Args:
            x (torch.Tensor): Input tensor. - (batch_size, seq_len, dim)
            start_pos (int): Starting position for caching.
            freqs_cis (torch.Tensor): Precomputed frequency tensor.
            mask (torch.Tensor, optional): Attention mask tensor.

        Returns:
            torch.Tensor: Output tensor after attention.

        """
        bsz, seqlen, _ = x.shape
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)

        if self.args.w_lora:
            if 'q_proj' in self.args.target_modules:
                xq = xq + self.lora_wq(x)
            if 'k_proj' in self.args.target_modules:
                xk = xk + self.lora_wk(x)
            if 'v_proj' in self.args.target_modules:
                xv = xv + self.lora_wv(x)

        xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis)
        
        if not self.training:
            # print('cache')
            self.cache_k = self.cache_k.to(xq)
            self.cache_v = self.cache_v.to(xq)

            self.cache_k[:bsz, start_pos : start_pos + seqlen] = xk
            self.cache_v[:bsz, start_pos : start_pos + seqlen] = xv

            keys = self.cache_k[:bsz, : start_pos + seqlen]
            values = self.cache_v[:bsz, : start_pos + seqlen]

        else:
            assert start_pos==0
            keys = xk
            values = xv

        # repeat k/v heads if n_kv_heads < n_heads
        keys = repeat_kv(keys, self.n_rep)  # (bs, cache_len + seqlen, n_local_heads, head_dim)
        values = repeat_kv(values, self.n_rep)  # (bs, cache_len + seqlen, n_local_heads, head_dim)

        xq = xq.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        keys = keys.transpose(1, 2) # (bs, n_local_heads, cache_len + seqlen, head_dim)
        values = values.transpose(1, 2) # (bs, n_local_heads, cache_len + seqlen, head_dim)
        
        scores = torch.matmul(xq, keys.transpose(2, 3)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores + mask  # (bs, n_local_heads, seqlen, cache_len + seqlen)
        # print(scores.size())
        # print(scores.dtype)

        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        output = torch.matmul(scores, values)  # (bs, n_local_heads, seqlen, head_dim)
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        
        if self.args.w_lora and 'o_proj' in self.args.target_modules:
            return self.wo(output) + self.lora_wo(output)
        else:
            return self.wo(output)


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        multiple_of: int,
        ffn_dim_multiplier: Optional[float],
        args: ModelArgs
    ):
        """
        Initialize the FeedForward module.

        Args:
            dim (int): Input dimension.
            hidden_dim (int): Hidden dimension of the feedforward layer.
            multiple_of (int): Value to ensure hidden dimension is a multiple of this value.
            ffn_dim_multiplier (float, optional): Custom multiplier for hidden dimension. Defaults to None.

        Attributes:
            w1 (ColumnParallelLinear): Linear transformation for the first layer.
            w2 (RowParallelLinear): Linear transformation for the second layer.
            w3 (ColumnParallelLinear): Linear transformation for the third layer.

        """
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        # custom dim factor multiplier
        if ffn_dim_multiplier is not None:
            hidden_dim = int(ffn_dim_multiplier * hidden_dim)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        # self.w1 = ColumnParallelLinear(
        #     dim, hidden_dim, bias=False, gather_output=False, init_method=lambda x: x
        # )
        # self.w2 = RowParallelLinear(
        #     hidden_dim, dim, bias=False, input_is_parallel=True, init_method=lambda x: x
        # )
        # self.w3 = ColumnParallelLinear(
        #     dim, hidden_dim, bias=False, gather_output=False, init_method=lambda x: x
        # )

        self.w1 = nn.Linear(dim, hidden_dim, bias=False,)    # gate_proj
        self.w2 = nn.Linear(hidden_dim, dim, bias=False,)    # down_proj
        self.w3 = nn.Linear(dim, hidden_dim, bias=False,)    # up_proj

        self.params = args

        if self.params.w_lora:
            if 'up_proj' in args.target_modules:
                self.lora_w3 = LoraInjectedLinear(self.w3.in_features, self.w3.out_features, lora_r=args.lora_r,
                                                  lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, w_gate=args.w_gate,
                                                  use_bridge=args.use_bridge, bridge_dim=args.bridge_dim,
                                                  use_domix=args.use_domix, num_anchor_combinations=args.num_anchor_combinations, combo_k=args.combo_k,
)
            if 'down_proj' in args.target_modules:
                self.lora_w2 = LoraInjectedLinear(self.w2.in_features, self.w2.out_features, lora_r=args.lora_r,
                                                  lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, w_gate=args.w_gate,
                                                  use_bridge=args.use_bridge, bridge_dim=args.bridge_dim,
                                                  use_domix=args.use_domix, num_anchor_combinations=args.num_anchor_combinations, combo_k=args.combo_k,
)
            if 'gate_proj' in args.target_modules:
                self.lora_w1 = LoraInjectedLinear(self.w1.in_features, self.w1.out_features, lora_r=args.lora_r,
                                                  lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, w_gate=args.w_gate,
                                                  use_bridge=args.use_bridge, bridge_dim=args.bridge_dim,
                                                  use_domix=args.use_domix, num_anchor_combinations=args.num_anchor_combinations, combo_k=args.combo_k,
)
                
    def forward(self, x):
        up_x = self.w3(x)
        gate_x = self.w1(x)

        if self.params.w_lora:
            if 'up_proj' in self.params.target_modules:
                up_x = up_x + self.lora_w3(x)

            if 'gate_proj' in self.params.target_modules:
                gate_x = gate_x + self.lora_w1(x)

        down_input = F.silu(gate_x) * up_x
        out = self.w2(down_input)

        if self.params.w_lora:
            if 'down_proj' in self.params.target_modules:
                out = out + self.lora_w2(down_input)

        return out


class TransformerBlock(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        """
        Initialize a TransformerBlock.

        Args:
            layer_id (int): Identifier for the layer.
            args (ModelArgs): Model configuration parameters.

        Attributes:
            n_heads (int): Number of attention heads.
            dim (int): Dimension size of the model.
            head_dim (int): Dimension size of each attention head.
            attention (Attention): Attention module.
            feed_forward (FeedForward): FeedForward module.
            layer_id (int): Identifier for the layer.
            attention_norm (RMSNorm): Layer normalization for attention output.
            ffn_norm (RMSNorm): Layer normalization for feedforward output.

        """
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads
        self.attention = Attention(args)
        self.feed_forward = FeedForward(
            dim=args.dim,
            hidden_dim=4 * args.dim,
            multiple_of=args.multiple_of,
            ffn_dim_multiplier=args.ffn_dim_multiplier,
            args=args
        )
        self.layer_id = layer_id
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor],
    ):
        """
        Perform a forward pass through the TransformerBlock.

        Args:
            x (torch.Tensor): Input tensor.
            start_pos (int): Starting position for attention caching.
            freqs_cis (torch.Tensor): Precomputed cosine and sine frequencies.
            mask (torch.Tensor, optional): Masking tensor for attention. Defaults to None.

        Returns:
            torch.Tensor: Output tensor after applying attention and feedforward layers.

        """
        h = x + self.attention.forward(
            self.attention_norm(x), start_pos, freqs_cis, mask
        )
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out


class Transformer(nn.Module):
    def __init__(self, params: ModelArgs):
        """
        Initialize a Transformer model.

        Args:
            params (ModelArgs): Model configuration parameters.

        Attributes:
            params (ModelArgs): Model configuration parameters.
            vocab_size (int): Vocabulary size.
            n_layers (int): Number of layers in the model.
            tok_embeddings (ParallelEmbedding): Token embeddings.
            layers (torch.nn.ModuleList): List of Transformer blocks.
            norm (RMSNorm): Layer normalization for the model output.
            output (ColumnParallelLinear): Linear layer for final output.
            freqs_cis (torch.Tensor): Precomputed cosine and sine frequencies.

        """
        super().__init__()
        self.params = params
        self.vocab_size = params.vocab_size
        self.n_layers = params.n_layers

        # self.tok_embeddings = ParallelEmbedding(
        #     params.vocab_size, params.dim, init_method=lambda x: x
        # )
        self.tok_embeddings = nn.Embedding(
            params.vocab_size, params.dim,
        )

        self.criterion = torch.nn.CrossEntropyLoss(ignore_index=0)


        self.layers = torch.nn.ModuleList()
        for layer_id in range(params.n_layers):
            self.layers.append(TransformerBlock(layer_id, params))

        self.norm = RMSNorm(params.dim, eps=params.norm_eps)
        # self.output = ColumnParallelLinear(
        #     params.dim, params.vocab_size, bias=False, init_method=lambda x: x
        # )
        self.output = nn.Linear(params.dim, params.vocab_size, bias=False,)

        self.freqs_cis = precompute_freqs_cis(
            # Note that self.params.max_seq_len is multiplied by 2 because the token limit for the Llama 2 generation of models is 4096. 
            # Adding this multiplier instead of using 4096 directly allows for dynamism of token lengths while training or fine-tuning.
            self.params.dim // self.params.n_heads, self.params.max_seq_len * 2
        )

        self.grad_ckpt = params.grad_ckpt

    # @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, labels: torch.Tensor):
        """
        Perform a forward pass through the Transformer model.

        Args:
            tokens (torch.Tensor): Input token indices.
            start_pos (int): Starting position for attention caching.

        Returns:
            torch.Tensor: Output logits after applying the Transformer model.

        """
        start_pos = 0
        _bsz, seqlen = tokens.shape
        h = self.tok_embeddings(tokens)
        self.freqs_cis = self.freqs_cis.to(h.device)
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]

        mask = None
        if seqlen > 1:
            mask = torch.full(
                (seqlen, seqlen), float("-inf"), device=tokens.device, dtype=torch.float32
            )

            mask = torch.triu(mask, diagonal=1)

            # When performing key-value caching, we compute the attention scores
            # only for the new sequence. Thus, the matrix of scores is of size
            # (seqlen, cache_len + seqlen), and the only masked entries are (i, j) for
            # j > cache_len + i, since row i corresponds to token cache_len + i.
            mask = torch.hstack([
                torch.zeros((seqlen, start_pos), device=tokens.device),
                mask
            ]).type_as(h)

        if self.grad_ckpt == False or self.training==False:
            for layer in self.layers:
                h = layer(h, start_pos, freqs_cis, mask)
            h = self.norm(h)
            output = self.output(h).float()

        else:
            h = self.layers[0](h, start_pos, freqs_cis, mask)            
            output = self._ckpt_forward(h, start_pos, freqs_cis, mask)
        
        output = output[:, :-1, :].reshape(-1, self.vocab_size)
        labels = labels[:, 1:].flatten()

        c_loss = self.criterion(output, labels)
        return c_loss
    
    def _ckpt_forward(self, h, start_pos, freqs_cis, mask):
        for layer in self.layers[1:]:
            h = torch.utils.checkpoint.checkpoint(layer, h, start_pos, freqs_cis, mask)
        h = self.norm(h)
        output = torch.utils.checkpoint.checkpoint(self.output, h).float()

        return output

    @torch.inference_mode()
    def forward_only(self, tokens: torch.Tensor, start_pos: int):
        _bsz, seqlen = tokens.shape
        h = self.tok_embeddings(tokens)
        self.freqs_cis = self.freqs_cis.to(h.device)
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]

        mask = None
        if seqlen > 1:
            # mask = torch.full((1, 1, seqlen, seqlen), float("-inf"), device=tokens.device)
            # mask = torch.triu(mask, diagonal=start_pos + 1).type_as(h)
            mask = torch.triu(torch.full((seqlen, seqlen), float("-inf"), device=h.device, dtype=torch.float32), 1)#.to(dtype=torch.bfloat16)

        for layer in self.layers:
            h = layer(h, start_pos, freqs_cis, mask)
        h = self.norm(h)
        
        output = self.output(h[:, -1, :])  # only compute last logits

        return output.float()


    def set_lora_trainable(self):
        param_lora  = []
        # adapter = []

        for name, param in self.named_parameters():
            # if any(n in name for n in adapter):
            #     param.requires_grad = True
            #     param.data = param.data.float()
            #     param_adapter.append(param)
            if "lora" in name or "bridge_matrix" in name:
                param.requires_grad = True
                # param.data = param.data.float()
                param_lora.append(param)
            else:
                param.requires_grad = False

        return param_lora

    def set_all_frozen(self):
        # adapter = []

        for name, param in self.named_parameters():
            # if any(n in name for n in adapter):
            #     param.requires_grad = True
            #     param.data = param.data.float()
            #     param_adapter.append(param)
            param.requires_grad = False


    def set_gate_trainable(self):
        param_gate  = []
        # adapter = []

        for name, param in self.named_parameters():
            # if any(n in name for n in adapter):
            #     param.requires_grad = True
            #     param.data = param.data.float()
            #     param_adapter.append(param)
            if ("gate" in name or "domix_bridge_matrix" in name or "lora_Bs_cat" in name):  # 추가
                param.requires_grad = True
                param_gate.append(param)
            else:
                param.requires_grad = False

        return param_gate
    
    def set_anchor_combinations(self, anchor_combinations):
        """Set the anchor combinations for DoMIX mode"""
        self.anchor_combinations = anchor_combinations
        
        # Also set in all LoRA modules
        for n, m in self.named_modules():
            if isinstance(m, LoraInjectedLinear):
                m.anchor_combinations = anchor_combinations
                
        # DoMIX parameters are already sized correctly based on combo_k
        # No resizing needed in the new structure
    
    def _resize_domix_parameters(self, combo_size):
        """DEPRECATED: Resize DoMIX parameters to match the current per-combination size (k).
        
        This function is no longer needed in the new combo_k-based structure 
        where parameters are sized correctly from the beginning.
        """
        # No longer needed - parameters are already correctly sized based on combo_k
        pass
    
    def set_gate_and_bridge_trainable(self):
        """Unfreeze gate and per-anchor bridge_matrix (non-DoMIX) for training together."""
        param_list = []
        for name, param in self.named_parameters():
            # Train gate and per-module bridge_matrix; keep domix bridge excluded here
            if ("gate" in name) or ("bridge_matrix" in name and "domix_bridge_matrix" not in name):
                param.requires_grad = True
                param_list.append(param)
            else:
                param.requires_grad = False
        return param_list

    def print_trainable_params(self):
        trainable_params = 0
        all_param = 0

        for _, param in self.named_parameters():
            num_params = param.numel()

            all_param += num_params
            if param.requires_grad:
                trainable_params += num_params

        print("trainable param. - {}%".format((trainable_params/all_param)*100))
        
        return trainable_params, all_param
    
    def lora_state_dict(self):
        """Return state_dict with weights of LoRA's A and B matrices and bridge matrices.

        Args:
            model: model with LoRA layers

        Returns:
            Weights of LoRA layers including bridge matrices if enabled

        """
        my_state_dict = self.state_dict()
        
        # Include bridge matrices if they exist
        lora_keys = [k for k in my_state_dict if 'lora' in k]
        bridge_keys = [k for k in my_state_dict if 'bridge_matrix' in k]
        
        return {k: my_state_dict[k] for k in my_state_dict if k in lora_keys + bridge_keys}
    
    def gate_state_dict(self):
        """Return state_dict with only input_gate parameters (excluding base model weights like gate_proj.weight).

        Returns:
            Only input_gate parameters, excluding base model gate_proj weights
        """
        my_state_dict = self.state_dict()
        
        # Only include input_gate parameters, exclude base model weights (gate_proj.weight, etc.)
        return {k: my_state_dict[k] for k in my_state_dict if 'input_gate' in k and 'gate_proj.weight' not in k}
    
    def domix_bridge_state_dict(self):
        """Return state_dict with only DoMIX bridge matrices.
        
        Returns:
            Only DoMIX bridge matrix parameters
        """
        my_state_dict = self.state_dict()
        
        # Only include domix_bridge_matrix parameters
        domix_bridge_keys = [k for k in my_state_dict if 'domix_bridge_matrix' in k]
        
        return {k: my_state_dict[k] for k in my_state_dict if k in domix_bridge_keys}
    
    def load_pretrained_bridge_matrices(self, anchor_bridge_paths, anchor_combinations):
        """Load pre-trained bridge matrices from train_anchor_PEFT and arrange them in 2,4 quadrants.
        
        Args:
            anchor_bridge_paths: List of paths to individual anchor bridge matrices
            anchor_combinations: List of (anchor1_idx, anchor2_idx) tuples for DoMIX combinations
        """
        if not self.params.use_domix:
            return
            
        # Find all LoRA modules with DoMIX bridge matrices
        domix_modules = []
        for name, module in self.named_modules():
            if hasattr(module, 'use_domix') and module.use_domix:
                if hasattr(module, 'domix_bridge_matrix') and module.domix_bridge_matrix is not None:
                    domix_modules.append((name, module))
        
        if not domix_modules:
            return
            
            
        # Load all anchor bridge matrices
        anchor_bridges = {}
        for i, bridge_path in enumerate(anchor_bridge_paths):
            if os.path.exists(bridge_path):
                bridge_data = torch.load(bridge_path, map_location='cuda')
                anchor_bridges[i] = bridge_data
                print(f"Loaded bridge matrix from {bridge_path}")
            else:
                print(f"Warning: Bridge matrix not found at {bridge_path}")
        
        # Update each DoMIX module
        for module_name, module in domix_modules:
            # Get total_r and initialize bridge matrix
            if module.domix_bridge_matrix is not None:
                total_r = module.domix_bridge_matrix.size(0)
                module.domix_bridge_matrix.data.zero_()
            else:
                continue
            quadrant_size = total_r // 2
            
            for combo_idx, (anchor1_idx, anchor2_idx) in enumerate(anchor_combinations):
                if anchor1_idx in anchor_bridges and anchor2_idx in anchor_bridges:
                    # Get bridge matrices for the two anchors
                    bridge1 = anchor_bridges[anchor1_idx]
                    bridge2 = anchor_bridges[anchor2_idx]

                    # Find per-anchor bridge_matrix tensors
                    bridge1_matrix = None
                    bridge2_matrix = None
                    for key, value in bridge1.items():
                        if 'bridge_matrix' in key and 'domix_bridge_matrix' not in key:
                            bridge1_matrix = value
                            break
                    for key, value in bridge2.items():
                        if 'bridge_matrix' in key and 'domix_bridge_matrix' not in key:
                            bridge2_matrix = value
                            break
                    
                    if bridge1_matrix is not None and bridge2_matrix is not None:
                        # Determine LoRA rank r
                        r = getattr(module, 'lora_r', None)
                        if r is None:
                            if hasattr(module, 'lora_As_cat') and module.lora_As_cat is not None:
                                r = module.lora_As_cat.size(0)
                            else:
                                continue
                            
                        # combo_k composition: place bridges in block-diagonal structure
                        if module.domix_bridge_matrix is not None:
                            if total_r == module.combo_k * r and len(anchor_combinations) == 1 and len(anchor_combinations[0]) == 2:
                                # For pairs (combo_k=2): place two bridges in diagonal blocks
                                module.domix_bridge_matrix.data[0:r, 0:r] = bridge1_matrix.to(module.domix_bridge_matrix.dtype)[:r, :r]
                                module.domix_bridge_matrix.data[r:2*r, r:2*r] = bridge2_matrix.to(module.domix_bridge_matrix.dtype)[:r, :r]
                                # Off-diagonals stay zero
                            else:
                                # General-case: map combo block after base slot
                                combo_block_start = r + combo_idx * r
                                combo_block_end = combo_block_start + r
                                module.domix_bridge_matrix.data[combo_block_start:combo_block_end, combo_block_start:combo_block_end] = bridge1_matrix.to(module.domix_bridge_matrix.dtype)[:r, :r]

                        print(f"Placed bridge matrices for combination {combo_idx}: anchors {anchor1_idx}, {anchor2_idx} in {module_name}")
                else:
                    print(f"Warning: Missing bridge matrices for combination {combo_idx}: anchors {anchor1_idx}, {anchor2_idx}")
        
            # ... existing code ...

    def load_other_lora_into_stacked(self, other_lora_state_or_path):
        """Load another LoRA checkpoint into the DoMIX stacked buffers as 'other'.
        Expects DoMIX to be enabled and current combo size k>=2 so stacked has size (k-1,...).
        """
        if isinstance(other_lora_state_or_path, str):
            other_sd = torch.load(other_lora_state_or_path, map_location='cpu')
        elif isinstance(other_lora_state_or_path, dict):
            other_sd = other_lora_state_or_path
        else:
            raise ValueError("other_lora_state_or_path must be a file path or state dict")

        for name, module in self.named_modules():
            if hasattr(module, 'lora_As_stacked') and hasattr(module, 'lora_Bs_stacked') \
               and module.lora_As_stacked is not None and module.lora_Bs_stacked is not None:
                key_base = name + "."
                key_down = key_base + "lora_down.weight"
                key_up = key_base + "lora_up.weight"
                if key_down in other_sd and key_up in other_sd:
                    try:
                        module.lora_As_stacked.data[0].copy_(other_sd[key_down].to(module.lora_As_stacked.dtype))
                        module.lora_Bs_stacked.data[0].copy_(other_sd[key_up].to(module.lora_Bs_stacked.dtype))
                        module.cated = False  # force re-concat
                    except Exception as e:
                        print(f"Warning: failed stacked load for {name}: {e}")

    def reset_lora_parameters(self):
        for m in self.modules():
            if isinstance(m, LoraInjectedLinear):
                m.re_init_param()

    def reset_gate_parameters(self):
        for m in self.modules():
            if isinstance(m, LoraInjectedLinear) and m.w_gate:
                m.input_gate.data.zero_()
                # torch.nn.init.kaiming_uniform_(m.input_gate, nonlinearity='sigmoid')
                # torch.nn.init.xavier_normal_(m.input_gate)
                # torch.nn.init.xavier_uniform_(m.input_gate)

    def enable_anchor_tracking(self, user_id=None, sample_id=None):
        """Enable tracking of which anchors are used for each user"""
        self.track_anchor_usage = True
        if user_id:
            self.current_user_id = user_id
        if sample_id:
            self.current_sample_id = sample_id
        
        for module in self.modules():
            if hasattr(module, 'track_anchor_usage'):
                module.track_anchor_usage = True
                if user_id:
                    module.current_user_id = user_id
                if sample_id:
                    module.current_sample_id = sample_id

        # Ensure each LoRA-injected linear module has a proper name for logging
        for module_name, module in self.named_modules():
            # Set the name only for LoRA injected linear layers, which perform logging
            if type(module).__name__ == 'LoraInjectedLinear':
                module.name = module_name

    def disable_anchor_tracking(self):
        """Disable anchor tracking"""
        self.track_anchor_usage = False
        for module in self.modules():
            if hasattr(module, 'track_anchor_usage'):
                module.track_anchor_usage = False

    def get_anchor_usage_log(self):
        """Get the log of anchor usage from all modules"""
        usage_log = []
        for module in self.modules():
            if hasattr(module, 'anchor_usage_log'):
                usage_log.extend(module.anchor_usage_log)
        return usage_log

    def clear_anchor_usage_log(self):
        """Clear the anchor usage log"""
        for module in self.modules():
            if hasattr(module, 'anchor_usage_log'):
                module.anchor_usage_log = []

    def set_trainable_modules(self, target: Tuple[str]):

        # param_lora  = []
        # adapter = []

        self.params.target_modules = target
        
        namedict = {
            'q_proj': 'lora_wq',
            'k_proj': 'lora_wk',
            'v_proj': 'lora_wv',
            'o_proj': 'lora_wo',
            'up_proj': 'lora_w3',
            'down_proj': 'lora_w2',
            'gate_proj': 'lora_w1',
        }

        module_list = []
        for i in target:
            module_list.append(namedict[i])

        for name, param in self.named_parameters():
            # if any(n in name for n in adapter):
            #     param.requires_grad = True
            #     param.data = param.data.float()
            #     param_adapter.append(param)

            requires_grad = False
            for j in module_list:
                if j in name:
                    requires_grad = True

            # Also make bridge matrices trainable if LoRA is trainable
            if 'bridge_matrix' in name:
                for j in module_list:
                    if j.replace('lora_', '') in name.replace('bridge_matrix', ''):
                        requires_grad = True
                        break

            param.requires_grad = requires_grad
            # param.data = param.data.float()
            # param_lora.append(param)

        # return param_lora


    def merge_lora_parameters(self, ratio=1.0):
        # Assuming `self` is the model containing both LLM and LoRA parameters.
        # `ratio` is a hyperparameter to scale the effect of LoRA modifications.

        # Create a mapping from LoRA parameter names to their corresponding original module.
        name_to_module = {}
        for name, param in self.named_parameters():
            # Exclude DoMIX-specific parameters and other non-standard LoRA parameters
            if ("lora" in name and "gate" not in name and "bridge_matrix" not in name and 
                "lora_As_stacked" not in name and "lora_Bs_stacked" not in name and 
                "lora_As_cat" not in name and "lora_Bs_cat" not in name and 
                "domix_bridge_matrix" not in name):
                # Extract the base module name by removing the LoRA specific suffix.
                # print(name)
                module_name = name.rsplit('.', 2)[0]  # This removes the last two components (e.g., "lora_down.weight")
                if module_name not in name_to_module:
                    try:
                        # Directly map to the parameter object for now.
                        # This assumes the naming convention matches directly with how the parameters are stored in the model.
                        # print(module_name)
                        name_to_module[module_name] = self.get_parameter(name.rsplit('.', 2)[0].replace('lora_', '')+'.weight')
                    except AttributeError:
                        # Skip if the module doesn't have a weight attribute (e.g., Attention module)
                        print(f"Warning: Skipping {module_name} as it doesn't have a weight attribute")
                        continue
        # print(name_to_module)
        # Now, iterate over the LoRA parameters and merge them into the original model weights.
        for lora_name, lora_param in self.named_parameters():
            # Skip DoMIX-specific parameters
            if ("lora_down" in lora_name and 
                "lora_As_stacked" not in lora_name and "lora_Bs_stacked" not in lora_name and 
                "lora_As_cat" not in lora_name and "lora_Bs_cat" not in lora_name):
                up_name = lora_name.replace("lora_down", "lora_up")
                base_name = lora_name.rsplit('.', 2)[0]  # Get the base module name.

                # Get the corresponding LoRA "up" parameter and the original module parameter.
                up_param = self.get_parameter(up_name)
                base_param = name_to_module[base_name]

                # Check if bridge matrix exists for this module (exclude DoMIX bridge matrix)
                bridge_name = lora_name.replace("lora_down", "bridge_matrix")
                bridge_param = None
                if bridge_name in dict(self.named_parameters()) and "domix_bridge_matrix" not in bridge_name:
                    bridge_param = self.get_parameter(bridge_name)

                # Calculate the merged weight.
                dim = lora_param.size(0)
                alpha = self.params.lora_alpha  # In actual use, alpha might be defined differently or be a learned parameter.
                scale = alpha / dim
                
                if bridge_param is not None:
                    # With bridge matrix: base + ratio * (up @ bridge @ down) * scale
                    merged_weight = base_param.data + ratio * (up_param @ bridge_param @ lora_param) * scale
                else:
                    # Standard LoRA: base + ratio * (up @ down) * scale
                    merged_weight = base_param.data + ratio * (up_param @ lora_param) * scale

                # Update the original module weight.
                base_param.data = merged_weight

        self.reset_lora_parameters()
        self.set_lora_trainable()

    def _setup_domix_composition(self, name2module, load_gate_on_demand, load_lora_on_demand, load_domix_bridge_on_demand, gate_paths, lora_paths, domix_bridge_paths, anchor_dir, model_type="llama"):
        """Setup DoMIX composition by dynamically constructing concatenated LoRAs"""
        # For DoMIX, we need to load individual anchor LoRAs and construct combinations
        # The gate_paths should contain combination checkpoints, but we need individual anchors for concatenation
        
        # Load the anchor_idx file that was used during training to get the correct mapping
        # This should be passed from lora_composition.py
        anchor_idx = None
        if hasattr(self, 'anchor_idx') and self.anchor_idx is not None:
            anchor_idx = self.anchor_idx
        else:
            print("Warning: anchor_idx not available, using directory-based mapping")
        
        # Load individual anchor LoRAs for dynamic concatenation
        individual_anchor_lora_cache = {}
        if anchor_dir is not None:
            # Load individual anchor LoRAs from anchor_dir
            individual_anchor_dirs = [d for d in os.listdir(anchor_dir) if d.startswith('user_')]
            for anchor_dir_name in individual_anchor_dirs:
                # Determine the correct checkpoint file based on model type
                if model_type == "gemma":
                    lora_path = os.path.join(anchor_dir, anchor_dir_name, 'gemma_ckpt.pt')
                else:
                    lora_path = os.path.join(anchor_dir, anchor_dir_name, 'lora_ckpt.pt')
                
                if os.path.exists(lora_path):
                    individual_anchor_lora_cache[anchor_dir_name] = torch.load(lora_path, map_location='cpu')
        
        # Extract anchor combinations from combination directory names
        # Sort the gate_paths to ensure we process them in the same order as training
        gate_paths_sorted = sorted(gate_paths)
        anchor_combinations = []
        for gate_path in gate_paths_sorted:
            # Extract combination info from path like "combination_combo_0_1"
            dir_name = os.path.basename(os.path.dirname(gate_path))
            if dir_name.startswith('combination_combo_'):
                combo_str = dir_name.replace('combination_combo_', '')
                try:
                    anchor1_idx, anchor2_idx = map(int, combo_str.split('_'))
                    anchor_combinations.append((anchor1_idx, anchor2_idx))
                except ValueError:
                    print(f"Warning: Could not parse combination from {dir_name}")
        
        
        for module_name, params in load_gate_on_demand(gate_paths_sorted[0]).items():
            name = module_name.replace('.input_gate', '')
            name2module[name] = {
                'gate': [],
                'loras': [],
                'domix_bridge': [],  # Store DoMIX bridge matrices
                'concatenated_loras': [],  # Store concatenated LoRA structures
            }

            # Iterate through combinations in the same order as training
            for i in range(len(gate_paths_sorted)):
                gate_i = load_gate_on_demand(gate_paths_sorted[i])

                gate_param = gate_i[module_name]
                
                # For DoMIX, we don't load LoRA from cache - we construct them dynamically
                # So we create an empty lora_param that will be replaced by concatenated_lora
                lora_param = {}
                
                # Add DoMIX bridge matrix if available
                domix_bridge_param = {}
                if i < len(domix_bridge_paths) and domix_bridge_paths:
                    domix_bridge_i = load_domix_bridge_on_demand(domix_bridge_paths[i])
                    if domix_bridge_i is not None:
                        for n, m in domix_bridge_i.items():
                            if name in n:
                                domix_bridge_param[n] = m
                
                # For DoMIX, construct the concatenated LoRA structure
                # This should match the structure created in train_anchor_gate.py
                if i < len(anchor_combinations):
                    anchor1_idx, anchor2_idx = anchor_combinations[i]
                    concatenated_lora = self._construct_concatenated_lora(
                        lora_param, name, individual_anchor_lora_cache, 
                        anchor1_idx, anchor2_idx, anchor_dir, model_type,
                        anchor_idx, getattr(self, 'all_user_data', None)
                    )
                else:
                    # Fallback: use original lora_param
                    concatenated_lora = lora_param
                
                name2module[name]['gate'].append(gate_param)
                name2module[name]['loras'].append(lora_param)
                name2module[name]['domix_bridge'].append(domix_bridge_param)
                name2module[name]['concatenated_loras'].append(concatenated_lora)

            # Stack the gate parameters into a tensor for DoMIX mode
            name2module[name]['gate'] = torch.stack(name2module[name]['gate'], dim=0)

    def _construct_concatenated_lora(self, lora_param, module_name, individual_anchor_lora_cache, anchor1_idx, anchor2_idx, anchor_dir, model_type="llama", anchor_idx=None, all_user_data=None):
        """Construct concatenated LoRA structure for DoMIX"""
        # Since we're following the same iteration order as training, we can use simple directory-based mapping
        # The combination directories are created in the same order as the anchor_combinations list
        
        # Get all user directories and sort them to ensure consistent ordering
        anchor_dirs = [d for d in os.listdir(anchor_dir) if d.startswith('user_')]
        anchor_dirs.sort()  # Ensure consistent ordering
        
        if anchor1_idx >= len(anchor_dirs) or anchor2_idx >= len(anchor_dirs):
            print(f"Warning: Anchor indices {anchor1_idx}, {anchor2_idx} out of range for {len(anchor_dirs)} anchors")
            return lora_param
        
        anchor1_dir = anchor_dirs[anchor1_idx]
        anchor2_dir = anchor_dirs[anchor2_idx]
        
        # Load the two individual anchor LoRAs
        if model_type == "gemma":
            anchor1_path = os.path.join(anchor_dir, anchor1_dir, 'gemma_ckpt.pt')
            anchor2_path = os.path.join(anchor_dir, anchor2_dir, 'gemma_ckpt.pt')
        else:
            anchor1_path = os.path.join(anchor_dir, anchor1_dir, 'lora_ckpt.pt')
            anchor2_path = os.path.join(anchor_dir, anchor2_dir, 'lora_ckpt.pt')
        
        if not os.path.exists(anchor1_path) or not os.path.exists(anchor2_path):
            print(f"Warning: Missing anchor LoRA files for combination {anchor1_idx}, {anchor2_idx}")
            return lora_param
        
        try:
            anchor1_lora = torch.load(anchor1_path, map_location='cpu')
            anchor2_lora = torch.load(anchor2_path, map_location='cpu')
        except Exception as e:
            print(f"Warning: Failed to load anchor LoRAs: {e}")
            return lora_param
        
        # Construct concatenated LoRA structure
        concatenated_lora = {}
        
        # Find LoRA parameters for this module in both anchors
        anchor1_lora_params = {}
        anchor2_lora_params = {}
        
        for key, value in anchor1_lora.items():
            if module_name in key:
                anchor1_lora_params[key] = value
        
        for key, value in anchor2_lora.items():
            if module_name in key:
                anchor2_lora_params[key] = value
        
        # Concatenate lora_down (A) matrices vertically
        lora_down_key = f"{module_name}.lora_down.weight"
        if lora_down_key in anchor1_lora_params and lora_down_key in anchor2_lora_params:
            anchor1_down = anchor1_lora_params[lora_down_key]
            anchor2_down = anchor2_lora_params[lora_down_key]
            # Concatenate vertically: [A1; A2]
            concatenated_down = torch.cat([anchor1_down, anchor2_down], dim=0)
            concatenated_lora[lora_down_key] = concatenated_down
        
        # Concatenate lora_up (B) matrices horizontally
        lora_up_key = f"{module_name}.lora_up.weight"
        if lora_up_key in anchor1_lora_params and lora_up_key in anchor2_lora_params:
            anchor1_up = anchor1_lora_params[lora_up_key]
            anchor2_up = anchor2_lora_params[lora_up_key]
            # Concatenate horizontally: [B1, B2]
            concatenated_up = torch.cat([anchor1_up, anchor2_up], dim=1)
            concatenated_lora[lora_up_key] = concatenated_up
        
        # Copy other parameters (like scale, etc.) from the first anchor
        for key, value in anchor1_lora_params.items():
            if key not in concatenated_lora:
                concatenated_lora[key] = value
        
        return concatenated_lora

    def get_new_lora(self, lora_path_list: list, 
                     gate_path_list: list, 
                     input_ids: torch.Tensor, 
                     labels: torch.Tensor, 
                     batch_size: int, 
                     topk: int, 
                     epoch: int, 
                     temperature: float, 
                     sample: bool=False, 
                     sample_topk: int=None,
                     sample_temperature: float=None,
                     sample_top_p: float=None,
                     shared_ratio: float=1.0,
                     save_path: str=None,
                     domix_bridge_path_list: list=None,
                     anchor_dir: str=None):

        # Check if we should use gate-first approach for DoMIX
        if hasattr(self, 'params') and self.params.use_domix:
            return self.get_new_lora_gate_first(
                lora_path_list, gate_path_list, input_ids, labels,
                batch_size, topk, epoch, temperature, sample, sample_topk,
                sample_temperature, sample_top_p, shared_ratio, save_path,
                domix_bridge_path_list, anchor_dir
            )
        
        # Original approach for non-DoMIX
        self.gate_layer_norm = nn.LayerNorm(
            self.params.dim, elementwise_affine=False
        )
        self.input_layer_norm = nn.LayerNorm(
            self.params.dim, elementwise_affine=False
        )
    
        # Memory-efficient: Don't pre-load all files, load on-demand
        lora_cache = {}  # Will be populated on-demand
        gate_cache = {}  # Will be populated on-demand
        domix_bridge_cache = {}  # Will be populated on-demand
        
        # Pre-load all LoRAs and gates if evolutionary refinement is enabled
        if hasattr(self, '_evolutionary_refinement_enabled') and self._evolutionary_refinement_enabled:
            print("Pre-loading all LoRAs and gates for evolutionary refinement...")
            
            # Pre-load all LoRAs
            for i, lora_path in enumerate(lora_path_list):
                if os.path.isfile(lora_path):
                    lora_cache[lora_path] = torch.load(lora_path, map_location='cpu')
            
            # Pre-load all gates
            for i, gate_path in enumerate(gate_path_list):
                if os.path.isfile(gate_path):
                    gate_cache[gate_path] = torch.load(gate_path, map_location='cpu')
            
            print(f"Pre-loaded {len(lora_cache)} LoRAs and {len(gate_cache)} gates")
        
        def load_lora_on_demand(lora_id):
            if lora_id not in lora_cache:
                lora_cache[lora_id] = torch.load(lora_id, map_location='cpu')
            return lora_cache[lora_id]

        def load_gate_on_demand(gate_id):
            if gate_id not in gate_cache:
                gate_cache[gate_id] = torch.load(gate_id, map_location='cpu')
            return gate_cache[gate_id]
        
        def load_domix_bridge_on_demand(domix_bridge_id):
            if domix_bridge_id not in domix_bridge_cache and os.path.exists(domix_bridge_id):
                    domix_bridge_cache[domix_bridge_id] = torch.load(domix_bridge_id, map_location='cpu')
            return domix_bridge_cache.get(domix_bridge_id, None)

        # For DoMIX: Load individual anchor LoRAs for dynamic concatenation
        individual_anchor_lora_cache = {}
        if hasattr(self, 'params') and self.params.use_domix and hasattr(self, 'anchor_combinations') and self.anchor_combinations is not None:
            # We need to load individual anchor LoRAs to construct combinations dynamically
            # This will be populated during the composition process
            pass

        name2module = {}
        lora_paths = lora_path_list
        gate_paths = gate_path_list
        domix_bridge_paths = domix_bridge_path_list if domix_bridge_path_list is not None else []

        # Handle DoMIX vs regular composition
        if hasattr(self, 'params') and self.params.use_domix and hasattr(self, 'anchor_combinations') and self.anchor_combinations is not None:
            # For DoMIX mode, convert individual gate file paths to combination directory paths
            combo_dirs = []
            for gate_path in gate_paths:
                combo_dir = os.path.dirname(gate_path)  # Get the combination directory
                combo_dirs.append(combo_dir)
            gate_paths = combo_dirs
            # DoMIX mode: dynamically construct concatenated LoRAs
            # Determine model type from the checkpoint directory or use default
            model_type = "llama"  # Default to llama
            if anchor_dir and "gemma" in anchor_dir.lower():
                model_type = "gemma"
            self._setup_domix_composition(name2module, load_gate_on_demand, load_lora_on_demand, load_domix_bridge_on_demand, gate_paths, lora_paths, domix_bridge_paths, anchor_dir, model_type)
        else:
            # Regular mode: use existing logic
            if not gate_paths:
                print(f"Error: No gate paths available for regular mode")
                return
            for module_name, params in load_gate_on_demand(gate_paths[0]).items():
                name = module_name.replace('.input_gate', '')
                name2module[name] = {
                    'gate': [],
                    'loras': [],
                }

                for i in range(len(gate_paths)):
                    lora_i = load_lora_on_demand(lora_paths[i])
                    gate_i = load_gate_on_demand(gate_paths[i])

                    gate_param = gate_i[module_name]
                    lora_param = {}

                    for n, m in lora_i.items():
                        if name in n:
                            lora_param[n] = m
                    
                    # Add DoMIX bridge matrix if available
                    if i < len(domix_bridge_paths) and domix_bridge_paths:
                        domix_bridge_i = load_domix_bridge_on_demand(domix_bridge_paths[i])
                        if domix_bridge_i is not None:
                            for n, m in domix_bridge_i.items():
                                if name in n:
                                    lora_param[n] = m
                    
                    name2module[name]['gate'].append(gate_param)
                    name2module[name]['loras'].append(lora_param)
                
            name2module[name]['gate'] = torch.stack(name2module[name]['gate'], dim=0)
            
            if shared_ratio !=0 :
                anchor_cnt = name2module[name]['gate'].size(0)
                selected_idx = random.sample(range(anchor_cnt), int(anchor_cnt * shared_ratio))
                name2module[name]['gate'] = name2module[name]['gate'][selected_idx]
                new_loras = []

                for j in selected_idx:
                    new_loras.append(name2module[name]['loras'][j])
                
                name2module[name]['loras'] = new_loras

                # print(name2module[name]['gate'].size())

        for n, m in self.named_modules():
            if isinstance(m, LoraInjectedLinear):
                m.name = n
                module_info = name2module.get(n)

                gate_info = None if module_info is None else module_info.get('gate')
                has_gate_info = False
                if gate_info is None:
                    has_gate_info = False
                elif isinstance(gate_info, (list, tuple)):
                    has_gate_info = len(gate_info) > 0
                elif torch.is_tensor(gate_info):
                    has_gate_info = gate_info.numel() > 0
                else:
                    # Any other truthy object (e.g., numpy array) treat as available
                    has_gate_info = True

                if module_info is None or not has_gate_info:
                    # No gate information for this module; disable selection logic
                    m.return_flag = False
                    m.corpus = None
                    continue

                m.return_flag = True

                # For DoMIX, use concatenated LoRAs instead of regular ones
                if (
                    hasattr(self, 'params')
                    and self.params.use_domix
                    and hasattr(self, 'anchor_combinations')
                    and self.anchor_combinations is not None
                ):
                    # Use concatenated LoRAs for DoMIX composition
                    if 'concatenated_loras' in module_info:
                        # Create a modified corpus with concatenated LoRAs and DoMIX bridge matrices
                        modified_corpus = module_info.copy()
                        modified_corpus['loras'] = modified_corpus['concatenated_loras']
                        
                        # Add DoMIX bridge matrices to the corpus
                        if 'domix_bridge' in modified_corpus:
                            # Merge DoMIX bridge matrices into the LoRA parameters
                            for i, lora_dict in enumerate(modified_corpus['loras']):
                                if i < len(modified_corpus['domix_bridge']):
                                    domix_bridge_dict = modified_corpus['domix_bridge'][i]
                                    # Add DoMIX bridge matrix parameters to the LoRA dict
                                    for key, value in domix_bridge_dict.items():
                                        lora_dict[key] = value
                        
                        m.corpus = modified_corpus
                    else:
                        m.corpus = module_info
                else:
                    m.corpus = module_info

                m.topk = topk
                m.temperature = temperature
                m.sample = sample
                m.sample_topk = sample_topk
                m.sample_temperature = sample_temperature
                m.sample_top_p = sample_top_p

        lora_param_list = []
        if save_path is not None:
            lora_record_dict = defaultdict(list)

        # Ensure anchor tracking is enabled if it was enabled before calling get_new_lora
        # This ensures tracking works in non-DoMIX mode
        if getattr(self, 'track_anchor_usage', False):
            # Re-enable tracking to ensure all modules have the flag set
            self.enable_anchor_tracking(user_id=getattr(self, 'current_user_id', None))
            # Set sample_id for each batch
            sample_id_base = 0

        start_time = time.time()
        for _ in range(epoch):
            N = input_ids.size(0)
            indices = torch.randperm(N)
            shuffled_input_ids = input_ids[indices]
            shuffled_labels = labels[indices]

            input_batches = shuffled_input_ids.split(batch_size, dim=0)
            label_batches = shuffled_labels.split(batch_size, dim=0)

            for i in range(len(input_batches)):
                input = input_batches[i]
                label = label_batches[i]

                # Set sample_id for tracking if tracking is enabled
                if getattr(self, 'track_anchor_usage', False):
                    sample_id = sample_id_base + i
                    for n, m in self.named_modules():
                        if isinstance(m, LoraInjectedLinear):
                            m.current_sample_id = sample_id

                for n, m in self.named_modules():
                    if isinstance(m, LoraInjectedLinear):
                        m.return_flag = True
                        m.label = label

                with torch.no_grad():
                    self.forward(input, label)
            
            # Update sample_id_base for next epoch
            if getattr(self, 'track_anchor_usage', False):
                sample_id_base += len(input_batches)
                
                for n, m in self.named_modules():
                    if isinstance(m, LoraInjectedLinear):
                        if save_path is not None:
                            lora_record_dict[m.name].append(m.record)

                lora_param_list.append(self.lora_state_dict())
        
        # print(len(lora_param_list))
        
        keys = lora_param_list[0].keys()
        final_dict = {}
        weights = [(1/len(lora_param_list)) for _ in range(len(lora_param_list))]
        
        for i in range(len(lora_param_list)):
            lora_state_dict = lora_param_list[i]

            if i==0:
                for key in keys:
                    lora_piece = lora_state_dict[key].to(next(iter(self.parameters())).device)
                    final_dict[key] = weights[i] * lora_piece
            else:
                for key in keys:
                    lora_piece = lora_state_dict[key].to(next(iter(self.parameters())).device)
                    final_dict[key] = final_dict[key] + weights[i] * lora_piece

        for key, data in final_dict.items():
                param = self.get_parameter(key)
                param.data = data
                # Clear the temporary tensor to free memory
                del data

        end_time = time.time()
        total_time = end_time - start_time
        
        # Clear GPU cache to prevent memory accumulation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if save_path is not None:
            # with open(os.path.join(save_path, ), 'w') as f:
            #     json.dump(lora_record_dict, f)

            torch.save(lora_record_dict, os.path.join(save_path, "ckpt.pt"))
        
        return total_time
        # def all_set():
        #     for n, m in self.named_modules():
        #         if len(n.split('.'))==4 and 'lora' in n and m.return_flag==True:
        #             return False
            
        #     return True
                    
        # while not all_set():
        #     input_batches = input_ids.split(batch_size, dim=0)
        #     label_batches = labels.split(batch_size, dim=0)

        #     weights_list = []

        #     for i in range(len(input_batches)):
        #         input = input_batches[i]
        #         label = label_batches[i]
                    
        #         for n, m in self.named_modules():
        #             if len(n.split('.'))==4 and 'lora' in n:
        #                 m.label = label

        #         try:
        #             with torch.no_grad():
        #                 self.forward(input, label)

        #         except EarlyReturnException as e:
        #             hidden_state = e.output['hidden_state'] # (batch_size, seq_len, dim)
        #             name = e.output['name']
        #             # print(name)
        #             target_module = name2module[name] # layers.30.attention.lora_wk

        #             hidden_state = self.input_layer_norm(hidden_state) # (batch_size, seq_len, dim)
        #             gate_state = self.gate_layer_norm(target_module['gate']).cuda() # (100, dim)

        #             scores = torch.matmul(hidden_state, gate_state.T)
        #             scores = scores * math.sqrt(1 / self.params.dim) # (batch_size, seq_len, 100)

        #             label_mask = label.gt(0)
        #             scores[~label_mask] = 0

        #             scores = torch.mean(scores, dim=-2) # (batch_size, 100)
        #             # weights = torch.softmax(scores, dim=-1) # (batch_size, 100)

        #             weights_list.append(scores) # (batch_size, 100)
            
        #     module = self.get_submodule(name)
        #     module.return_flag = False

        #     weights_all = torch.cat(weights_list, dim=0).mean(dim=0) # (100)
        #     weights_topk_value, weights_topk_idx = torch.topk(weights_all, k=topk)
        #     weights_sfm = torch.softmax(weights_topk_value, dim=0)
        #     print(weights_sfm)
        #     # print(weights_topk_idx)
        #     all_lora = target_module['loras']
        #     keys = all_lora[0].keys()
        #     final_state = {}

        #     for j in range(topk):
        #         lora = all_lora[weights_topk_idx[j]]
        #         if j == 0:
        #             for key in keys:
        #                 final_state[key] = weights_sfm[j] * lora[key].cuda()
        #         else:
        #             for key in keys:
        #                 final_state[key] = final_state[key] + weights_sfm[j] * lora[key].cuda()

        #     for key, data in final_state.items():
        #         param = self.get_parameter(key)
        #         param.data = data
            
    def get_new_lora_gate_first(self, lora_path_list: list, 
                               gate_path_list: list, 
                               input_ids: torch.Tensor, 
                               labels: torch.Tensor, 
                               batch_size: int, 
                               topk: int, 
                               epoch: int, 
                               temperature: float, 
                               sample: bool=False, 
                               sample_topk: int=None,
                               sample_temperature: float=None,
                               sample_top_p: float=None,
                               shared_ratio: float=1.0,
                               save_path: str=None,
                               domix_bridge_path_list: list=None,
                               anchor_dir: str=None):
        """
        Memory-efficient gate-first approach for DoMIX:
        1. Load only gates for anchor selection
        2. Run anchor selection using gates
        3. Clear gate memory
        4. Load only selected LoRAs and assemble DoMIX structure
        """
        
        print("=== Using Gate-First Memory-Efficient Approach ===")
        
        # PHASE 1: Load only gates for anchor selection
        print("Phase 1: Loading gates for anchor selection...")
        gate_cache = {}
        
        def load_gate_on_demand(gate_id):
            if gate_id not in gate_cache:
                gate_cache[gate_id] = torch.load(gate_id, map_location='cpu')
            return gate_cache[gate_id]
        
        # Load only gate vectors (much smaller memory footprint)
        # The corpus expects gates to be in the format: (num_anchors, dim)
        # We'll use the first module's gates as the representative gate vectors
        first_gate_data = load_gate_on_demand(gate_path_list[0])
        first_module_name = list(first_gate_data.keys())[0]  # Get first module name
        first_gate_param = first_gate_data[first_module_name]  # Get first gate parameter
        
        # Collect all gate vectors from all anchors
        all_gates = []
        for i in range(len(gate_path_list)):
            gate_i = load_gate_on_demand(gate_path_list[i])
            gate_param = gate_i[first_module_name]  # Use same module name
            all_gates.append(gate_param)
        
        # Store gates in model corpus with correct shape: (num_anchors, dim)
        gate_tensor = torch.stack(all_gates)
        self.corpus = {'gate': gate_tensor}
        
        # Set corpus and parameters for all LoRA modules so they can access the gates
        for module_name, module in self.named_modules():
            if isinstance(module, LoraInjectedLinear):
                module.corpus = {'gate': gate_tensor, 'loras': None}  # Initialize with None
                # Set necessary parameters for anchor selection
                module.topk = topk
                module.temperature = temperature
                if sample:
                    module.sample = sample
                    module.sample_topk = sample_topk
                    module.sample_temperature = sample_temperature
                    module.sample_top_p = sample_top_p
        
        gate_shape = self.corpus['gate'].shape if hasattr(self.corpus['gate'], 'shape') else f"list of {len(self.corpus['gate'])} items"
        print(f"Gates loaded. Shape: {gate_shape}")
        print(f"Memory usage: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        
        # Verify corpus is properly set
        if self.corpus is None or 'gate' not in self.corpus:
            raise RuntimeError("Failed to initialize corpus with gates")
        
        # PHASE 2: Run anchor selection using only gates
        print("Phase 2: Running anchor selection...")
        
        # Enable anchor tracking
        self.enable_anchor_tracking(user_id=getattr(self, 'current_user_id', None))
        self.clear_anchor_usage_log()
        
        # Run forward passes for anchor selection (using gates only)
        N = input_ids.size(0)
        indices = torch.randperm(N)
        shuffled_input_ids = input_ids[indices]
        shuffled_labels = labels[indices]
        
        input_batches = shuffled_input_ids.split(batch_size, dim=0)
        label_batches = shuffled_labels.split(batch_size, dim=0)
        
        for i in range(len(input_batches)):
            input = input_batches[i]
            label = label_batches[i]
            
            # Enable tracking for this batch
            for n, m in self.named_modules():
                if isinstance(m, LoraInjectedLinear):
                    m.return_flag = True
                    m.label = label
            
            # Forward pass using gates for anchor selection
            with torch.no_grad():
                self.forward(input, label)
            
            # Clear intermediate activations after each batch
            torch.cuda.empty_cache()
        
        # Get selected anchor indices
        anchor_usage_log = self.get_anchor_usage_log()
        selected_anchor_indices = self._extract_selected_anchors(anchor_usage_log, topk)
        
        print(f"Selected anchors: {selected_anchor_indices}")
        print(f"Memory after anchor selection: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        
        # PHASE 3: Clear gates and load only selected LoRAs
        print("Phase 3: Clearing gates and loading selected LoRAs...")
        
        # Clear gate memory from model and all LoRA modules
        del self.corpus['gate']
        for module_name, module in self.named_modules():
            if isinstance(module, LoraInjectedLinear) and hasattr(module, 'corpus'):
                # Keep corpus for potential evolutionary optimization
                if hasattr(module.corpus, 'gate'):
                    del module.corpus['gate']  # Only clear gate, keep loras
                # module.corpus = None  # Comment out to preserve corpus
        del gate_cache
        torch.cuda.empty_cache()
        
        print(f"Memory after clearing gates: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        
        # PHASE 2.5: Evolutionary Weight Refinement (if enabled)
        if hasattr(self, '_evolutionary_refinement_enabled') and self._evolutionary_refinement_enabled:
            print("Phase 2.5: Loading all LoRAs for evolutionary refinement...")
            
            # Load ALL LoRAs temporarily for evolutionary optimization
            all_lora_cache = {}
            for i, lora_path in enumerate(lora_path_list):
                if os.path.isfile(lora_path):
                    all_lora_cache[i] = torch.load(lora_path, map_location='cpu')
            
            # Set up LoRAs in corpus for evolutionary optimization
            for module_name, module in self.named_modules():
                if isinstance(module, LoraInjectedLinear) and hasattr(module, 'corpus'):
                    if module.corpus is not None:
                        module.corpus['loras'] = [all_lora_cache[i] for i in sorted(all_lora_cache.keys())]
                    else:
                        # Create corpus if it doesn't exist
                        module.corpus = {'loras': [all_lora_cache[i] for i in sorted(all_lora_cache.keys())]}
            
            print(f"Loaded {len(all_lora_cache)} LoRAs for evolutionary optimization")
            
            # Run evolutionary optimization here
            # (Will be handled by lora_composition.py after get_new_lora call)
        
        # Load only the selected LoRAs
        selected_lora_cache = {}
        for idx in selected_anchor_indices:
            if idx < len(lora_path_list):
                selected_lora_cache[idx] = torch.load(lora_path_list[idx], map_location='cpu')
        
        # Assemble DoMIX structure with only selected anchors
        self._assemble_selected_loras(selected_lora_cache, selected_anchor_indices)
        
        print(f"Memory after loading selected LoRAs: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        print("=== Gate-First Approach Complete ===")
        
        return self.lora_state_dict()

    def _extract_selected_anchors(self, anchor_usage_log, topk):
        """Extract top-k selected anchor indices from usage log"""
        if not anchor_usage_log:
            return list(range(min(topk, 10)))  # Fallback to first few anchors
        
        # Aggregate anchor usage across all modules
        anchor_scores = {}
        for log_entry in anchor_usage_log:
            if 'selected_anchors' in log_entry:
                selected_anchors = log_entry['selected_anchors']
                for anchor_idx in selected_anchors:
                    if anchor_idx not in anchor_scores:
                        anchor_scores[anchor_idx] = 0
                    anchor_scores[anchor_idx] += 1
        
        # Sort by usage and select top-k
        sorted_anchors = sorted(anchor_scores.items(), key=lambda x: x[1], reverse=True)
        selected_indices = [idx for idx, _ in sorted_anchors[:topk]]
        
        return selected_indices

    def _assemble_selected_loras(self, selected_lora_cache, selected_anchor_indices):
        """Assemble DoMIX structure with only selected anchors"""
        if not selected_lora_cache:
            return
        
        # Create a minimal DoMIX structure with only selected anchors
        num_selected = len(selected_anchor_indices)
        
        # Update model parameters to use only selected anchors
        for module_name, module in self.named_modules():
            if isinstance(module, LoraInjectedLinear) and hasattr(module, 'use_domix') and module.use_domix:
                # Update the module to use only selected anchors
                module.num_anchor_combinations = num_selected
                
                # Clear existing DoMIX parameters
                if hasattr(module, 'lora_As_stacked'):
                    del module.lora_As_stacked
                if hasattr(module, 'lora_Bs_stacked'):
                    del module.lora_Bs_stacked
                if hasattr(module, 'lora_As_cat'):
                    del module.lora_As_cat
                if hasattr(module, 'lora_Bs_cat'):
                    del module.lora_Bs_cat
                if hasattr(module, 'domix_bridge_matrix'):
                    del module.domix_bridge_matrix
                
                # Reinitialize with selected anchors only
                module._initialize_domix_parameters(num_selected)
                
                # Load selected LoRA parameters
                for i, anchor_idx in enumerate(selected_anchor_indices):
                    if anchor_idx in selected_lora_cache:
                        lora_data = selected_lora_cache[anchor_idx]
                        # Update the module's DoMIX parameters with selected LoRA
                        module._update_domix_with_selected_lora(lora_data, i)
        
        # Clear the selected LoRA cache
        del selected_lora_cache
        torch.cuda.empty_cache()

    def _initialize_domix_parameters(self, num_anchors):
        """Initialize DoMIX parameters for a specific number of anchors"""
        if not hasattr(self, 'lora_r') or not hasattr(self, 'in_features') or not hasattr(self, 'out_features'):
            return
        
        lora_r = self.lora_r
        in_features = self.in_features
        out_features = self.out_features
        
        # Create stacked parameters for selected anchors only
        self.lora_As_stacked = nn.Parameter(torch.zeros(num_anchors, lora_r, in_features, dtype=self.lora_up.weight.dtype))
        self.lora_Bs_stacked = nn.Parameter(torch.zeros(num_anchors, out_features, lora_r, dtype=self.lora_up.weight.dtype))
        self.lora_As_stacked.requires_grad = False
        self.lora_Bs_stacked.requires_grad = False
        
        # Create concatenated parameters
        self.lora_As_cat = nn.Parameter(torch.zeros((num_anchors + 1) * lora_r, in_features, dtype=self.lora_up.weight.dtype))
        self.lora_Bs_cat = nn.Parameter(torch.zeros(out_features, (num_anchors + 1) * lora_r, dtype=self.lora_up.weight.dtype))
        self.lora_As_cat.requires_grad = False
        self.lora_Bs_cat.requires_grad = True
        
        # Create bridge matrix
        total_r = (num_anchors + 1) * lora_r
        self.domix_bridge_matrix = nn.Parameter(torch.zeros(total_r, total_r, dtype=self.lora_up.weight.dtype))
        
        # Initialize bridge matrix with small values
        nn.init.xavier_uniform_(self.domix_bridge_matrix)
        self.domix_bridge_matrix.data *= 0.1
        self.domix_bridge_matrix.requires_grad = True

    def _update_domix_with_selected_lora(self, lora_data, slot_index):
        """Update DoMIX parameters with a selected LoRA"""
        if not hasattr(self, 'lora_As_stacked') or not hasattr(self, 'lora_Bs_stacked'):
            return
        
        # Find the LoRA parameters in the data
        for key, value in lora_data.items():
            if 'lora_down' in key and hasattr(self, 'lora_As_stacked'):
                # Update stacked A parameters
                if slot_index < self.lora_As_stacked.size(0):
                    self.lora_As_stacked.data[slot_index] = value.to(self.lora_As_stacked.device)
            elif 'lora_up' in key and hasattr(self, 'lora_Bs_stacked'):
                # Update stacked B parameters
                if slot_index < self.lora_Bs_stacked.size(0):
                    self.lora_Bs_stacked.data[slot_index] = value.to(self.lora_Bs_stacked.device)



        