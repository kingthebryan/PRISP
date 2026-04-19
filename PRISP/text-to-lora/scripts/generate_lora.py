import argparse
import sys
import os
import time
import random
import string

# Add src directory to Python path to find hyper_llm_modulator
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
src_path = os.path.join(project_root, "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

import torch
import yaml
from peft import get_peft_config, load_peft_weights, PeftConfig

# Optional Weights & Biases logging
try:
    import wandb  # type: ignore
    WANDB_AVAILABLE = True
except Exception:
    WANDB_AVAILABLE = False

from hyper_llm_modulator.utils import (
    get_layers,
    embed_texts,
)
from hyper_llm_modulator.hyper_modulator import (
    HyperModulator,
    load_hypermod_checkpoint,
    save_lora,
)
from hyper_llm_modulator.utils.model_loading import get_emb_model_and_fns


def add_full_stop(s):
    s = s.strip()
    # check if s ends with . or .*
    if s[-1].isalpha():
        s += "."
    return s


def load_hypermod(hypermod_dir, device):
    checkpoint_path = f"{hypermod_dir}/hypermod.pt"
    (
        args,
        hypermod,
        model,
        tokenizer,
        emb_model,
        emb_tokenizer,
        task_desc_format_fn,
        pooling_fn,
    ) = load_hypermod_checkpoint(checkpoint_path, device)
    return (
        args,
        hypermod,
        model,
        tokenizer,
        emb_model,
        emb_tokenizer,
        task_desc_format_fn,
        pooling_fn,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate LoRA from task description")
    parser.add_argument("hypermod_dir", type=str, help="Path to hypermod checkpoint directory")
    parser.add_argument("task_desc", type=str, help="Task description text")
    parser.add_argument("--output_folder", type=str, default=None,
                        help="Custom folder name for output LoRA (default: auto-generated timestamp_uuid)")

    # wandb parameters (logging only; does not change output folder behavior)
    parser.add_argument("--use_wandb", default=False, action=argparse.BooleanOptionalAction,
                        help="Enable Weights & Biases logging (default: False)")
    parser.add_argument("--wandb_project", type=str, default="text-to-lora", help="wandb project name")
    parser.add_argument("--wandb_entity", type=str, default=None, help="wandb entity (team)")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="wandb run name")
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default=os.environ.get("WANDB_MODE", "online"),
        choices=["online", "offline", "disabled"],
        help="wandb mode (default: online if WANDB_MODE env var not set)",
    )
    
    args = parser.parse_args()
    
    hypermod_dir = args.hypermod_dir
    task_desc = args.task_desc.strip("\"' ")

    print(f"\nGenerating LoRA for description:\n\n{task_desc}")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Initialize wandb (optional)
    wandb_available = WANDB_AVAILABLE and args.use_wandb and args.wandb_mode != "disabled"
    run = None
    if wandb_available:
        try:
            run_name = args.wandb_run_name or f"generate_lora_{time.strftime('%Y%m%d_%H%M%S', time.localtime())}"
            run = wandb.init(
                entity=os.environ.get("WANDB_ENTITY", args.wandb_entity),
                project=os.environ.get("WANDB_PROJECT", args.wandb_project),
                name=run_name,
                mode=args.wandb_mode,
                config={
                    "hypermod_dir": hypermod_dir,
                    "task_desc": task_desc,
                    "output_folder_arg": args.output_folder,
                    "device": str(device),
                },
            )
            wandb.log({"generate/status": "started"})
        except Exception as e:
            print(f"[W&B] init failed: {e}")
            print("→ Continuing without W&B logging")
            wandb_available = False
            run = None

    # load metadata
    model_args = argparse.Namespace(**yaml.safe_load(open(f"{hypermod_dir}/args.yaml", "r")))
    peft_config = get_peft_config(
        PeftConfig.from_json_file(f"{hypermod_dir}/adapter_config.json")
    )
    
    # Determine output folder name
    if args.output_folder:
        output_folder = args.output_folder.strip()
    else:
        curtime = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        uuid = "".join(
            [random.choice(string.ascii_letters + string.digits) for _ in range(8)]
        )
        output_folder = f"{curtime}_{uuid}"
    
    (
        model_args,
        hypermod,
        model,
        tokenizer,
        emb_model,
        emb_tokenizer,
        task_desc_format_fn,
        pooling_fn,
    ) = load_hypermod(hypermod_dir, device)
    layer_indices = range(len(get_layers(model)))
    layer_indices = torch.tensor(layer_indices, dtype=torch.long, device=device)
    emb_size = emb_model.config.hidden_size

    # generate loras
    gen_start = time.time()
    task_emb = embed_texts(
        [task_desc], emb_model, emb_tokenizer, task_desc_format_fn, pooling_fn, device
    )
    encoder_out = hypermod.task_encoder(task_emb)
    encoded_task_emb = encoder_out["encoded_task_emb"].detach()
    lora_sd = hypermod.gen_lora(layer_indices, encoded_task_emb)
    print(f"gen_lora:time: {time.time() - gen_start}")
    lora_dir = f"{hypermod_dir}/extras/user_generated/{output_folder}/"
    save_lora(lora_sd, peft_config, lora_dir)
    with open(f"{lora_dir}/task_desc.txt", "w") as f:
        f.write(task_desc)
    print(f"Saved lora to {lora_dir}")

    if wandb_available:
        try:
            wandb.log({
                "generate/status": "completed",
                "generate/lora_dir": lora_dir,
                "generate/output_folder": output_folder,
                "generate/runtime_seconds": time.time() - gen_start,
            })
        except Exception:
            pass
        finally:
            try:
                wandb.finish()
            except Exception:
                pass
