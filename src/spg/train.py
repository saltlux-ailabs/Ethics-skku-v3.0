import os
import random
import numpy as np
import argparse
from pathlib import Path

import torch
import yaml
from peft import AutoPeftModelForCausalLM, LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

from data import load_dpo_dataset, load_sft_dataset


def seed_everything(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    torch.use_deterministic_algorithms(True, warn_only=True)

    set_seed(seed)
    

def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config")
    config_args, _ = config_parser.parse_known_args()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML configuration file.")
    parser.add_argument("--mode", choices=["fast", "expert"])
    parser.add_argument("--train-file")
    parser.add_argument("--eval-file")
    parser.add_argument("--output-dir")
    parser.add_argument("--model-name", default="Qwen/Qwen3-1.7B")
    parser.add_argument(
        "--output-field",
        default="output",
        help="Candidate-response field used in expert mode.",
    )
    parser.add_argument(
        "--apply-chat-template",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)

    parser.add_argument("--stage", choices=["sft", "dpo"], default=None)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--loss-type", default="sigmoid")
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint")

    parser.add_argument(
        "--use-lora", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--run-name", default=None)

    if config_args.config:
        config_path = Path(config_args.config)
        if not config_path.is_file():
            parser.error(f"Config file not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        if not isinstance(config, dict):
            parser.error("The YAML config must contain a mapping at its top level.")

        valid_keys = {action.dest for action in parser._actions}
        unknown_keys = sorted(set(config) - valid_keys)
        if unknown_keys:
            parser.error(f"Unknown YAML option(s): {', '.join(unknown_keys)}")
        parser.set_defaults(**config)

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    missing = [
        name
        for name in ("mode", "train_file", "output_dir", "stage")
        if not getattr(args, name)
    ]
    if missing:
        options = ", ".join("--" + name.replace("_", "-") for name in missing)
        raise ValueError(f"Missing required option(s): {options}")
    if args.bf16 and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support bf16; run with --no-bf16.")


def main() -> None:
    args = parse_args()
    validate_args(args)
    seed_everything(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dataset_loader = (
        load_sft_dataset
        if args.stage == "sft"
        else load_dpo_dataset
    )
    
    train_dataset = dataset_loader(
        args.train_file,
        args.mode,
        tokenizer,
        apply_chat_template=args.apply_chat_template,
        output_field=args.output_field,
        max_samples=args.max_train_samples,
    )
    
    eval_dataset = None
    if args.eval_file:
        eval_dataset = dataset_loader(
            args.eval_file,
            args.mode,
            tokenizer,
            apply_chat_template=args.apply_chat_template,
            output_field=args.output_field,
            max_samples=args.max_eval_samples,
        )

    dtype = torch.bfloat16 if args.bf16 else torch.float32
    
    model_path = Path(args.model_name)
    is_adapter_model = (
        model_path.is_dir()
        and (model_path / "adapter_config.json").is_file()
    )
    
    if is_adapter_model:
        model = AutoPeftModelForCausalLM.from_pretrained(
            args.model_name,
            is_trainable=True,
            torch_dtype=dtype,
        )
        
        peft_config = None
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            torch_dtype=dtype,
        )
        
        peft_config = None
        if args.use_lora:
            peft_config = LoraConfig(
                task_type="CAUSAL_LM",
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                target_modules="all-linear",
            )

    model.config.use_cache = not args.gradient_checkpointing

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    common_training_args = {
        "output_dir": str(output_dir),
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": (args.per_device_train_batch_size),
        "per_device_eval_batch_size": (args.per_device_eval_batch_size),
        "gradient_accumulation_steps": (args.gradient_accumulation_steps),
        "max_length": args.max_length,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": (args.eval_steps if eval_dataset is not None else None),
        "eval_strategy": ("steps" if eval_dataset is not None else "no"),
        "save_strategy": "steps",
        "save_total_limit": args.save_total_limit,
        "gradient_checkpointing": (args.gradient_checkpointing),
        "bf16": args.bf16,
        "fp16": False,
        "seed": args.seed,
        "report_to": args.report_to,
        "run_name": args.run_name,
        "remove_unused_columns": False,
    }
    
    if args.stage == "dpo":
        training_args = DPOConfig(
            **common_training_args,
            beta=args.beta,
            loss_type=args.loss_type,
        )
    elif args.stage == "sft":
        training_args = SFTConfig(
            **common_training_args,
            completion_only_loss=True,
            packing=False,
        )    
        
    if args.stage == "dpo":
        trainer = DPOTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
    else:
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )

    
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))


if __name__ == "__main__":
    main()
