"""Merge a LoRA adapter into the base model and save a full model that vLLM can load.

    python src/merge_lora.py --adapter outputs/lora/qwen4b_r16/adapter --out outputs/lora/qwen4b_r16/merged

Then read charts with it exactly like the base model:
    python src/run_reader.py --reader qwen --model outputs/lora/qwen4b_r16/merged ...
"""

import argparse  # Allows us to provide input arguments when running the script.

import torch  # PyTorch library used to load and handle the model.
from transformers import AutoModelForImageTextToText, AutoProcessor  # Loads the vision-language model and its processor.


def main():
    # Creates an argument parser to receive settings from the command line.
    ap = argparse.ArgumentParser()

    # Specifies the original pretrained model.
    # This must be the same base model used when training the LoRA adapter.
    ap.add_argument("--base", default="Qwen/Qwen3-VL-4B-Instruct")

    # Specifies the directory containing the trained LoRA adapter.
    # required=True means this argument must be provided.
    ap.add_argument("--adapter", required=True)

    # Specifies where the final merged model will be saved.
    ap.add_argument("--out", required=True)

    # Reads all arguments provided by the user.
    args = ap.parse_args()

    # Imports PeftModel, which allows us to load and work with LoRA adapters.
    from peft import PeftModel

    # Loads the original pretrained model.
    # dtype=torch.bfloat16 loads the model using BF16 precision to reduce memory usage.
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16)

    # Loads the trained LoRA adapter into the original model.
    # merge_and_unload() combines the LoRA updates with the original model weights.
    # After merging, the model no longer needs a separate LoRA adapter.
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()

    # Saves the complete merged model to the output directory.
    # safe_serialization=True saves weights in the safer Safetensors format.
    model.save_pretrained(args.out, safe_serialization=True)

    # Saves the processor and tokenizer files from the original model.
    # These are needed to prepare images and text when using the merged model.
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.out)

    # Prints a confirmation message showing where the merged model was saved.
    print(f"merged model saved to {args.out}")


# Checks whether the script is being executed directly.
if __name__ == "__main__":

    # Starts the model merging process.
    main()
