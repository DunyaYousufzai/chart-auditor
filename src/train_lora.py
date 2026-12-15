"""LoRA fine-tune of Qwen3-VL on chart -> table.

The model sees a chart and READ_PROMPT and learns to write the chart's true table
in the " | " format (tables.to_pipe). Only the answer tokens count in the loss.
LoRA goes on the language model's linear layers; the vision encoder stays frozen.

    python src/train_lora.py \
        --train data/synthetic_v2/train/manifest.jsonl data/chartqa_pairs/train/manifest.jsonl \
        --val   data/synthetic_v2/val/manifest.jsonl   data/chartqa_pairs/val/manifest.jsonl \
        --out outputs/lora/qwen4b_r16

Saves: adapter/ (best val loss), adapter_last/, log.jsonl, config.json.
Then: python src/merge_lora.py --adapter outputs/lora/qwen4b_r16/adapter --out ...
"""

import argparse  # Allows us to pass configuration arguments to the Python script from the command line.
import json  # Used to read and write JSON files, such as dataset manifests and training configurations.
import math  # Provides mathematical functions such as ceil() and cos(), used in training calculations.
import random  # Used to shuffle the dataset and randomly change the training example order.
import time  # Used to measure training time and calculate training speed and estimated remaining time.
from pathlib import Path  # Provides an easy way to work with file and directory paths.

import torch  # Main PyTorch library used for loading models, tensors, loss calculation and training.
from PIL import Image  # Used to open, resize and process images.
from transformers import AutoModelForImageTextToText, AutoProcessor  # Loads a pretrained vision-language model and its corresponding processor.

from readers.prompts import READ_PROMPT  # Imports the instruction that tells the model what information to extract from an image.
from tables import from_csv, to_pipe  # Imports functions to convert CSV table data into the pipe-separated text format used as the target output.

# Defines which internal model layers will receive LoRA adapters during fine-tuning.
# q_proj, k_proj, v_proj and o_proj are attention projection layers.
# gate_proj, up_proj and down_proj are feed-forward network layers.
# The regular expression selects these layers inside the language_model.
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def load_examples(manifests, limit=None, seed=0):
    """Loads examples as (image_path, target_text, source) tuples from one or more manifests."""

    # Creates an empty list that will contain all loaded training or validation examples.
    out = []

    # Loops through every manifest file provided.
    # A manifest is a JSONL file containing information about images and their corresponding tables.
    for m in manifests:

        # Converts the manifest path into a Path object for easier file handling.
        m = Path(m)

        # Finds the root dataset directory.
        # parent moves one directory up, and parent.parent moves two directories up.
        root = m.parent.parent

        # Opens the manifest and reads each line as a separate JSON record.
        recs = [json.loads(l) for l in m.open()]

        # Randomly shuffles the records using the provided seed.
        # Using the same seed makes the shuffle reproducible.
        random.Random(seed).shuffle(recs)

        # If a limit is provided, keeps only the first specified number of records.
        # This is useful for testing or restricting dataset size.
        if limit:
            recs = recs[:limit]

        # Loops through each record in the manifest.
        for r in recs:

            # Reads the CSV table associated with the image.
            # from_csv converts the CSV content into a table structure.
            # to_pipe converts that structure into pipe-separated text.
            # This text becomes the expected answer that the model must learn to generate.
            target = to_pipe(from_csv((root / r["table"]).read_text()))

            # Adds one example to the output list.
            # Each example contains:
            # 1. Image file path.
            # 2. Expected table text.
            # 3. Dataset source name (used to track validation performance by source).
            out.append((str(root / r["image"]), target, r.get("source", m.parent.parent.name)))

    # Returns all loaded examples.
    return out


def open_image(path, max_side):
    # Opens the image using PIL and converts it to RGB.
    # RGB ensures that every image has three color channels.
    img = Image.open(path).convert("RGB")

    # Checks whether image resizing is enabled and whether the longest image dimension exceeds max_side.
    if max_side and max(img.size) > max_side:

        # Resizes the image so that its longest dimension is at most max_side.
        # The original aspect ratio is preserved.
        # This reduces GPU memory usage and computational cost.
        img.thumbnail((max_side, max_side))

    # Returns the opened and optionally resized image.
    return img


class Collator:
    """Builds input_ids and labels for a batch.
    Labels are -100 on the prompt, image and padding."""

    def __init__(self, processor, max_side):
        # Stores the processor, which handles image processing and text tokenization.
        self.p = processor

        # Stores the maximum allowed image dimension.
        self.max_side = max_side

        # Sets padding to the right side of sequences.
        # This ensures shorter sequences are padded after their actual content.
        self.p.tokenizer.padding_side = "right"

    def _messages(self, img, answer=None):
        # Creates the conversation structure expected by the vision-language model.
        # The user message contains both the image and the extraction instruction.
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": READ_PROMPT}]}]

        # If an expected answer is provided, adds it as an assistant response.
        # During training, this is the target table the model should learn to generate.
        if answer is not None:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})

        # Returns the complete conversation.
        return msgs

    def __call__(self, batch):
        # Opens and preprocesses every image in the current batch.
        # batch contains tuples of (image_path, target_text, source).
        imgs = [open_image(path, self.max_side) for path, _, _ in batch]

        # Builds complete conversations containing the image, prompt and expected answer.
        # zip connects each image with its corresponding target text.
        full = [self._messages(img, target) for img, (_, target, _) in zip(imgs, batch)]

        # Converts the conversations into model-ready tensors.
        # tokenize=True converts text into token IDs.
        # return_dict=True returns the result as a dictionary.
        # return_tensors="pt" returns PyTorch tensors.
        # padding=True makes sequences in the batch have equal lengths.
        enc = self.p.apply_chat_template(full, tokenize=True, return_dict=True,
                                         return_tensors="pt", padding=True)

        # Creates a copy of the input token IDs.
        # These copied IDs will become the labels used to calculate training loss.
        labels = enc["input_ids"].clone()

        # Sets padding positions to -100.
        # PyTorch's language-model loss ignores labels with the value -100.
        # Therefore, padding tokens do not contribute to the loss.
        labels[enc["attention_mask"] == 0] = -100

        # Processes each image separately to identify the prompt length.
        for i, img in enumerate(imgs):

            # Creates the user-only conversation without the expected assistant answer.
            # add_generation_prompt=True adds the assistant generation prefix.
            # This allows us to identify exactly where the answer should begin.
            prompt = self.p.apply_chat_template([self._messages(img)], tokenize=True, return_dict=True,
                                                add_generation_prompt=True, return_tensors="pt")

            # Masks all prompt and image positions with -100.
            # This ensures the model is trained to predict only the assistant's answer,
            # rather than learning to reproduce the user prompt or image tokens.
            labels[i, :prompt["input_ids"].shape[1]] = -100

        # Adds the labels to the encoded batch.
        enc["labels"] = labels

        # Returns input tensors and labels ready for model training.
        return enc


@torch.no_grad()
def val_loss(model, collate, examples, batch_size, device):
    # Disables gradient calculation during validation.
    # This saves GPU memory and avoids unnecessary gradient computations.

    # Switches the model into evaluation mode.
    # Certain layers, such as dropout, behave differently during evaluation.
    model.eval()

    # total stores the sum of validation losses weighted by batch size.
    # n stores the total number of evaluated examples.
    total, n = 0.0, 0

    # Creates a dictionary to store validation losses grouped by dataset source.
    by_source = {}

    # Iterates over the validation examples in batches.
    # range(0, len(examples), batch_size) moves through the dataset using batch_size increments.
    for i in range(0, len(examples), batch_size):

        # Selects the current validation batch.
        chunk = examples[i:i + batch_size]

        # Converts the batch into model inputs using the collator.
        # .to(device) moves each tensor to the selected device (GPU).
        enc = {k: v.to(device) for k, v in collate(chunk).items()}

        # Runs the model and retrieves its loss.
        # model(**enc) passes the dictionary entries as model arguments.
        # .loss returns the average loss for the current batch.
        # .item() converts the tensor into a normal Python number.
        loss = model(**enc).loss.item()

        # Multiplies the batch loss by the number of examples.
        # This allows us to calculate a correctly weighted average later.
        total += loss * len(chunk)

        # Updates the total number of evaluated examples.
        n += len(chunk)

        # Records the batch loss for each source represented in the batch.
        for _, _, src in chunk:
            by_source.setdefault(src, []).append(loss)

    # Switches the model back into training mode after validation.
    model.train()

    # Returns the overall average validation loss and the average loss per source.
    # max(1, n) prevents division by zero if the validation dataset is empty.
    return total / max(1, n), {s: sum(v) / len(v) for s, v in by_source.items()}


def main():
    # Creates an argument parser.
    # This allows users to configure training without modifying the Python code.
    ap = argparse.ArgumentParser()

    # Specifies which pretrained vision-language model to load.
    # The default is Qwen3-VL with 4 billion parameters.
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")

    # Specifies one or more training manifest files.
    # nargs="+" means at least one training manifest must be provided.
    # required=True means the argument cannot be omitted.
    ap.add_argument("--train", nargs="+", required=True)

    # Specifies one or more validation manifest files.
    # Validation data is used to measure model performance during training.
    ap.add_argument("--val", nargs="+", required=True)

    # Limits the number of examples loaded from each training manifest.
    # None means that all available examples are used.
    ap.add_argument("--limit-train", type=int, default=None, help="max examples per train manifest")

    # Limits the number of examples loaded from each validation manifest.
    # The default is 100 examples per manifest.
    ap.add_argument("--limit-val", type=int, default=100, help="max examples per val manifest")

    # Specifies the directory where training outputs, logs and adapters will be saved.
    ap.add_argument("--out", required=True)

    # Specifies the number of training epochs.
    # One epoch means one complete pass through the training dataset.
    ap.add_argument("--epochs", type=float, default=2)

    # Optionally limits the total number of optimizer updates.
    # Useful for quick tests without running the complete training process.
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps (smoke test)")

    # Learning rate controls how much the model parameters are updated during training.
    ap.add_argument("--lr", type=float, default=1e-4)

    # Number of examples processed together in one forward/backward pass.
    ap.add_argument("--batch", type=int, default=4)

    # Number of mini-batches accumulated before performing one optimizer update.
    # Effective batch size = batch size multiplied by gradient accumulation steps.
    ap.add_argument("--grad-accum", type=int, default=4)

    # LoRA rank: controls the size/capacity of the low-rank adapter matrices.
    # Higher rank generally provides more adaptation capacity but uses more memory.
    ap.add_argument("--r", type=int, default=16)

    # LoRA alpha: scaling parameter that controls the strength of the LoRA update.
    ap.add_argument("--alpha", type=int, default=32)

    # LoRA dropout: randomly drops a proportion of adapter activations during training.
    # Helps reduce overfitting. A value of 0.05 means 5% dropout.
    ap.add_argument("--dropout", type=float, default=0.05)

    # Maximum allowed image dimension.
    # Images are resized so their longest side does not exceed this value.
    ap.add_argument("--max-side", type=int, default=1024, help="resize charts so the longest side is at most this")

    # Determines how frequently validation loss is calculated.
    # For example, 200 means validation runs every 200 optimizer steps.
    ap.add_argument("--eval-every", type=int, default=200, help="optimizer steps between val loss checks")

    # Random seed used to make random operations reproducible.
    ap.add_argument("--seed", type=int, default=0)

    # Reads the command-line arguments and stores their values in args.
    args = ap.parse_args()

    # Imports LoRA configuration and the function that adds LoRA adapters to the model.
    # PEFT stands for Parameter-Efficient Fine-Tuning.
    from peft import LoraConfig, get_peft_model

    # Sets the PyTorch random seed to make model-related random operations reproducible.
    torch.manual_seed(args.seed)

    # Sets the Python random seed to make dataset shuffling reproducible.
    random.seed(args.seed)

    # Converts the output directory argument into a Path object.
    out = Path(args.out)

    # Creates the output directory if it does not already exist.
    # parents=True also creates missing parent directories.
    # exist_ok=True prevents an error if the directory already exists.
    out.mkdir(parents=True, exist_ok=True)

    # Saves all command-line arguments into config.json.
    # vars(args) converts the argument namespace into a dictionary.
    # indent=2 makes the JSON file easier to read.
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    # Opens the training log file in append mode.
    # Each training or validation event will be stored as a JSON line.
    log = (out / "log.jsonl").open("a")

    # Selects CUDA as the computation device.
    # This means the model and tensors will be processed on an NVIDIA GPU.
    device = "cuda"

    # Loads the training examples from the specified training manifests.
    # args.limit_train controls the maximum examples per manifest.
    # args.seed controls the reproducible shuffling inside each manifest.
    train = load_examples(args.train, args.limit_train, args.seed)

    # Loads the validation examples using the same loading procedure.
    val = load_examples(args.val, args.limit_val, args.seed)

    # Shuffles the complete training dataset to randomize the training order.
    random.shuffle(train)

    # Prints the number of training and validation examples.
    # flush=True forces the output to appear immediately in the terminal.
    print(f"train {len(train)} examples, val {len(val)}", flush=True)

    # Loads the processor associated with the selected pretrained model.
    # The processor handles text tokenization and image preprocessing.
    processor = AutoProcessor.from_pretrained(args.model)

    # Loads the pretrained vision-language model.
    # dtype=torch.bfloat16 uses BF16 precision to reduce GPU memory usage.
    # attn_implementation="sdpa" uses PyTorch scaled dot-product attention.
    # .to(device) moves the model to the GPU.
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16,
                                                        attn_implementation="sdpa").to(device)

    # Enables gradient checkpointing.
    # This saves GPU memory by recomputing some intermediate activations during backward propagation.
    # use_reentrant=False selects the non-reentrant checkpointing implementation.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Enables gradients for model inputs.
    # This is useful when training with gradient checkpointing and PEFT adapters.
    model.enable_input_require_grads()

    # Disables the model's key/value cache.
    # The cache is useful for text generation but is generally unnecessary during training.
    # Disabling it also avoids incompatibility with gradient checkpointing.
    model.config.use_cache = False

    # Adds LoRA adapters to the selected model layers.
    # LoraConfig defines the adapter configuration:
    # r=args.r: rank of the low-rank matrices.
    # lora_alpha=args.alpha: scaling factor for LoRA updates.
    # lora_dropout=args.dropout: dropout applied to adapter layers.
    # target_modules=LORA_TARGETS: specifies which layers receive adapters.
    # task_type="CAUSAL_LM": identifies the task as causal language modeling.
    #
    # get_peft_model wraps the original model with the LoRA adapters.
    # This allows us to fine-tune a small number of parameters instead of the entire model.
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))

    # Prints how many parameters are trainable and how many total parameters the model contains.
    # This helps verify that LoRA is training only a small portion of the model.
    model.print_trainable_parameters()

    # Creates the collator that converts raw image/table examples into model-ready batches.
    collate = Collator(processor, args.max_side)

    # Sanity check: verifies that the loss is calculated only on the expected assistant answer.
    check = collate(train[:1])

    # Extracts the labels that are not equal to -100.
    # These are the tokens that actually contribute to the training loss.
    kept = check["labels"][0][check["labels"][0] != -100]

    # Decodes the remaining labels into readable text.
    # This helps verify that the model is learning to generate the target table,
    # rather than the image or the input prompt.
    print("loss is computed on:", repr(processor.tokenizer.decode(kept)[:300]), flush=True)

    # Prints the sequence length after tokenization and padding.
    # This helps monitor memory usage and identify unusually long inputs.
    print("sequence length:", check["input_ids"].shape[1], flush=True)

    # Calculates the number of optimizer updates needed for one epoch.
    # len(train) / (batch size * gradient accumulation steps) gives the number of updates.
    # math.ceil rounds up to ensure the remaining examples are included.
    steps_per_epoch = math.ceil(len(train) / (args.batch * args.grad_accum))

    # Determines the total number of optimizer updates.
    # If max_steps is provided, it overrides the number calculated from epochs.
    total_steps = args.max_steps or math.ceil(steps_per_epoch * args.epochs)

    # Sets the warmup period to 3% of the total training steps.
    # max(1, ...) ensures there is at least one warmup step.
    warmup = max(1, int(0.03 * total_steps))

    # Creates the AdamW optimizer.
    # Only parameters with requires_grad=True are included, which normally means LoRA parameters.
    # lr=args.lr sets the learning rate.
    # weight_decay=0.0 disables weight decay regularization.
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    # Defines a learning-rate scheduling function.
    # It first increases the learning rate during warmup, then gradually decreases it using cosine decay.
    def lr_at(step):  # Linear warmup followed by cosine decay to 10% of the initial learning rate.

        # During warmup, gradually increases the learning rate from a small value to args.lr.
        if step < warmup:
            return args.lr * (step + 1) / warmup

        # Calculates training progress after the warmup period.
        # prog=0 means the end of warmup.
        # prog=1 means the end of training.
        prog = (step - warmup) / max(1, total_steps - warmup)

        # Applies cosine decay.
        # The learning rate decreases smoothly from 100% to 10% of args.lr.
        # The 0.1 ensures the learning rate never falls below 10% of its initial value.
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    # Calculates validation loss before training starts.
    # This provides a baseline for comparing model performance after fine-tuning.
    v0, v0_src = val_loss(model, collate, val, args.batch, device)

    # Prints the initial validation loss and the loss grouped by dataset source.
    print(f"step 0  val_loss {v0:.4f}  {v0_src}", flush=True)

    # Saves the initial validation result to the JSONL log file.
    log.write(json.dumps({"step": 0, "val_loss": v0, "val_by_source": v0_src}) + "\n")

    # Stores the initial validation loss as the best loss so far.
    # Future model checkpoints will be saved when validation loss improves.
    best = v0

    # Switches the model into training mode.
    model.train()

    # Initializes training variables:
    # step: number of completed optimizer updates.
    # micro: number of processed mini-batches.
    # t0: starting time of training.
    # running: stores recent training losses for logging.
    step, micro, t0, running = 0, 0, time.time(), []

    # Creates a list containing the indices of all training examples.
    # These indices will be shuffled to change the training order.
    order = list(range(len(train)))

    # Continues training until the total number of optimizer updates is reached.
    while step < total_steps:

        # Randomly shuffles the training indices before each pass through the dataset.
        random.shuffle(order)

        # Divides the shuffled training indices into mini-batches.
        for i in range(0, len(order), args.batch):

            # Selects the current mini-batch of training examples.
            chunk = [train[j] for j in order[i:i + args.batch]]

            # Converts the selected examples into model-ready tensors and moves them to the GPU.
            enc = {k: v.to(device) for k, v in collate(chunk).items()}

            # Runs a forward pass through the model and calculates the training loss.
            # Dividing by grad_accum scales the loss so that accumulated gradients
            # correspond to the effective batch size.
            loss = model(**enc).loss / args.grad_accum

            # Backpropagates the loss to calculate gradients for trainable parameters.
            loss.backward()

            # Stores the original, unscaled loss for training-loss monitoring.
            running.append(loss.item() * args.grad_accum)

            # Increases the mini-batch counter.
            micro += 1

            # Checks whether enough mini-batches have been accumulated.
            # If not, skips the optimizer update and continues processing more batches.
            if micro % args.grad_accum:
                continue

            # Updates the learning rate for every optimizer parameter group.
            for g in opt.param_groups:
                g["lr"] = lr_at(step)

            # Clips gradient norms to a maximum of 1.0.
            # This helps prevent excessively large gradients and unstable training.
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)

            # Updates the trainable model parameters using the accumulated gradients.
            opt.step()

            # Resets gradients after the optimizer update.
            # set_to_none=True can reduce memory usage and improve performance.
            opt.zero_grad(set_to_none=True)

            # Increases the optimizer step counter.
            step += 1

            # Prints training statistics every 10 optimizer steps.
            if step % 10 == 0:

                # Calculates optimizer updates completed per second.
                rate = step / (time.time() - t0)

                # Estimates how many minutes remain before training finishes.
                eta = (total_steps - step) / max(rate, 1e-9) / 60

                # Calculates the average training loss since the previous logging event.
                tl = sum(running) / len(running)

                # Clears the stored losses for the next logging interval.
                running = []

                # Gets the maximum GPU memory allocated so far and converts bytes into GB.
                mem = torch.cuda.max_memory_allocated() / 2**30

                # Prints the current training progress:
                # step: completed optimizer updates.
                # loss: average training loss.
                # lr: current learning rate.
                # steps/min: training speed.
                # eta: estimated remaining time.
                # mem: maximum allocated GPU memory.
                print(f"step {step}/{total_steps}  loss {tl:.4f}  lr {lr_at(step):.2e}  "
                      f"{rate * 60:.1f} steps/min  eta {eta:.0f} min  mem {mem:.1f} GB", flush=True)

                # Writes the training statistics to the JSONL log file.
                log.write(json.dumps({"step": step, "train_loss": tl, "lr": lr_at(step), "gpu_gb": mem}) + "\n")

                # Forces the log file to be written to disk immediately.
                log.flush()

            # Runs validation at the specified evaluation interval or at the final training step.
            if step % args.eval_every == 0 or step == total_steps:

                # Calculates validation loss and validation loss grouped by source.
                v, v_src = val_loss(model, collate, val, args.batch, device)

                # Prints the validation results.
                print(f"step {step}  val_loss {v:.4f}  {v_src}", flush=True)

                # Saves validation metrics to the log file.
                log.write(json.dumps({"step": step, "val_loss": v, "val_by_source": v_src}) + "\n")

                # Ensures the validation results are saved immediately.
                log.flush()

                # Checks whether the current validation loss is better than the best previous loss.
                # Lower validation loss generally indicates better performance on unseen data.
                if v < best:

                    # Updates the best validation loss.
                    best = v

                    # Saves the LoRA adapter with the best validation performance.
                    # The base pretrained model is not saved as part of this adapter checkpoint.
                    model.save_pretrained(out / "adapter")

                    # Prints confirmation that the best adapter was saved.
                    print(f"  saved best adapter (val_loss {v:.4f})", flush=True)

            # Stops the inner training loop when the required number of optimizer updates is reached.
            if step >= total_steps:
                break

    # Saves the final LoRA adapter after training finishes.
    # Unlike adapter, this checkpoint represents the final training step,
    # not necessarily the checkpoint with the best validation loss.
    model.save_pretrained(out / "adapter_last")

    # If no best adapter was saved, saves the final adapter as the default adapter.
    # This prevents the output directory from having no adapter checkpoint.
    if not (out / "adapter").exists():
        model.save_pretrained(out / "adapter")

    # Saves the processor configuration and tokenizer-related files.
    # These files are needed to preprocess images and text consistently during inference.
    processor.save_pretrained(out / "adapter")

    # Prints the total training duration and the best validation loss achieved.
    print(f"done in {(time.time() - t0) / 60:.1f} min, best val_loss {best:.4f}", flush=True)


# Checks whether this Python file is being executed directly rather than imported as a module.
if __name__ == "__main__":

    # Calls the main function to start the complete training pipeline.
    main()
