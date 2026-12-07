"""Evaluate Janus-Pro image generation on T2I-CompBench++."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description="Janus-Pro Baseline Evaluation")
    parser.add_argument("--idx", type=int, default=0, help="Worker rank")
    parser.add_argument("--num_workers", type=int, default=8, help="Total number of workers")
    parser.add_argument("--dataset", default="", help="Dataset path")
    parser.add_argument("--model_path", default="", help="Local Janus-Pro checkpoint directory")
    parser.add_argument("--output_path", type=Path, required=True, help="Output path")
    parser.add_argument("--theta", type=int, default=90, help="Accepted for twig.sh compatibility")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--parallel_size", type=int, default=1, help="Parallel batch size")
    parser.add_argument("--cfg_weight", type=float, default=5.0, help="CFG weight")
    parser.add_argument("--image_token_num", type=int, default=576, help="Image tokens per image")
    parser.add_argument("--img_size", type=int, default=384, help="Image size")
    parser.add_argument("--patch_size", type=int, default=16, help="Patch size")
    parser.add_argument("--decode_channels", type=int, default=8, help="Decoder channel dimension")
    parser.add_argument("--resume", action="store_true", help="Skip existing, readable PNG samples")
    return parser.parse_args()


@torch.inference_mode()
def generate_image(prompt, model, processor, args):
    # Janus-Pro text-to-image format: https://github.com/deepseek-ai/Janus
    conversation = [
        {"role": "<|User|>", "content": prompt},
        {"role": "<|Assistant|>", "content": ""},
    ]
    formatted_prompt = processor.apply_sft_template_for_multi_turn_prompts(
        conversations=conversation,
        sft_format=processor.sft_format,
        system_prompt="",
    )
    input_ids = processor.tokenizer.encode(formatted_prompt + processor.image_start_tag)
    prompt_tokens = torch.tensor(input_ids, dtype=torch.int, device=model.device)
    paired_tokens = prompt_tokens.repeat(2 * args.parallel_size, 1)
    paired_tokens[1::2, 1:-1] = processor.pad_id

    inputs_embeds = model.language_model.get_input_embeddings()(paired_tokens)
    image_tokens = torch.empty(
        (args.parallel_size, args.image_token_num), dtype=torch.int, device=model.device
    )
    past_key_values = None
    for token_index in range(args.image_token_num):
        outputs = model.language_model.model(
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        logits = model.gen_head(outputs.last_hidden_state[:, -1, :])
        conditional = logits[0::2]
        unconditional = logits[1::2]
        guided = unconditional + args.cfg_weight * (conditional - unconditional)
        probabilities = torch.softmax(guided / args.temperature, dim=-1)
        next_tokens = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
        image_tokens[:, token_index] = next_tokens

        # Feed the sampled image token back into both streams of each CFG pair.
        image_embeds = model.prepare_gen_img_embeds(next_tokens.repeat_interleave(2))
        inputs_embeds = image_embeds.unsqueeze(1)

    grid_size = args.img_size // args.patch_size
    decoded = model.gen_vision_model.decode_code(
        image_tokens,
        shape=[args.parallel_size, args.decode_channels, grid_size, grid_size],
    )
    # Match twig.py's saved candidate when a prompt has multiple parallel samples.
    pixels = decoded[-1].float().cpu().numpy().transpose(1, 2, 0)
    pixels = np.clip((pixels + 1) / 2 * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def save_image(image, sample_path):
    temporary = NamedTemporaryFile(dir=sample_path.parent, prefix=".baseline-", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            image.save(temporary, format="PNG")
        # Publish the closed PNG atomically and reject an existing destination.
        os.link(temporary_path, sample_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def validate_resume_sample(sample_path):
    if sample_path.is_symlink() or not sample_path.is_file():
        raise ValueError(f"Resume requires a regular file: {sample_path}")
    try:
        with sample_path.open("rb") as source:
            with Image.open(source, formats=["PNG"]) as image:
                image.verify()
            source.seek(0)
            with Image.open(source, formats=["PNG"]) as image:
                image.load()
    except (OSError, SyntaxError, ValueError) as error:
        raise ValueError(f"Resume requires a readable PNG: {sample_path}") from error


def main():
    args = parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.idx))

    with open(args.dataset, encoding="utf-8") as dataset:
        lines = dataset.readlines()

    chunk_size = len(lines) // args.num_workers + 1
    start_idx = args.idx * chunk_size
    process_lines = lines[start_idx : start_idx + chunk_size]

    samples_dir = args.output_path / "samples"
    samples = []
    for index, line in enumerate(process_lines, start=start_idx):
        prompt = line.strip()
        sample_path = samples_dir / f"{prompt}_{index:03d}.png"
        if os.path.lexists(sample_path):
            if not args.resume:
                raise FileExistsError(f"Sample already exists: {sample_path}")
            validate_resume_sample(sample_path)
            continue
        samples.append((prompt, sample_path))

    if args.resume:
        skipped = len(process_lines) - len(samples)
        print(f"Resume worker {args.idx}: {skipped} valid PNGs found, {len(samples)} to generate", flush=True)
        if not samples:
            return

    if not os.path.isdir(args.model_path):
        raise FileNotFoundError(
            f"Expected a local Janus-Pro checkpoint directory: {args.model_path!r}"
        )

    from tqdm import tqdm
    from janus.utils.io import load_pretrained_model

    _, processor, model = load_pretrained_model(args.model_path)
    samples_dir.mkdir(parents=True, exist_ok=True)

    for prompt, sample_path in tqdm(samples):
        image = generate_image(prompt, model, processor, args)
        save_image(image, sample_path)


if __name__ == "__main__":
    main()
