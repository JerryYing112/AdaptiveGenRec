"""LoRA training and constrained SID decoding. See docs/reproduction.md."""

import argparse
import csv
import math
import json
import random
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    LogitsProcessor,
    LogitsProcessorList,
)
from peft import LoraConfig, PeftModel, get_peft_model
from .dataset import count_training_popularity, load_catalog, load_split
from .sid_decoding import SidTrie, collect_predictions

# Prompt and base beam protocol follow MiniOneRec's EvalSidDataset and
# evaluate.py at 0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1 (Apache-2.0).
INSTRUCTION = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n"
    "### Instruction:\n"
    "Can you predict the next possible item that the user may expect?\n\n"
)
RESPONSE = "### Response:\n"
PRIOR_MIXTURE = 0.8


def encode_prompt(tokenizer, history, catalog):
    item_history = ", ".join("".join(catalog[item]) for item in history)
    query = (
        "### User Input:\n"
        "Can you predict the next possible item the user may expect, "
        f"given the following chronological interaction history: {item_history}\n"
        + RESPONSE
    )
    instruction = tokenizer.encode(INSTRUCTION, add_special_tokens=False)
    if tokenizer.bos_token_id is not None:
        instruction.insert(0, tokenizer.bos_token_id)
    return instruction + tokenizer.encode(query, add_special_tokens=False)


def encode_sid_paths(tokenizer, catalog):
    response_tokens = tokenizer.encode(RESPONSE, add_special_tokens=False)
    encoded = {}
    for item, code in catalog.items():
        sequence = tokenizer.encode(
            RESPONSE + "".join(code) + "\n", add_special_tokens=False
        )
        if sequence[: len(response_tokens)] != response_tokens:
            raise ValueError(f"商品 {item} 的 SID token 与回复前缀无法对齐")
        encoded[item] = (*sequence[len(response_tokens) :], tokenizer.eos_token_id)
    return encoded


class SidBeamScores(LogitsProcessor):
    def __init__(self, trie, priors, prior_weight, prompt_width, beams, eos_token):
        self.trie = trie
        self.priors = priors
        self.prior_weight = prior_weight
        self.prompt_width = prompt_width
        self.beams = beams
        self.eos_token = eos_token

    def __call__(self, input_ids, scores):
        rows, columns, biases = [], [], []
        for row, generated in enumerate(input_ids[:, self.prompt_width :].tolist()):
            prefix = tuple(generated)
            allowed = self.trie.children.get(prefix)
            if not allowed:
                rows.append(row)
                columns.append(self.eos_token)
                biases.append(0.0)
                continue
            rows.extend([row] * len(allowed))
            columns.extend(allowed)
            prior = self.priors[row // self.beams]
            if prior is None or self.prior_weight == 0:
                biases.extend([0.0] * len(allowed))
            else:
                biases.extend(
                    self.prior_weight * prior.log_probability(prefix, token)
                    for token in allowed
                )
        rows = torch.tensor(rows, device=scores.device)
        columns = torch.tensor(columns, device=scores.device)
        deltas = torch.tensor(biases, device=scores.device, dtype=scores.dtype)
        masked_scores = torch.full_like(scores, -math.inf)
        masked_scores[rows, columns] = (
            scores.log_softmax(dim=-1)[rows, columns] + deltas
        )
        return masked_scores


@torch.inference_mode()
def decode_batch(
    model,
    encoded,
    trie,
    priors,
    prior_weight,
    beams,
    eos,
    device,
    *,
    share_prompt_cache=False,
):
    width = max(map(len, encoded))
    tokens = torch.tensor(
        [[eos] * (width - len(row)) + row for row in encoded], device=device
    )
    mask = torch.tensor(
        [[0] * (width - len(row)) + [1] * len(row) for row in encoded], device=device
    )
    config = GenerationConfig(
        num_beams=beams,
        num_return_sequences=beams,
        do_sample=False,
        length_penalty=0.0,
        max_new_tokens=max(map(len, trie.representative_items)),
        pad_token_id=eos,
        eos_token_id=eos,
    )
    processor = SidBeamScores(trie, priors, prior_weight, width, beams, eos)
    prompt_cache = None
    if share_prompt_cache and width > 1:
        # 各路 beam 的提示完全相同，先算一次 KV，再复制缓存。
        positions = mask.cumsum(dim=-1) - 1
        positions.masked_fill_(mask == 0, 1)
        prompt_cache = model(
            input_ids=tokens[:, :-1],
            attention_mask=mask[:, :-1],
            position_ids=positions[:, :-1],
            use_cache=True,
            logits_to_keep=1,
        ).past_key_values
        prompt_cache.batch_repeat_interleave(beams)
    output = model.generate(
        input_ids=tokens,
        attention_mask=mask,
        generation_config=config,
        logits_processor=LogitsProcessorList([processor]),
        past_key_values=prompt_cache,
        do_sample=False,
    )
    suffixes = output[:, width:].tolist()
    return [suffixes[i : i + beams] for i in range(0, len(suffixes), beams)]


TITLE_TOKEN_LIMIT = 48
LEARNING_RATE = 8e-4
LORA_RANK = 8


def load_tokenizer(checkpoint, catalog):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    codes = sorted({code for sid in catalog.values() for code in sid})
    tokenizer.add_tokens(codes, special_tokens=True)
    ids = [tokenizer.convert_tokens_to_ids(code) for code in codes]
    for code, token in zip(codes, ids):
        if tokenizer.encode(code, add_special_tokens=False) != [token]:
            raise ValueError(f"SID 码无法编码为单个 token：{code}")
    if len(set(ids)) != len(codes):
        raise ValueError("SID 词表含重复 token ID")
    return tokenizer, ids


def load_base(checkpoint, tokenizer, seed, device):
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
    )
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    return model.to(device)


def make_adapter(base, sid_tokens):
    return get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=LORA_RANK,
            lora_alpha=2 * LORA_RANK,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            trainable_token_indices=sid_tokens,
        ),
    )


def title_prompt(tokenizer, title):
    header = "### Instruction:\nGenerate the product Semantic ID given its title.\n\n### User Input:\n"
    prompt = tokenizer.encode(header, add_special_tokens=False)
    if tokenizer.bos_token_id is not None:
        prompt.insert(0, tokenizer.bos_token_id)
    prompt.extend(tokenizer.encode(title, add_special_tokens=False)[:TITLE_TOKEN_LIMIT])
    prompt.extend(tokenizer.encode("\n" + RESPONSE, add_special_tokens=False))
    return prompt


def training_examples(indices, train, titles, group, tokenizer, catalog, paths):
    sequences = []
    title_count = 0
    for slot, index in enumerate(indices):
        row = train[index]
        aligned = group == "title_alignment" and slot % 5 == 4
        prompt = (
            title_prompt(tokenizer, titles[index])
            if aligned
            else encode_prompt(tokenizer, row.history, catalog)
        )
        sequences.append(prompt + list(paths[row.target]))
        title_count += aligned
    return sequences, title_count


def batch_tensors(sequences, eos, device):
    width = max(map(len, sequences))
    tokens = []
    mask = []
    for sequence in sequences:
        padding = width - len(sequence)
        tokens.append([eos] * padding + sequence)
        mask.append([0] * padding + [1] * len(sequence))
    tokens = torch.tensor(tokens, device=device)
    mask = torch.tensor(mask, device=device)
    positions = (mask.cumsum(dim=-1) - 1).masked_fill(mask == 0, 0)
    return tokens, mask, positions


def completion_logits(model, tokens, mask, positions, length):
    # MPS 2.6 缺少 PEFT 合并词表时调用的 index_copy。将词表分成原词和新增 SID，
    # 分别查表并投影，仍使用相同的共享权重和完整词表交叉熵。
    core = model.get_base_model()
    token_layer = core.get_input_embeddings().token_adapter
    sid_weights = token_layer.trainable_tokens_delta["default"]
    frozen = token_layer.get_base_layer().weight
    first_sid = frozen.size(0) - sid_weights.size(0)
    regular = torch.nn.functional.embedding(tokens, frozen)
    sid = torch.nn.functional.embedding(
        (tokens - first_sid).clamp(0, sid_weights.size(0) - 1), sid_weights
    )
    embeddings = torch.where(
        tokens.unsqueeze(-1) >= first_sid, sid.to(regular.dtype), regular
    )
    hidden = core.model(
        inputs_embeds=embeddings,
        attention_mask=mask,
        position_ids=positions,
        use_cache=False,
    ).last_hidden_state[:, -length - 1 : -1, :]
    return torch.cat(
        (
            torch.nn.functional.linear(hidden, frozen[:first_sid]),
            torch.nn.functional.linear(hidden, sid_weights.to(hidden.dtype)),
        ),
        dim=-1,
    )


def step_loss(model, sequences, eos, length):
    tokens, mask, positions = batch_tensors(sequences, eos, model.device)
    logits = completion_logits(model, tokens, mask, positions, length)
    labels = tokens[:, -length:]
    return torch.nn.functional.cross_entropy(
        logits.flatten(0, 1).float(), labels.flatten()
    )


@contextmanager
def capture(model, width, depth):
    old = model._get_top_k_continuations
    captured = []

    def watch(**kw):
        scores, seq, parent = old(**kw)
        if kw["cur_len"] - width + 1 == depth:
            n = kw["num_beams"]
            captured.extend(
                dict(zip(map(tuple, block), prob))
                for block, prob in zip(
                    seq[:, :n, width : width + depth].tolist(),
                    scores[:, :n].tolist(),
                    strict=True,
                )
            )
        return scores, seq, parent

    model._get_top_k_continuations = watch
    try:
        yield captured
    finally:
        del model._get_top_k_continuations


SEED = 20261205


def train(args, tokenizer, sid_tokens, catalog, rows):
    with (args.data_dir / "train.csv").open(encoding="utf8", newline="") as source:
        titles = [row["item_title"].strip() for row in csv.DictReader(source)]
    pool = [i for i, t in enumerate(titles) if t]
    indices = random.Random(SEED).sample(pool, args.steps * 4)
    paths = encode_sid_paths(tokenizer, catalog)
    (length,) = {len(path) for path in paths.values()}
    sequences, count = training_examples(
        indices, rows, titles, "title_alignment", tokenizer, catalog, paths
    )
    print(f"Training on {len(indices)} rows including {count} title prompts")
    model = make_adapter(
        load_base(args.checkpoint, tokenizer, SEED, args.device), sid_tokens
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=LEARNING_RATE,
        weight_decay=0.01,
    )
    model.train()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        batch = sequences[4 * step : 4 * step + 4]
        loss = step_loss(model, batch, tokenizer.eos_token_id, length)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 20 == 0:
            print(f"step {step + 1}: loss={loss.item():.4f}", flush=True)
    model.save_pretrained(args.adapter, save_embedding_layers=False)


@torch.inference_mode()
def decode(args, tokenizer, catalog, train_rows):
    base = load_base(args.checkpoint, tokenizer, SEED, "cpu")
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True)
    model = model.merge_and_unload().to(args.device).eval()
    trie = SidTrie.build(
        encode_sid_paths(tokenizer, catalog), count_training_popularity(train_rows)
    )
    (length,) = {len(path) for path in trie.item_paths.values()}
    args.cache.mkdir(parents=True, exist_ok=True)
    for split in ("valid", "test"):
        rows = load_split(args.data_dir / f"{split}.csv", catalog)
        ids = [i for i, r in enumerate(rows) if r.target not in r.history]
        if args.limit:
            ids = ids[: args.limit]
        output = []
        for start in range(0, len(ids), 4):
            batch = ids[start : start + 4]
            prompts = [
                encode_prompt(tokenizer, rows[i].history, catalog) for i in batch
            ]
            eos = tokenizer.eos_token_id
            with capture(model, max(map(len, prompts)), length) as scores:
                beams = decode_batch(
                    model,
                    prompts,
                    trie,
                    [None] * len(batch),
                    0.0,
                    32,
                    eos,
                    args.device,
                    share_prompt_cache=True,
                )
            for i, seq, sc in zip(batch, beams, scores, strict=True):
                paths, items, bad = collect_predictions(seq, trie, eos, 32)
                if bad or len(set(paths)) != 32:
                    raise ValueError("Expected 32 valid SID paths")
                output.append(dict(index=i, items=items, logp=[sc[p] for p in paths]))
            if start % 100 == 0:
                print(f"{split} {len(output)}/{len(ids)}", flush=True)
        with (args.cache / f"{split}.json").open("x") as f:
            json.dump(output, f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "decode"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, default=Path("outputs/adapter"))
    parser.add_argument("--cache", type=Path, default=Path("outputs/beams"))
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Smoke test: decode only first N eligible rows in each split",
    )
    args = parser.parse_args()
    if args.steps < 1 or args.limit < 0:
        parser.error("Invalid steps or limit")
    if args.mode == "train" and args.adapter.exists():
        parser.error("Adapter path already exists. Specify a new directory.")
    if args.mode == "decode" and any(
        (args.cache / f"{s}.json").exists() for s in ("valid", "test")
    ):
        parser.error("Beam outputs exist. Specify an empty cache directory.")
    cat = load_catalog(args.data_dir, min_code_length=3)
    rows = load_split(args.data_dir / "train.csv", cat)
    tok, ids = load_tokenizer(args.checkpoint, cat)
    if sorted(ids) != list(range(len(tok) - len(ids), len(tok))):
        raise ValueError("SID tokens must be newly added at the end of the vocabulary")
    if args.mode == "train":
        train(args, tok, ids, cat, rows)
    else:
        decode(args, tok, cat, rows)


if __name__ == "__main__":
    main()
