"""Shared pieces used by BOTH training and inference.

Keeping the prompt template, the answer parser and the generation call in one
file guarantees the leaderboard predictions use exactly the same prompt and
parser that were used for validation.
"""
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 128  # competition limit

# ---------------------------------------------------------------------------
# Fixed prompt template (never depends on row id or difficulty label)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "Calculate the expression. Use compact equations, without spaces. Multiply from the ones digit and carry to the tens. Do parentheses first. "
    "For two-digit by two-digit multiplication, split the second number into tens and ones, "
    "show both products and add them. For large subtractions, borrow a hundred when needed. End with a separate line FINAL: followed by the integer."
)
FEW_SHOT = []


def build_messages(question, use_few_shot=True):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if use_few_shot:
        for q, a in FEW_SHOT:
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": str(question).strip()})
    return msgs


def prompt_text(tok, question, use_few_shot=True):
    return tok.apply_chat_template(
        build_messages(question, use_few_shot), tokenize=False, add_generation_prompt=True
    )


# ---------------------------------------------------------------------------
# Fixed answer parser: copied verbatim from the starter kit's reward.py
# ---------------------------------------------------------------------------
INVALID = -999999


def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))


def parse_final(text):
    """Same as parse_answer, but None instead of the INVALID sentinel."""
    p = parse_answer("" if text is None else str(text))
    return None if p == INVALID else p


def strict_format_ok(text):
    """True if the official parser accepts the completion."""
    return parse_final(text) is not None


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def detect_columns(df):
    cols = {c.lower(): c for c in df.columns}

    def pick(options):
        for o in options:
            if o in cols:
                return cols[o]
        return None

    return {
        "id": pick(["id", "qid", "question_id"]),
        "question": pick(["question", "expression", "problem", "prompt", "input", "text"]),
        "answer": pick(["answer", "label", "target", "solution"]),
        "difficulty": pick(["difficulty", "level", "split_difficulty"]),
    }


# ---------------------------------------------------------------------------
# Model loading and generation
# ---------------------------------------------------------------------------
def load_tokenizer(base_model=BASE_MODEL):
    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def eos_ids(tok):
    ids = {tok.eos_token_id}
    for t in ["<|im_end|>", "<|endoftext|>"]:
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            ids.add(i)
    return sorted(i for i in ids if i is not None)


def clean_generation_config(model, tok):
    """Replace the model's default sampling config (Qwen ships temperature/top_p/
    repetition_penalty defaults) so that greedy decoding really is plain greedy."""
    model.generation_config = GenerationConfig(
        eos_token_id=eos_ids(tok), pad_token_id=tok.pad_token_id
    )
    return model


def load_model(base_model=BASE_MODEL, adapter=None, dtype=torch.float32, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.to(device).eval()
    clean_generation_config(model, tok)
    return model, tok


@torch.no_grad()
def generate(model, tok, questions, batch_size=32, max_new_tokens=MAX_NEW_TOKENS,
             do_sample=False, temperature=1.0, num_return_sequences=1,
             use_few_shot=True, progress=False):
    """Returns a flat list of completions (len = len(questions) * num_return_sequences)."""
    was_training = model.training
    model.eval()
    tok.padding_side = "left"
    prompts = [prompt_text(tok, q, use_few_shot) for q in questions]
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        num_return_sequences=num_return_sequences,
        repetition_penalty=1.0,
        pad_token_id=tok.pad_token_id,
        eos_token_id=eos_ids(tok),
        use_cache=True,
    )
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=1.0, top_k=0)
    outs = []
    rng = range(0, len(prompts), batch_size)
    if progress:
        from tqdm.auto import tqdm

        rng = tqdm(rng, desc="generate")
    for i in rng:
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        out = model.generate(**enc, **gen_kwargs)
        new = out[:, enc["input_ids"].shape[1]:]
        outs.extend(tok.batch_decode(new, skip_special_tokens=True))
    if was_training:
        model.train()
    return outs


def accuracy_report(preds, answers, difficulties=None):
    correct = [p is not None and int(p) == int(a) for p, a in zip(preds, answers)]
    rep = {"overall": sum(correct) / max(1, len(correct)), "n": len(correct)}
    if difficulties is not None:
        for d in sorted(set(difficulties)):
            idx = [i for i, x in enumerate(difficulties) if x == d]
            rep[str(d)] = sum(correct[i] for i in idx) / max(1, len(idx))
    return rep, correct
