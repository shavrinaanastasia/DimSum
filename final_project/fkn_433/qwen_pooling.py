"""Mean-pool the same Qwen hidden states as the published last-token asset encoder."""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fkn_lora_cache import MODEL, PROMPT, REVISION


def main(out):
    torch.set_num_threads(4)
    original = pickle.loads((HERE.parent / "fkn/checkpoints/asset_emb.pkl").read_bytes())
    texts = sorted(original, key=lambda s: (len(s), s))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32, local_files_only=True).eval()
    pooled, last, worst = [], [], 1.0
    with torch.inference_mode():
        for start in range(0, len(texts), 12):
            batch = texts[start:start+12]
            inputs = tokenizer([PROMPT.format(t=t) for t in batch], padding=True, truncation=True,
                               max_length=128, return_tensors="pt")
            states = model(**inputs, use_cache=False).last_hidden_state
            ref = torch.from_numpy(np.stack([original[t] for t in batch]))
            cosine = torch.cosine_similarity(states[:, -1], ref)
            if not torch.isfinite(states).all() or not torch.isfinite(cosine).all():
                raise ValueError(f"Nonfinite hidden states or cosine in batch {start}")
            worst = min(worst, cosine.min().item())
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled.append(torch.nn.functional.normalize((states * mask).sum(1) / mask.sum(1), dim=1).numpy())
            last.append(torch.nn.functional.normalize(states[:, -1], dim=1).numpy())
            if start % 120 == 0:
                print("Encoded", start+len(batch), "texts", flush=True)
    if worst < .999:
        raise ValueError(f"Last-token replay disagrees with frozen vectors ({worst})")
    temporary = out.with_suffix(".tmp.npz")
    np.savez(temporary, texts=texts, vectors=np.vstack(pooled), last=np.vstack(last),
             min_last_token_cosine=worst, revision=REVISION)
    temporary.replace(out)
    print("Saved mean embeddings; minimum last-token cosine", worst, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
