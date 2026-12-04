"""Cache the final-token inputs needed to train Qwen's last MLP projection on CPU."""
import pickle
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "final_project/local/fkn_lora"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
MODEL = "Qwen/Qwen3.5-0.8B"
PROMPT = 'This financial asset:\n"{t}"\nmeans in one word:"'


def main():
    torch.set_num_threads(4)
    LOCAL.mkdir(parents=True, exist_ok=True)
    source = ROOT / "final_project/fkn/checkpoints/asset_emb.pkl"
    reference = pickle.loads(source.read_bytes())
    texts = sorted(reference, key=lambda t: (len(t), t))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32,
                                      local_files_only=True).eval()
    language = model.language_model
    inputs, residuals = [], []

    def collect(destination):
        def capture(module, args):
            if args[0].ndim == 3:
                destination.append(args[0][:, -1].detach().contiguous().clone())
        return capture

    projection = language.layers[-1].mlp.down_proj
    projection.register_forward_pre_hook(collect(inputs))
    language.norm.register_forward_pre_hook(collect(residuals))
    min_cosine = 1.
    # One real perturbed forward pass verifies the cached calculation as well as adapter-off.
    random = torch.Generator().manual_seed(7)
    A = torch.randn(8, projection.in_features, generator=random) * .01
    B = torch.randn(projection.out_features, 8, generator=random) * .01
    with torch.inference_mode():
        for offset in range(0, len(texts), 12):
            batch = texts[offset:offset + 12]
            enc = tokenizer([PROMPT.format(t=t) for t in batch], padding=True, truncation=True,
                            max_length=128, return_tensors="pt")
            hidden = model(**enc, use_cache=False).last_hidden_state[:, -1]
            torch.testing.assert_close(language.norm(residuals[-1]), hidden)
            expected = torch.from_numpy(np.stack([reference[t] for t in batch]))
            min_cosine = min(min_cosine, torch.cosine_similarity(expected, hidden).min().item())
            if offset == 0:
                cached = language.norm(residuals[-1] + (inputs[-1] @ A.T) @ B.T)
                hook = projection.register_forward_hook(
                    lambda module, args, out: out + (args[0] @ A.T) @ B.T)
                live = model(**enc, use_cache=False).last_hidden_state[:, -1]
                hook.remove()
                inputs.pop()
                residuals.pop()
                torch.testing.assert_close(cached, live, atol=2e-4, rtol=2e-4)
            if offset % 120 == 0:
                print(f"Encoded {offset + len(batch)}/{len(texts)}, min cosine {min_cosine:.6f}", flush=True)
    if min_cosine < .999:
        raise ValueError(f"Frozen encoder mismatch: {min_cosine}")
    tmp = LOCAL / "activations.tmp.npz"
    np.savez(tmp, texts=np.array(texts), inputs=torch.cat(inputs).numpy(),
             residuals=torch.cat(residuals).numpy(), norm=language.norm.weight.detach().numpy(),
             eps=language.norm.eps, revision=REVISION, min_cosine=min_cosine)
    tmp.replace(LOCAL / "activations.npz")
    print(f"Saved {len(texts)} activation pairs", flush=True)


if __name__ == "__main__":
    main()
