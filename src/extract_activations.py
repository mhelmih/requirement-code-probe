"""Langkah 2: masukkan setiap kalimat ke LLM, lalu simpan aktivasinya.

Untuk setiap kalimat kita simpan aktivasi token TERAKHIR (tanda titik) di
SEMUA layer. Hasilnya array berukuran (jumlah kalimat, jumlah layer, 1536).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
BATCH_SIZE = 32
DATA = Path(__file__).parent.parent / "data"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def extract(statements, tokenizer, model):
    activations, logprobs = [], []
    for start in range(0, len(statements), BATCH_SIZE):
        batch = tokenizer(
            statements[start : start + BATCH_SIZE], return_tensors="pt", padding=True
        ).to(model.device)
        output = model(**batch, output_hidden_states=True)

        # Kalimat pendek diberi padding di kanan, jadi cari token asli terakhir.
        last = batch.attention_mask.sum(dim=1) - 1
        rows = torch.arange(len(last), device=model.device)
        # hidden_states: embedding + keluaran setiap layer.
        per_layer = [h[rows, last] for h in output.hidden_states]
        activations.append(torch.stack(per_layer, dim=1).float().cpu().numpy())

        # Log-probabilitas kalimat: seberapa "wajar" kalimat ini menurut LLM.
        logp = output.logits[:, :-1].log_softmax(-1)
        targets = batch.input_ids[:, 1:].unsqueeze(-1)
        token_logp = logp.gather(-1, targets).squeeze(-1)
        logprobs.append((token_logp * batch.attention_mask[:, 1:]).sum(1).float().cpu().numpy())
    return np.concatenate(activations), np.concatenate(logprobs)


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="right")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
    model = model.to(pick_device()).eval()

    (DATA / "activations").mkdir(parents=True, exist_ok=True)
    for name in ["cities", "neg_cities"]:
        frame = pd.read_csv(DATA / "raw" / f"{name}.csv")
        acts, logp = extract(frame.statement.tolist(), tokenizer, model)
        assert np.isfinite(acts).all(), "Ada aktivasi NaN atau tak hingga"
        np.savez(DATA / "activations" / f"{name}.npz", activations=acts, logprobs=logp)
        print(f"{name}: {acts.shape}")
