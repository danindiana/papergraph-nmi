#!/usr/bin/env python3
"""Generate exact FP32 PyTorch reference embeddings and WordPiece token IDs for MiniLM, E5-small, and BGE-small."""
import json, math, os, re, struct, unicodedata
import numpy as np
import torch
import torch.nn.functional as F

SESSION = "/home/baruch/programs/tenstorrent-greyskull-dev_20251023_031811/papergraph-nmi_spinoza_1797985506"

def load_safetensors(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        tensors = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            off0, off1 = meta["data_offsets"]
            f.seek(base + off0)
            raw = f.read(off1 - off0)
            dt = meta["dtype"]
            if dt == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(meta["shape"])
                tensors[k] = torch.from_numpy(arr)
            elif dt == "I64":
                arr = np.frombuffer(raw, dtype=np.int64).copy().reshape(meta["shape"])
                tensors[k] = torch.from_numpy(arr)
    return tensors

class WordPieceTokenizer:
    """Exact BERT uncased WordPiece tokenizer matching HuggingFace BertTokenizer."""
    def __init__(self, vocab_path):
        self.vocab = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                tok = line.rstrip("\r\n")
                self.vocab[tok] = idx
        self.cls_id = self.vocab["[CLS]"]
        self.sep_id = self.vocab["[SEP]"]
        self.unk_id = self.vocab["[UNK]"]
        self.pad_id = self.vocab["[PAD]"]

    @staticmethod
    def _is_punctuation(ch):
        cp = ord(ch)
        if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
            return True
        return unicodedata.category(ch).startswith("P")

    @staticmethod
    def _strip_accents(text):
        text = unicodedata.normalize("NFD", text)
        return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")

    def basic_tokenize(self, text):
        text = text.lower()
        text = self._strip_accents(text)
        out = []
        buf = []
        for ch in text:
            if ch.isspace() or ord(ch) == 0 or ord(ch) == 0xFFFD or unicodedata.category(ch).startswith("C"):
                if buf:
                    out.append("".join(buf))
                    buf = []
            elif self._is_punctuation(ch):
                if buf:
                    out.append("".join(buf))
                    buf = []
                out.append(ch)
            else:
                buf.append(ch)
        if buf:
            out.append("".join(buf))
        return out

    def wordpiece(self, token):
        if len(token) > 200:
            return [self.unk_id]
        ids = []
        start = 0
        while start < len(token):
            end = len(token)
            cur = None
            while start < end:
                sub = token[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self.vocab:
                    cur = self.vocab[sub]
                    break
                end -= 1
            if cur is None:
                return [self.unk_id]
            ids.append(cur)
            start = end
        return ids

    def encode(self, text, max_len=128):
        ids = [self.cls_id]
        for w in self.basic_tokenize(text):
            for tid in self.wordpiece(w):
                if len(ids) >= max_len - 1:
                    break
                ids.append(tid)
            if len(ids) >= max_len - 1:
                break
        ids.append(self.sep_id)
        mask = [1] * len(ids) + [0] * (max_len - len(ids))
        ids = ids + [self.pad_id] * (max_len - len(ids))
        return ids, mask

def bert_forward_fp32(w, cfg, input_ids, attention_mask, pool="mean"):
    B, S = input_ids.shape
    H = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    d_head = H // n_heads
    eps = cfg["layer_norm_eps"]
    pos_ids = torch.arange(S, dtype=torch.long).unsqueeze(0).expand(B, S)
    x = F.embedding(input_ids, w["embeddings.word_embeddings.weight"]) \
      + F.embedding(pos_ids, w["embeddings.position_embeddings.weight"]) \
      + w["embeddings.token_type_embeddings.weight"][0]
    x = F.layer_norm(x, (H,), w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"], eps)
    # additive attention mask: (B, 1, 1, S) with 0 for valid and -10000 for pad
    ext_mask = (1.0 - attention_mask.float()).unsqueeze(1).unsqueeze(2) * (-10000.0)
    for i in range(cfg["num_hidden_layers"]):
        p = f"encoder.layer.{i}."
        q = F.linear(x, w[p+"attention.self.query.weight"], w[p+"attention.self.query.bias"])
        k = F.linear(x, w[p+"attention.self.key.weight"], w[p+"attention.self.key.bias"])
        v = F.linear(x, w[p+"attention.self.value.weight"], w[p+"attention.self.value.bias"])
        q = q.view(B, S, n_heads, d_head).transpose(1, 2)
        k = k.view(B, S, n_heads, d_head).transpose(1, 2)
        v = v.view(B, S, n_heads, d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d_head) + ext_mask
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, S, H)
        ao = F.linear(ctx, w[p+"attention.output.dense.weight"], w[p+"attention.output.dense.bias"])
        x = F.layer_norm(x + ao, (H,), w[p+"attention.output.LayerNorm.weight"], w[p+"attention.output.LayerNorm.bias"], eps)
        inter = F.gelu(F.linear(x, w[p+"intermediate.dense.weight"], w[p+"intermediate.dense.bias"]))
        fo = F.linear(inter, w[p+"output.dense.weight"], w[p+"output.dense.bias"])
        x = F.layer_norm(x + fo, (H,), w[p+"output.LayerNorm.weight"], w[p+"output.LayerNorm.bias"], eps)
    if pool == "cls":
        emb = x[:, 0, :]
    else:
        m = attention_mask.float().unsqueeze(-1)
        emb = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
    return F.normalize(emb, p=2, dim=-1)

TEST_TEXTS = [
    "Softmax exponential-family normalization maps real logits onto the probability simplex via partition-sum normalization.",
    "Boltzmann Gibbs equilibrium distribution weights microstates by negative energy divided by k_B T normalized by partition function Z.",
    "Kullback-Leibler divergence measures relative entropy between probability distributions and equals Helmholtz free energy difference.",
    "Replicator dynamics in evolutionary game theory is mathematically isomorphic to multiplicative weights update and mirror descent.",
    "Gradient descent fails to converge on non-convex saddle landscapes when learning rate exceeds 2/L smoothness bound.",
    "Experimental replication failed under high temperature due to phase transition breaking linear response assumptions.",
    "Kalman filter recursive Bayesian state estimation minimizes mean squared error for linear Gaussian dynamical systems.",
    "Variational autoencoder maximizes the evidence lower bound ELBO by jointly optimizing encoder recognition and decoder generative networks.",
]

for name, pool in [("all-MiniLM-L6-v2", "mean"), ("e5-small-v2", "mean"), ("bge-small-en-v1.5", "cls")]:
    mdir = os.path.join(SESSION, "models", name)
    cfg = json.load(open(os.path.join(mdir, "config.json")))
    w = load_safetensors(os.path.join(mdir, "model.safetensors"))
    tok = WordPieceTokenizer(os.path.join(mdir, "vocab.txt"))
    ids_list, mask_list = zip(*[tok.encode(t, max_len=128) for t in TEST_TEXTS])
    ids_t = torch.tensor(ids_list, dtype=torch.long)
    mask_t = torch.tensor(mask_list, dtype=torch.long)
    with torch.no_grad():
        embs = bert_forward_fp32(w, cfg, ids_t, mask_t, pool=pool).numpy()
    sim = embs @ embs.T
    out = {
        "model": name,
        "pool": pool,
        "seq_len": 128,
        "texts": TEST_TEXTS,
        "input_ids": [list(x) for x in ids_list],
        "attention_mask": [list(x) for x in mask_list],
        "embeddings": embs.tolist(),
        "softmax_boltzmann_cos": float(sim[0, 1]),
        "softmax_failure_cos": float(sim[0, 4]),
    }
    with open(os.path.join(mdir, "golden_fp32_ref.json"), "w") as f:
        json.dump(out, f)
    print(f"{name:20s}: softmax<->boltzmann cos={sim[0,1]:.4f}, softmax<->gd_failure cos={sim[0,4]:.4f}, replicator<->kalman={sim[3,6]:.4f}")
