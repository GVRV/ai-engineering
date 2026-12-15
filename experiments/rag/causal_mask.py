import torch
import torch.nn as nn

torch.manual_seed(0)

vocab = 8
seq_len = 5
n_steps = 50000

def batch(n=64):
    return torch.randint(0, vocab, (n, seq_len))

class Tiny(nn.Module):
    def __init__(self, mask: bool):
        super().__init__()
        # fixed one-hot embedding: token id is directly in the vector
        self.register_buffer("eye", torch.eye(vocab))
        self.q = nn.Linear(vocab, vocab, bias=False)
        self.k = nn.Linear(vocab, vocab, bias=False)
        self.out = nn.Linear(vocab, vocab)
        self.mask = mask

    def forward(self, x):
        h = self.eye[x]                     # (B, T, vocab)
        q, k = self.q(h), self.k(h)
        scores = q @ k.transpose(-2, -1)
        if self.mask:
            t = scores.size(-1)
            causal = torch.triu(torch.ones(t, t, device=x.device), diagonal=1).bool()
            scores = scores.masked_fill(causal, float("-inf"))
        w = torch.softmax(scores, dim=-1)
        h = w @ h
        return self.out(h)

def train(mask: bool):
    m = Tiny(mask)
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    for _ in range(n_steps):
        x = batch()
        logits = m(x)[:, :-1]
        targets = x[:, 1:]
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, vocab), targets.reshape(-1)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = batch(256)
    with torch.no_grad():
        pred = m(x)[:, :-1].argmax(-1)
        targets = x[:, 1:]
    return (pred == targets).float().mean().item()

print("no mask accuracy:", train(False))
print("with mask accuracy:", train(True))