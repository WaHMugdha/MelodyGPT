import torch
import torch.nn as nn
from torch.nn import functional as F
import json, os

# hyperparameters
batch_size = 64 # how many independent sequences will we process in parallel?
block_size = 256 # what is the maximum context length for predictions?
max_iters = 5000
eval_interval = 100
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2
use_alibi = False # [ARCH] True: ALiBi relative positions (no position embedding table); False: original absolute embeddings
n_copies = 5 # [AUG] transposed copies (+1..+5 semitones) of each training piece that are used (1..5)
random_transpose = False # [AUG] True: also shift every training sequence by a random 0..11 semitones
seed = 1337
run_name = 'baseline'
# ------------

torch.manual_seed(seed)
os.makedirs('runs', exist_ok=True)


with open('inputMelodiesAugmented.txt', 'r', encoding='utf-8') as f:
    lines = [''.join(l.split()) for l in f.read().splitlines() if l.strip()]
text = '\n'.join(lines) + '\n' # '\n' is kept as an end-of-melody token

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

with open('eda_output/split_groups.json') as f:
    split = json.load(f)
n_orig = 365 # [AUG] line i is piece i % 365, transposed by (i // 365) + 1 semitones
train_idx = [i for i in split['train_line_indices'] if i // n_orig < n_copies] # [AUG] use only the first n_copies transpositions
train_data = torch.tensor(encode(''.join(lines[i] + '\n' for i in train_idx)), dtype=torch.long)

# [AUG] lookup tables that transpose a sequence of token ids by k semitones (rests and '\n' stay fixed)
chromatic = 'CcDdEFfGgAaB' # lowercase = sharp (c = C#, d = D#, f = F#, g = G#, a = A#)
shift_tables = torch.arange(vocab_size).repeat(12, 1)
for k in range(12):
    for j, ch in enumerate(chromatic):
        shift_tables[k, stoi[ch]] = stoi[chromatic[(j + k) % 12]]
val_data = torch.tensor(encode(''.join(lines[i] + '\n' for i in split['val_line_indices'])), dtype=torch.long)

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    if split == 'train' and random_transpose: # [AUG] a different random key for every sequence in the batch
        k = torch.randint(12, (batch_size, 1))
        x, y = shift_tables[k, x], shift_tables[k, y]
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size, slope=0.0): # [ARCH] slope: this head's ALiBi slope
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        # [ARCH] ALiBi: penalty proportional to the distance between query and key positions
        dist = (torch.arange(block_size)[:, None] - torch.arange(block_size)[None, :]).clamp(min=0)
        self.register_buffer('alibi_bias', -slope * dist.float(), persistent=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # input of size (batch, time-step, channels)
        # output of size (batch, time-step, head size)
        B,T,C = x.shape
        k = self.key(x)   # (B,T,hs)
        q = self.query(x) # (B,T,hs)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        if use_alibi: # [ARCH] closer tokens get higher attention scores, at a head-specific rate
            wei = wei + self.alibi_bias[:T, :T]
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,hs)
        out = wei @ v # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        slopes = [2 ** (-8 * (h + 1) / num_heads) for h in range(num_heads)] # [ARCH] geometric slopes: from short-range to long-range heads
        self.heads = nn.ModuleList([Head(head_size, slopes[h]) for h in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedFoward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        if not use_alibi: # [ARCH] ALiBi needs no learned position table
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

        # better init, not covered in the original GPT video, but important, will cover in followup video
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        x = tok_emb # (B,T,C)
        if not use_alibi: # [ARCH] absolute position embeddings only in the original model
            pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
            x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = GPTLanguageModel()
m = model.to(device)
# print the number of parameters in the model
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

best_val = float('inf')
with open(f'runs/{run_name}_log.csv', 'w') as logf:
    logf.write('step,train_loss,val_loss\n')

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        with open(f'runs/{run_name}_log.csv', 'a') as logf:
            logf.write(f"{iter},{losses['train']:.4f},{losses['val']:.4f}\n")
        if losses['val'] < best_val:
            best_val = losses['val']
            torch.save(model.state_dict(), f'runs/{run_name}_best.pt')

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(f'best val loss {best_val:.4f}')

# generate from the model
model.load_state_dict(torch.load(f'runs/{run_name}_best.pt'))
context = torch.full((1, 1), stoi['\n'], dtype=torch.long, device=device)
sample = decode(m.generate(context, max_new_tokens=500)[0].tolist())
print(sample)
open(f'runs/{run_name}_samples.txt', 'w').write(sample)