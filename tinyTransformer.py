# -*- coding: utf-8 -*-
"""
Created on Mon Sep 29 11:49:43 2025

@author: USER
"""

# tiny_transformer.py
import torch
import torch.nn as nn
import torch.optim as optim

# ============================================================
# 1️⃣ Vocabulary
# ============================================================
vocab = {
    "<PAD>": 0,
    "<BOS>": 1,
    "<EOS>": 2,
    "hello": 3,
    "world": 4
}
id_to_word = {idx: tok for tok, idx in vocab.items()}
vocab_size = len(vocab)

# ============================================================
# 2️⃣ Example Data (batch = 1)
# ============================================================
# Source: <BOS> hello world <EOS>
src = torch.tensor([[1, 3, 4, 2]])

# Target input: what we feed to the decoder (starts with <BOS>)
tgt_in = torch.tensor([[1, 3, 4]])  # <BOS> hello world

# Target output: what we want the model to predict
tgt_out = torch.tensor([[3, 4, 2]])  # hello world <EOS>

# ============================================================
# 3️⃣ Tiny Transformer Model
# ============================================================
class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=16, nhead=2, num_layers=1, max_len=10):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc = nn.Parameter(torch.zeros(1, max_len, d_model))  # simple learned pos enc
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            batch_first=True
        )
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt):
        src_emb = self.embedding(src) + self.pos_enc[:, :src.size(1), :]
        tgt_emb = self.embedding(tgt) + self.pos_enc[:, :tgt.size(1), :]
        out = self.transformer(src_emb, tgt_emb)
        logits = self.fc_out(out)
        return logits

# ============================================================
# 4️⃣ Training Setup
# ============================================================
model = TinyTransformer(vocab_size)
criterion = nn.CrossEntropyLoss(ignore_index=vocab["<PAD>"])
optimizer = optim.Adam(model.parameters(), lr=0.01)

# ============================================================
# 5️⃣ Training Loop
# ============================================================
num_epochs = 300
for epoch in range(1, num_epochs+1):
    model.train()
    optimizer.zero_grad()

    logits = model(src, tgt_in)  # (1, tgt_seq_len, vocab_size)
    # Reshape for loss: (batch*tgt_seq_len, vocab_size)
    logits_flat = logits.view(-1, vocab_size)
    targets_flat = tgt_out.view(-1)

    loss = criterion(logits_flat, targets_flat)
    loss.backward()
    optimizer.step()

    if epoch % 50 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | Loss: {loss.item():.4f}")

# ============================================================
# 6️⃣ Testing / Decoding
# ============================================================
model.eval()
with torch.no_grad():
    test_input = torch.tensor([[1]])  # Start with <BOS>
    decoded_ids = [1]  # BOS

    for _ in range(5):  # max length
        logits = model(src, test_input)
        probs = torch.softmax(logits[:, -1, :], dim=-1)  # last token distribution
        next_id = torch.argmax(probs, dim=-1).item()
        decoded_ids.append(next_id)

        if next_id == vocab["<EOS>"]:
            break

        test_input = torch.cat([test_input, torch.tensor([[next_id]])], dim=1)

# Convert IDs to tokens
decoded_tokens = [id_to_word[i] for i in decoded_ids]
print("\nPredicted IDs:   ", decoded_ids)
print("Predicted Tokens:", decoded_tokens)

"""
%runfile 
Reloaded modules: torch.ops, torch.classes, my_transformer
Epoch   1 | Loss: 1.7332
Epoch  50 | Loss: 0.0055
Epoch 100 | Loss: 0.0018
Epoch 150 | Loss: 0.0015
Epoch 200 | Loss: 0.0006
Epoch 250 | Loss: 0.0007
Epoch 300 | Loss: 0.0005

Predicted IDs:    [1, 3, 4, 2]
Predicted Tokens: ['<BOS>', 'hello', 'world', '<EOS>']
"""