"""Test rapido della forward pass del modello."""

import torch

from model import ProteinDistanceModel


MAX_LEN = 256
BATCH_SIZE = 2

model = ProteinDistanceModel(max_len=MAX_LEN)
x = torch.randint(0, 21, (BATCH_SIZE, MAX_LEN))

with torch.no_grad():
    output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Valore minimo predetto:", output.min().item())
print("Valore massimo predetto:", output.max().item())
