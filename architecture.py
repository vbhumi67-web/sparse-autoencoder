import torch
import torch.nn as nn

class SparseAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(784, 128)
        self.decoder = nn.Linear(128, 784)
    
    def forward(self, x):
        h = torch.relu(self.encoder(x))
        reconstructed = torch.sigmoid(self.decoder(h))
        return reconstructed, h