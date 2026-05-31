import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from architecture import SparseAutoencoder

transform = transforms.Compose([
    transforms.ToTensor()
])

dataset = datasets.MNIST(
    root='./data', 
    train=True, 
    download=True, 
    transform=transform
)

dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

model = SparseAutoencoder()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

num_epochs = 10
lambda_val = 0.001

loss_history = []

for epoch in range(num_epochs):
    total_loss = 0
    
    for batch in dataloader:
        images, _ = batch # labels non needed
        images = images.view(-1, 784)
        
        reconstructed, h = model(images)
        
        mse_loss = criterion(reconstructed, images)
        sparsity_loss = lambda_val * torch.mean(torch.abs(h))
        loss = mse_loss + sparsity_loss
        
        optimizer.zero_grad()  # clear gradients
        loss.backward()  # calculate new grad
        optimizer.step() 
        
        total_loss += loss.item()
        
    epoch_loss = total_loss / len(dataloader)
    loss_history.append(epoch_loss)
    
    print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")



torch.save({
    'model_state': model.state_dict(),
    'loss_history': loss_history
}, 'autoencoder.pth')
print("Model saved!")