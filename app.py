import torch
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets, transforms
from architecture import SparseAutoencoder

@st.cache_resource
def load_model():
    model = SparseAutoencoder()
    checkpoint = torch.load('autoencoder.pth')
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, checkpoint['loss_history']

@st.cache_resource  
def load_data():
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    return dataset

model , loss_history = load_model()
dataset = load_data()

st.title("Sparse Autoencoder Visualization")
st.write("Visualizing how a sparse autoencoder learns MNIST digits")

lambda_val = st.slider(
    "Sparsity (λ)", 
    min_value=0.0, 
    max_value=0.01, 
    value=0.001, 
    step=0.0001, # slider step for finer control
    format="%.4f"
)
digit = st.selectbox("Select a digit to visualize", list(range(10)))

for i in range(len(dataset)):
    image, label = dataset[i]
    if label == digit:
        selected_image = image
        selected_label = label
        break

image_tensor = selected_image.view(1, 784)

with torch.no_grad(): # no need to calculate gradients for visualization
    reconstructed, h = model(image_tensor)

original_img = selected_image.squeeze().numpy()
reconstructed_img = reconstructed.view(28, 28).detach().numpy()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Original")
    fig1, ax1 = plt.subplots()
    ax1.imshow(original_img, cmap='gray')
    ax1.axis('off')
    st.pyplot(fig1)

with col2:
    st.subheader("Reconstructed")
    fig2, ax2 = plt.subplots()
    ax2.imshow(reconstructed_img, cmap='gray')
    ax2.axis('off')
    st.pyplot(fig2)

st.subheader("Neuron Activations")

h_numpy = h.detach().numpy().flatten()

dead_neurons = np.sum(h_numpy == 0)
active_neurons = 128 - dead_neurons

st.write(f"Active neurons: {active_neurons} / 128")
st.write(f"Dead neurons: {dead_neurons} / 128")

top_neurons = np.argsort(h_numpy)[-5:][::-1]
st.write(f"Top 5 active neurons: {', '.join(map(str, top_neurons))}")
fig3, ax3 = plt.subplots(figsize=(10, 2))
ax3.bar(range(128), h_numpy, color=['red' if x == 0 else 'blue' for x in h_numpy])
ax3.set_xlabel("Neuron index")
ax3.set_ylabel("Activation value")
ax3.set_title("Hidden layer activations (blue=active, red=dead)")
st.pyplot(fig3)

st.subheader("Training Loss Curve")

fig4, ax4 = plt.subplots()
ax4.plot(range(1, len(loss_history)+1), loss_history, 
         color='blue', marker='o', linewidth=1)
ax4.set_xlabel("Epoch")
ax4.set_ylabel("Loss")
ax4.set_title("Training Loss over Epochs")
ax4.grid(True)
st.pyplot(fig4)

st.subheader("Digit Interpolation")
st.write("Blend two digits together through latent space")

col3, col4 = st.columns(2)
with col3:
    digit_a = st.selectbox("First digit", list(range(10)), key="digit_a")
with col4:
    digit_b = st.selectbox("Second digit", list(range(10)), 
                           index=7, key="digit_b")

t = st.slider("Blend", 0.0, 1.0, 0.5, 0.01)


def find_digit(dataset, digit):
    for i in range(len(dataset)):
        img, label = dataset[i]
        if label == digit:
            return img
    
img_a = find_digit(dataset, digit_a).view(1, 784)
img_b = find_digit(dataset, digit_b).view(1, 784)

with torch.no_grad():
    _, h_a = model(img_a)
    _, h_b = model(img_b)

h_blend = (1 - t) * h_a + t * h_b

with torch.no_grad():
    blended = model.decoder(h_blend)
    blended = torch.sigmoid(blended)

blended_img = blended.view(28, 28).detach().numpy()

fig6, ax6 = plt.subplots()
ax6.imshow(blended_img, cmap='gray')
ax6.axis('off')
ax6.set_title(f"Blend: {1-t:.1f}×{digit_a} + {t:.1f}×{digit_b}")
st.pyplot(fig6)