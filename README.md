# Sparse Autoencoder Visualization

A visualization tool that shows how a sparse autoencoder 
works on the MNIST dataset. The idea is simple — instead 
of just training a model and looking at accuracy, this app 
lets you actually see what's happening inside the network.

## What it does

- Shows how the network compresses and reconstructs 
  handwritten digits
- Visualizes which neurons activate for different inputs
- Tracks dead neurons — neurons that never fire for 
  a given image
- Sparsity control — you can adjust how sparse the 
  hidden layer is and see the effect in real time
- Digit interpolation — blend two digits together 
  through the latent space and watch the image morph smoothly

## How to run

Clone the repo:
git clone https://github.com/vbhumi67-web/sparse-autoencoder.git

Install requirements:
pip install -r requirements.txt

Train the model:
python model.py

Run the app:
streamlit run app.py

## Live demo

[Click here to try it] (https://sparse-autoencoder.streamlit.app/)
