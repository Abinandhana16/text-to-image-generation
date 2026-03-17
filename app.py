import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
from cgan import Generator

st.set_page_config(page_title="cGAN Text-to-Image", layout="centered")

# ==========================================
# UI and Styling (Premium Aesthetics)
# ==========================================
st.markdown("""
<style>
    .main {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    .stTextInput>div>div>input {
        background-color: #161b22;
        color: #ffffff;
        border: 1px solid #30363d;
        border-radius: 8px;
    }
    .stButton>button {
        background: linear-gradient(135deg, #1f6feb, #238636);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: transform 0.2s, opacity 0.2s;
    }
    .stButton>button:hover {
        opacity: 0.9;
        transform: scale(1.02);
    }
    .title-text {
        text-align: center;
        background: -webkit-linear-gradient(45deg, #58a6ff, #3fb950);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3em;
        padding-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='title-text'>Text to Image Generator (cGAN)</h1>", unsafe_allow_html=True)
st.markdown("Enter a simple text label (e.g., **cat**, **dog**, **flower**) to generate a completely new image conditioned on that label, based on our Conditional GAN model.", unsafe_allow_html=True)

# ==========================================
# Helpers for Model Inference
# ==========================================
@st.cache_resource
def load_classes():
    classes_path = "models/classes.txt"
    if os.path.exists(classes_path):
        with open(classes_path, "r") as f:
            classes = [line.strip() for line in f.readlines()]
        return classes
    else:
        # Default fallback if no training has happened
        return ["cat", "dog", "flower"]

@st.cache_resource
def load_generator(num_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    netG = Generator(num_classes=num_classes, latent_dim=100)
    
    model_path = "models/generator.pth"
    if os.path.exists(model_path):
        netG.load_state_dict(torch.load(model_path, map_location=device))
        valid_model = True
    else:
        # If not trained, standard random init applies
        valid_model = False
        
    netG.to(device)
    netG.eval()
    return netG, device, valid_model

# Load context
classes = load_classes()
netG, device, is_trained = load_generator(len(classes))

if not is_trained:
    st.warning("⚠️ **Trained Model Not Found!** We're loading an untrained Generator. The output will be pure noise. Run `python train.py` first to train the model on your dataset.")

# ==========================================
# User Interaction
# ==========================================
prompt = st.text_input("Enter Label:", placeholder=f"Available options: {', '.join(classes)}")

if st.button("Generate Image"):
    if not prompt:
        st.error("Please enter a label!")
    else:
        # Attempt to map prompt to label index (ignoring case)
        prompt_lower = prompt.lower().strip()
        
        try:
            label_idx = classes.index(prompt_lower)
        except ValueError:
            st.error(f"Class '{prompt}' not found. Please choose from: {', '.join(classes)}")
            st.stop()
        
        with st.spinner("Generating AI Art..."):
            # 1. Prepare conditional label
            label_tensor = torch.tensor([label_idx], dtype=torch.long, device=device)
            # 2. Sample random noise for latent space
            noise = torch.randn(1, 100, 1, 1, device=device)
            
            # 3. Generate fake image using Generator
            with torch.no_grad():
                fake_image = netG(noise, label_tensor)
            
            # 4. Post-process the tensor to an Image
            # Shape is (1, 3, 64, 64), domain [-1, 1]
            img_tensor = fake_image.squeeze(0).cpu()
            # Un-normalize: [-1, 1] -> [0, 1] -> [0, 255]
            img_tensor = (img_tensor + 1) / 2.0
            img_tensor = torch.clamp(img_tensor, 0, 1)
            img_np = img_tensor.permute(1, 2, 0).numpy() # (64, 64, 3)
            img_uint8 = (img_np * 255).astype(np.uint8)
            
            image_pil = Image.fromarray(img_uint8)
            
            st.success(f"Generated Image for '{prompt}'")
            # Using use_column_width but also a custom sizing structure to look nice
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                # scale up the 64x64 image roughly 4x so it looks clearer 
                st.image(image_pil, caption=f"GAN Output: {prompt.capitalize()}", use_container_width=True)
