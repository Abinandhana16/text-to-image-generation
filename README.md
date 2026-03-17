# Simple Conditional GAN for Text-to-Image Generation

This project implements a basic Conditional GAN (cGAN) using PyTorch and provides a nice Streamlit user interface to interact with the trained generator.

## Structure

- `dataset_setup.py`: Generates a small dummy dataset of synthetic "cat", "dog", and "flower" noise images if no dataset is provided.
- `cgan.py`: The core PyTorch code containing the Generator and Discriminator classes.
- `train.py`: Script to train the CGAN on the local dataset.
- `app.py`: Streamlit frontend code that offers a simple text-to-image interface.
- `requirements.txt`: Python dependencies.

## Dataset Format

To train your own model, organize your data exactly like `torchvision.datasets.ImageFolder` expects. We use 64x64 resolution images.

```
dataset/
├── cat/
│   ├── img1.jpg
│   └── img2.jpg
├── dog/
│   ├── dog1.jpg
│   └── dog2.jpg
└── flower/
    ├── lotus.jpg
    └── rose.jpg
```
*Note: If `dataset/` is missing, `dataset_setup.py` will generate this structure with dummy images just to make the project instantly runnable.*

## Instructions to Run

1. **Install requirements**:
   Ensure you have Python 3.8+ installed. From the terminal, install the necessary dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare the dataset**:
   You can either structure your real image dataset as shown above, or run the custom script to generate dummy sample testing data:
   ```bash
   python dataset_setup.py
   ```

3. **Train the Model**:
   Train the GAN. This might take some time on CPU, ideally run on a CUDA-enabled GPU. Note that GANs require large datasets and many epochs to generate realistic images.
   ```bash
   python train.py
   ```
   *(By default, this runs for 10 epochs. You can edit `train.py` to add more epochs for better results!)*

4. **Run the Streamlit Frontend**:
   Once training concludes, a `generator.pth` and `classes.txt` file will be saved in the `models/` directory. Run the app:
   ```bash
   streamlit run app.py
   ```
   A browser window will pop up. Enter a label (like "cat", "dog", or "flower") and click to generate!
