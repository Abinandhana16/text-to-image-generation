import os
import shutil
from PIL import Image
import numpy as np

def create_sample_dataset(base_dir="dataset"):
    """
    Creates a simple baseline dataset for categories including the admin group,
    using generated smooth color noise images. 
    """
    categories = {
        "cat": [200, 150, 100],     # Warm brownish
        "dog": [100, 150, 200],     # Blueish
        "flower": [200, 100, 200],  # Pinkish
        "admin": [100, 50, 150],    # Purplish
    }
    
    if os.path.exists(base_dir):
        print("Recreating dataset directory...")
        shutil.rmtree(base_dir)

    os.makedirs(base_dir)
    print(f"Creating sample dataset at {base_dir}...")
    
    for cat, color_center in categories.items():
        cat_dir = os.path.join(base_dir, cat)
        os.makedirs(cat_dir, exist_ok=True)
        
        # Create 50 sample images per category
        for i in range(50):
            # Create a 64x64 solid color image with some random Gaussian noise
            base_color = np.array(color_center, dtype=np.float32)
            noise = np.random.normal(loc=0, scale=30, size=(64, 64, 3))
            
            img_array = base_color + noise
            # Clip between 0 and 255 and convert to uint8
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)
            
            image = Image.fromarray(img_array)
            image.save(os.path.join(cat_dir, f"sample_{i}.jpg"))
            
    print("Sample dataset created successfully!")

if __name__ == '__main__':
    create_sample_dataset()
