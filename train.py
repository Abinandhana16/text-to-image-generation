import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from cgan import Generator, Discriminator, weights_init

def get_dataloader(data_dir, batch_size=64, img_size=64):
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    return dataloader, dataset.classes

def train(epochs=50, data_dir="dataset", batch_size=64, latent_dim=100, lr=0.0002):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    dataloader, classes = get_dataloader(data_dir, batch_size)
    num_classes = len(classes)
    print(f"Classes found: {classes} (Total {num_classes})")

    # Initialize models
    netG = Generator(num_classes, latent_dim).to(device)
    netD = Discriminator(num_classes).to(device)
    
    netG.apply(weights_init)
    netD.apply(weights_init)

    # Loss and optimizers
    criterion = nn.BCELoss()
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))

    print("Starting Training Loop...")
    for epoch in range(epochs):
        for i, (data, labels) in enumerate(dataloader):
            # Move data to device
            real_data = data.to(device)
            labels = labels.to(device)
            current_batch_size = real_data.size(0)
            
            # Create real and fake labels for loss
            real_target = torch.ones(current_batch_size, 1, 1, 1, device=device)
            fake_target = torch.zeros(current_batch_size, 1, 1, 1, device=device)
            
            # =========================
            # Update Discriminator
            # =========================
            netD.zero_grad()
            
            # 1. Train with real data
            output_real = netD(real_data, labels)
            errD_real = criterion(output_real, real_target)
            errD_real.backward()
            
            # 2. Train with fake data
            noise = torch.randn(current_batch_size, latent_dim, 1, 1, device=device)
            fake_data = netG(noise, labels)
            output_fake = netD(fake_data.detach(), labels) # detach to avoid computing gradients for Generator
            errD_fake = criterion(output_fake, fake_target)
            errD_fake.backward()
            
            optimizerD.step()
            errD = errD_real + errD_fake
            
            # =========================
            # Update Generator
            # =========================
            netG.zero_grad()
            output = netD(fake_data, labels)
            # Generator wants discriminator to think fake is real
            errG = criterion(output, real_target)
            errG.backward()
            optimizerG.step()
            
            if i % 10 == 0:
                print(f"[{epoch+1}/{epochs}][{i}/{len(dataloader)}] "
                      f"Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f}")

    # Save model
    os.makedirs("models", exist_ok=True)
    torch.save(netG.state_dict(), "models/generator.pth")
    # Save classes map
    with open("models/classes.txt", "w") as f:
        f.write("\n".join(classes))
    print("Training Complete. Generator model saved to 'models/generator.pth'.")

if __name__ == '__main__':
    train(epochs=10) # Using 10 epochs for quick demonstration
