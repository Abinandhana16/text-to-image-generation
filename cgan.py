import os
import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, num_classes, latent_dim=100, channels=3, features=64):
        super(Generator, self).__init__()
        # Embedding for conditional label
        self.label_emb = nn.Embedding(num_classes, latent_dim)
        
        self.net = nn.Sequential(
            # Input is latent_dim * 2 because we concatenate noise and label embedding
            nn.ConvTranspose2d(latent_dim * 2, features * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(features * 8),
            nn.ReLU(True),
            # Size: (features*8) x 4 x 4
            
            nn.ConvTranspose2d(features * 8, features * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 4),
            nn.ReLU(True),
            # Size: (features*4) x 8 x 8
            
            nn.ConvTranspose2d(features * 4, features * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 2),
            nn.ReLU(True),
            # Size: (features*2) x 16 x 16
            
            nn.ConvTranspose2d(features * 2, features, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(True),
            # Size: (features) x 32 x 32
            
            nn.ConvTranspose2d(features, channels, 4, 2, 1, bias=False),
            nn.Tanh()
            # Size: channels x 64 x 64
        )

    def forward(self, noise, labels):
        # noise shape: (batch_size, latent_dim, 1, 1)
        # embedding shape: (batch_size, latent_dim)
        emb = self.label_emb(labels).unsqueeze(2).unsqueeze(3)
        # concatenate on the channel dimension
        x = torch.cat([noise, emb], dim=1)
        return self.net(x)

class Discriminator(nn.Module):
    def __init__(self, num_classes, channels=3, features=64):
        super(Discriminator, self).__init__()
        # Image size is 64x64, so label embedding should match the spatial dimensions
        # Or we can embed the label to a full (1, 64, 64) channel and concatenate with image
        self.label_emb = nn.Embedding(num_classes, 64 * 64)
        
        self.net = nn.Sequential(
            # Input channels = image channels + 1 (for label)
            nn.Conv2d(channels + 1, features, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # Size: (features) x 32 x 32
            
            nn.Conv2d(features, features * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # Size: (features*2) x 16 x 16
            
            nn.Conv2d(features * 2, features * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # Size: (features*4) x 8 x 8
            
            nn.Conv2d(features * 4, features * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # Size: (features*8) x 4 x 4
            
            nn.Conv2d(features * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
            # Size: 1 x 1 x 1
        )

    def forward(self, img, labels):
        # img shape: (batch_size, channels, 64, 64)
        emb = self.label_emb(labels).view(img.size(0), 1, 64, 64)
        x = torch.cat([img, emb], dim=1)
        return self.net(x)

# Simple weights initialization applied to models
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
