import torch
import torch.nn as nn
import torch.nn.functional as F

class Generator48(nn.Module):
    """
    Conditional 3D Generator
    Output: (B, 1, 48, 48, 48)
    """

    def __init__(self, noise_dim=128, text_dim=128):
        super().__init__()

        self.fc = nn.Linear(noise_dim + text_dim, 512 * 6 * 6 * 6)

        self.net = nn.Sequential(
            nn.BatchNorm3d(512),

            nn.ConvTranspose3d(512, 256, 4, 2, 1),  # 6 → 12
            nn.BatchNorm3d(256),
            nn.ReLU(True),

            nn.ConvTranspose3d(256, 128, 4, 2, 1),  # 12 → 24
            nn.BatchNorm3d(128),
            nn.ReLU(True),

            nn.ConvTranspose3d(128, 64, 4, 2, 1),   # 24 → 48
            nn.BatchNorm3d(64),
            nn.ReLU(True),

            nn.Conv3d(64, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, noise, text_embed):
        """
        noise: (B, noise_dim)
        text_embed: (B, text_dim)
        """
        x = torch.cat([noise, text_embed], dim=1)
        x = self.fc(x)
        x = x.view(-1, 512, 6, 6, 6)
        return self.net(x)
