import torch
import torch.nn as nn
import torch.nn.functional as F

class Discriminator48(nn.Module):
    """
    Conditional Discriminator for 48³ voxels
    """

    def __init__(self, text_dim=128):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv3d(1, 64, 4, 2, 1),   # 48 → 24
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(64, 128, 4, 2, 1), # 24 → 12
            nn.BatchNorm3d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(128, 256, 4, 2, 1), # 12 → 6
            nn.BatchNorm3d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(256, 512, 4, 2, 1), # 6 → 3
            nn.BatchNorm3d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.fc = nn.Linear(512 * 3 * 3 * 3 + text_dim, 1)

    def forward(self, voxel, text_embed):
        """
        voxel: (B, 1, 48, 48, 48)
        text_embed: (B, text_dim)
        """
        x = self.conv(voxel)
        x = x.view(x.size(0), -1)
        x = torch.cat([x, text_embed], dim=1)
        return self.fc(x)
