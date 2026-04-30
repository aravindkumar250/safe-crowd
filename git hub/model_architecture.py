import torch
import torch.nn as nn
import timm

class CrowdSwinTransformer(nn.Module):

    def __init__(self):
        super(CrowdSwinTransformer, self).__init__()

        self.backbone = timm.create_model(
            'swin_tiny_patch4_window7_224',
            pretrained=False,
            features_only=True
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(768,256,2,2),
            nn.ReLU(),
            nn.ConvTranspose2d(256,128,2,2),
            nn.ReLU(),
            nn.ConvTranspose2d(128,64,4,4),
            nn.ReLU(),
            nn.ConvTranspose2d(64,32,2,2),
            nn.Conv2d(32,1,1)
        )

        self.regressor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(768,1)
        )

    def forward(self,x):

        feats = self.backbone(x)

        last_feat = feats[-1]

        last_feat = last_feat.permute(0,3,1,2)

        density_map = self.decoder(last_feat)

        count = self.regressor(last_feat)

        return density_map,count