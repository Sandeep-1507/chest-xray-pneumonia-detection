
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0


class BaselineEfficientNetB0(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        self.model = efficientnet_b0(weights=None)

        in_features = self.model.classifier[1].in_features

        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = BaselineEfficientNetB0().to(device)

    print("Device:", device)
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    dummy_input = torch.randn(1, 3, 224, 224).to(device)

    with torch.no_grad():
        output = model(dummy_input)

    print("Output shape:", output.shape)
    print("Improved EfficientNet-B0 created successfully.")
