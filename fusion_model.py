
import torch
import torch.nn as nn

from baseline_model import BaselineEfficientNetB0


class FusionPneumoniaModel(nn.Module):

    def __init__(self, checkpoint_path, clinical_input_dim=3):

        super().__init__()

        self.image_model = BaselineEfficientNetB0(num_classes=2)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu"
        )

        self.image_model.load_state_dict(checkpoint)

        self.image_model.model.classifier = nn.Identity()

        self.clinical_model = nn.Sequential(
            nn.Linear(clinical_input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 32),
            nn.ReLU()
        )

        self.fusion_classifier = nn.Sequential(
            nn.Linear(1280 + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 2)
        )

    def forward(self, images, clinical_data):

        image_features = self.image_model.model(images)

        clinical_features = self.clinical_model(clinical_data)

        combined_features = torch.cat(
            (image_features, clinical_features),
            dim=1
        )

        output = self.fusion_classifier(combined_features)

        return output


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = (
        "outputs/models/nih_improved_efficientnet_b0.pth"
    )

    print("Loading fusion model...")

    model = FusionPneumoniaModel(
        checkpoint_path=checkpoint_path,
        clinical_input_dim=1
    ).to(device)

    image = torch.randn(
        2, 3, 224, 224
    ).to(device)

    clinical = torch.randn(
        2, 1
    ).to(device)

    output = model(image, clinical)

    print("\n========== FUSION MODEL TEST ==========")

    print("Device:", device)
    print("Image input shape:", image.shape)
    print("Clinical input shape:", clinical.shape)
    print("Output shape:", output.shape)

    print("\nFusion model created successfully!")
