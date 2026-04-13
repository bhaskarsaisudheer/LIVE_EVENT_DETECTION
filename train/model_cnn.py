import torch
import torch.nn as nn
import torch.nn.functional as F

class SmallAudioCNN(nn.Module):
    """
    Small CNN for UrbanSound8K audio classification.
    Input: (batch_size, 1, n_mels, n_frames) 
    For 4s audio @ 16kHz with hop_length=256: (batch_size, 1, 64, ~251)
    """
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        
        # Convolutional layers
        # Input: (1, 64, ~251)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2))  # -> (32, 32, ~125)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 2))  # -> (64, 16, ~62)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 2))  # -> (128, 8, ~31)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=(3, 3), padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Global Average Pooling - solves the dimension problem!
        self.global_pool = nn.AdaptiveAvgPool2d(1)  # -> (256, 1, 1)
        
        # Classifier
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        Args:
            x: Input tensor of shape (batch_size, 1, n_mels, n_frames)
        Returns:
            logits: Output tensor of shape (batch_size, num_classes)
        """
        # Convolutional feature extraction
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = F.relu(self.bn4(self.conv4(x)))
        
        # Global pooling -> (batch_size, 256, 1, 1)
        x = self.global_pool(x)
        
        # Flatten -> (batch_size, 256)
        x = x.view(x.size(0), -1)
        
        # Classification
        x = self.dropout(x)
        x = self.fc(x)
        
        return x
    
    def get_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature maps before global pooling (useful for visualization)
        """
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = F.relu(self.bn4(self.conv4(x)))
        return x


# Test function to verify model works with real data shapes
def test_model():
    """Test the model with expected input dimensions"""
    model = SmallAudioCNN(num_classes=10)
    
    # Test with realistic input size for 4s audio
    # 4s @ 16kHz with hop_length=256 gives ~251 time frames
    test_input = torch.randn(2, 1, 64, 251)  # batch_size=2
    
    print(f"Input shape: {test_input.shape}")
    
    output = model(test_input)
    print(f"Output shape: {output.shape}")
    
    # Should be (2, 10) for batch_size=2, num_classes=10
    assert output.shape == (2, 10), f"Expected (2, 10), got {output.shape}"
    print("✅ Model test passed!")
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")


if __name__ == "__main__":
    test_model()