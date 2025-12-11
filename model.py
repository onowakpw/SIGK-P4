import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorFieldNet(nn.Module):
    """
    Sieć MLP aproksymująca pole wektorowe deformacji 3D.
    Mapuje współrzędne wejściowe (x, y, z) na wektor przesunięcia (dx, dy, dz).
    """
    def __init__(self, hidden_dim: int = 128):
        super(VectorFieldNet, self).__init__()
        
        self.layer1 = nn.Linear(3, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        self.layer2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim * 2)
        
        self.layer3 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        
        self.layer4 = nn.Linear(hidden_dim, 3)
        
        self._init_weights()

    def _init_weights(self):
        for m in [self.layer1, self.layer2, self.layer3]:
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        
        nn.init.normal_(self.layer4.weight, mean=0.0, std=1e-5)
        nn.init.constant_(self.layer4.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_points, coords = x.shape
        x = x.view(-1, 3)
        
        x = F.relu(self.bn1(self.layer1(x)))
        x = F.relu(self.bn2(self.layer2(x)))
        x = F.relu(self.bn3(self.layer3(x)))
        
        displacement = self.layer4(x)
        
        return displacement.view(batch_size, num_points, 3)

    def deform(self, x: torch.Tensor, t: float = 1.0) -> torch.Tensor:
        displacement = self.forward(x)
        return x + (displacement * t)