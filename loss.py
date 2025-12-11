import torch
import torch.nn as nn

class ChamferLoss(nn.Module):
    """
    Implementacja Chamfer Distance LOSS dla chmur punktów 3D.
    """
    def __init__(self):
        super(ChamferLoss, self).__init__()

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Oblicza stratę Chamfera między dwiema chmurami punktów.
        """
        # "każdy z każdym"
        dist_matrix = torch.cdist(source, target, p=2)

        # Source -> Target
        min_dist_s2t, _ = torch.min(dist_matrix, dim=2)
        
        loss_s2t = torch.mean(min_dist_s2t ** 2)

        # Target -> Source
        min_dist_t2s, _ = torch.min(dist_matrix, dim=1)
        
        loss_t2s = torch.mean(min_dist_t2s ** 2)

        return loss_s2t + loss_t2s