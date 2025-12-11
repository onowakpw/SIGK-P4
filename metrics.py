import torch

def voxelize(points: torch.Tensor, resolution: int = 32) -> torch.Tensor:
    """
    Zamienia chmurę punktów na siatkę zajętości 
    
    """

    normalized_points = (points + 1.0) / 2.0

    grid_indices = (normalized_points * (resolution - 1)).long()
    

    grid_indices = torch.clamp(grid_indices, min=0, max=resolution - 1)
    
    voxel_grid = torch.zeros((resolution, resolution, resolution), device=points.device)
    
    voxel_grid[grid_indices[:, 0], grid_indices[:, 1], grid_indices[:, 2]] = 1.0
    
    return voxel_grid

def compute_iou(pred_points: torch.Tensor, target_points: torch.Tensor, resolution: int = 32) -> float:
    """
    Oblicza IoU dla dwóch chmur punktów.  
    Wzór: IoU = Intersection /Union
    """
    # Wokselizacja obu chmur
    pred_grid = voxelize(pred_points, resolution)
    target_grid = voxelize(target_points, resolution)
    
    intersection = torch.sum(pred_grid * target_grid)
    
   
    union = torch.sum(torch.max(pred_grid, target_grid))
    
    if union == 0:
        return 0.0
        
    return (intersection / union).item()

def compute_dice(pred_points: torch.Tensor, target_points: torch.Tensor, resolution: int = 32) -> float:
    """
    Oblicza współczynnik Dice'a (F1 Score) dla dwóch chmur punktów.
    
    Wzór: Dice = 2 * |Intersection| / (|A| + |B|)
    """
    pred_grid = voxelize(pred_points, resolution)
    target_grid = voxelize(target_points, resolution)
    
    intersection = torch.sum(pred_grid * target_grid)
    
    # Liczba zajętych wokseli w każdym zbiorze
    cardinality_pred = torch.sum(pred_grid)
    cardinality_target = torch.sum(target_grid)
    
    denominator = cardinality_pred + cardinality_target
    
    if denominator == 0:
        return 0.0
        
    return (2.0 * intersection / denominator).item()

def compute_chamfer_metric(pred_points: torch.Tensor, target_points: torch.Tensor) -> float:
    """
    Oblicza Chamfer Distance jako metrykę (nie f. straty).
    Zwraca średnią odległość.
        """
    
    if pred_points.dim() == 2:
        pred_points = pred_points.unsqueeze(0)
    if target_points.dim() == 2:
        target_points = target_points.unsqueeze(0)

    # Obliczenie macierzy odległości
    dist = torch.cdist(pred_points, target_points) # (B, N_pred, N_tgt)
    
    # Minimum dla każdego punktu z P do T
    min_dist_p2t, _ = torch.min(dist, dim=2)
    
    # Minimum dla każdego punktu z T do P
    min_dist_t2p, _ = torch.min(dist, dim=1)
    
    # Średnia z obu stron bo symetryczna metryka
    chamfer_dist = torch.mean(min_dist_p2t) + torch.mean(min_dist_t2p)
    
    return chamfer_dist.item()