import trimesh
import torch
import numpy as np
from torch.utils.data import Dataset

class Normalizer:
    def __init__(self):
        self.centroid = None
        self.scale = None

    def fit_transform(self, points: np.ndarray) -> np.ndarray:
        self.centroid = np.mean(points, axis=0)
        centered_points = points - self.centroid

        distances = np.linalg.norm(centered_points, axis=1)
        self.scale = np.max(distances)

        if self.scale == 0:
            self.scale = 1.0

        normalized_points = centered_points / self.scale
        return normalized_points.astype(np.float32)

    def inverse_transform(self, points: np.ndarray) -> np.ndarray:
        """
        przywraca oryginalną skalę i pozycję.
        """
        if self.centroid is None or self.scale is None:
            raise ValueError("brak fit.")
        
        return (points * self.scale) + self.centroid


class MeshDataset(Dataset):
    def __init__(self, mesh_path: str, num_samples: int = 2048, epoch_size: int = 1024):
        self.mesh_path = mesh_path
        self.num_samples = num_samples
        self.epoch_size = epoch_size
        self.normalizer = Normalizer()
        
        self.mesh = self._load_mesh(mesh_path)
        
        self.normalizer.fit_transform(self.mesh.vertices)
        
        print(f"Loaded {mesh_path}. Centroid: {self.normalizer.centroid}, Scale: {self.normalizer.scale}")

    def _load_mesh(self, path: str) -> trimesh.Trimesh:
        try:
            return trimesh.load(path, force='mesh')
        except Exception as e:
            raise RuntimeError(f"Nie udało się wczytać siatki z {path}: {e}")

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, idx) -> torch.Tensor:
        points, _ = trimesh.sample.sample_surface(self.mesh, self.num_samples)
        
        points = points - self.normalizer.centroid
        points = points / self.normalizer.scale
        
        return torch.from_numpy(points.astype(np.float32))