import argparse
import matplotlib.pyplot as plt
from pathlib import Path

from dataloader import MeshDataset
from config import TARGET_PATH

def parse_args():
    parser = argparse.ArgumentParser(description="podgląd pliku 3D (znormalizowanego)")
    
    # Domyślnie pokazujemy Teapot (Target)
    parser.add_argument('--file', type=str, default=f'{TARGET_PATH}teapot.obj', 
                        help="Ścieżka do pliku .obj/.ply")
    parser.add_argument('--points', type=int, default=2048, 
                        help="Liczba punktów do próbkowania")
    
    return parser.parse_args()

def main(args):
    print(f"Wczytywanie pliku: {args.file}")
    
    if not Path(args.file).exists():
        print(f"BŁĄD: Plik {args.file} nie istnieje")
        return

  
    try:
        ds = MeshDataset(args.file, num_samples=args.points, epoch_size=1)
        points = ds[0] 
    except Exception as e:
        print(f"Nie udało się wczytać geometrii: {e}")
        return

    points = points.numpy()
    
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    xs, ys, zs = points[:, 0], points[:, 1], points[:, 2]
    
    ax.scatter(xs, ys, zs, c=zs, cmap='viridis', s=2, alpha=0.6)
    
    ax.set_title(f"Podgląd: {Path(args.file).name}")
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    
    print("Wyświetlanie okna...")
    plt.show()

# py -m preview
# python -m src.preview --file modele/bunny.obj
if __name__ == "__main__":
    args = parse_args()
    main(args)