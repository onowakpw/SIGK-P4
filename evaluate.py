import argparse
import torch
import pandas as pd
from pathlib import Path
import numpy as np

from model import VectorFieldNet
from dataloader import MeshDataset
from metrics import compute_iou, compute_dice, compute_chamfer_metric
from config import SOURCE_PATH, TARGET_PATH, CHECKPOINTS_PATH

def parse_args():
    parser = argparse.ArgumentParser(description="Ewaluacja modelu/metryki")

    # Argumenty z domyślnymi wartościami z config.py
    parser.add_argument('--source', type=str, default=f'{SOURCE_PATH}bunny.obj',
                        help="Ścieżka do pliku obiektu źródłowego")
    parser.add_argument('--target', type=str, default=f'{TARGET_PATH}teapot.obj',
                        help="Ścieżka do pliku obiektu docelowego")
    parser.add_argument('--model', type=str, default=f'{CHECKPOINTS_PATH}bunny_flow.pth',
                        help="Ścieżka do pliku z wagami")
    
    # Parametry ewaluacji
    parser.add_argument('--points', type=int, default=4096, 
                        help="Liczba punktów do próbkowania")
    parser.add_argument('--resolution', type=int, default=32, 
                        help="Rozdzielczosc siatki wokseli do obliczania IoU/Dice")
    parser.add_argument('--save_csv', type=str, default='evaluation_results.csv',
                        help="Plik wyjściowy z wynikami")
    
    return parser.parse_args()

def evaluate(args):
    torch.manual_seed(42) #taki sam seed zawsze wszędzie
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Uruchamianie ewaluacji na: {device}")

    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Wczytywanie danych...")
    try:
        source_ds = MeshDataset(args.source, num_samples=args.points, epoch_size=1)
        target_ds = MeshDataset(args.target, num_samples=args.points, epoch_size=1)
    except Exception as e:
        print(f"Błąd podczas wczytywania plików: {e}")
        return

    # Pobranie danych (dodanie wymiaru batcha dla modelu: 1, N, 3)
    source_cloud = source_ds[0].unsqueeze(0).to(device)
    target_cloud = target_ds[0].unsqueeze(0).to(device)

    print(f"Wczytywanie modelu: {args.model}")
    model = VectorFieldNet(hidden_dim=128).to(device)
    
    if not Path(args.model).exists():
        print(f"Plik modelu {args.model} nie istnieje.")
        return

    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()

    #  Inferencja
    print("Przeprowadzanie deformacji...")
    with torch.no_grad():
        # model.deform zwraca: source + displacement
        deformed_cloud = model.deform(source_cloud)

    pred_points = deformed_cloud.squeeze(0)
    gt_points = target_cloud.squeeze(0)

    print(f"Obliczanie metryk (rozdzielczość siatki: {args.resolution})...")
    
    chamfer = compute_chamfer_metric(pred_points, gt_points)
    iou = compute_iou(pred_points, gt_points, resolution=args.resolution)
    dice = compute_dice(pred_points, gt_points, resolution=args.resolution)

    results = {
        "Model": [Path(args.model).name],
        "Source": [Path(args.source).name],
        "Target": [Path(args.target).name],
        "Chamfer Dist": [f"{chamfer:.6f}"],
        "IoU": [f"{iou:.4f}"],
        "Dice": [f"{dice:.4f}"],
        "Resolution": [args.resolution],
        "Points": [args.points]
    }

    df = pd.DataFrame(results)
    
    print("WYNIKI EWALUACJI")
    print(df.to_string(index=False))

    # Zapis do CSV (append jeśli plik istnieje)
    output_path = Path(args.save_csv)
    write_header = not output_path.exists()
    
    df.to_csv(output_path, mode='a', header=write_header, index=False)
    print(f"Wyniki dopisane do pliku: {output_path}")

if __name__ == "__main__":
    args = parse_args()
    evaluate(args)