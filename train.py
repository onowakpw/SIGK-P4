import argparse
import torch
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt  

from model import VectorFieldNet
from dataloader import MeshDataset
from loss import ChamferLoss
from config import SOURCE_PATH, TARGET_PATH, CHECKPOINTS_PATH

def parse_args():
    parser = argparse.ArgumentParser(description="Trenowanie pola wektorowego dla deformacji 3D")
    
    parser.add_argument('--source', type=str, default=SOURCE_PATH, help="Ścieżka do pliku obiektu źródłowego (.obji)")
    parser.add_argument('--target', type=str, default=TARGET_PATH, help="Ścieżka do pliku obiektu docelowego (.obj)")
    parser.add_argument('--output', type=str, default=CHECKPOINTS_PATH, help="Ścieżka do zapisu wag modelu (.pth)")
    
    parser.add_argument('--epochs', type=int, default=2000, help="Liczba epok")
    parser.add_argument('--lr', type=float, default=1e-3, help="learning rate")
    parser.add_argument('--points', type=int, default=2048, help="Liczba punktów w chmurze")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    return parser.parse_args()

def train(args):
    device = torch.device(args.device)
    print(f"Uruchamianie treningu na urządzeniu: {device}")
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Wczytywanie i normalizacja danych...")
    source_dataset = MeshDataset(args.source, num_samples=args.points, epoch_size=1)
    target_dataset = MeshDataset(args.target, num_samples=args.points, epoch_size=1)
    
    source_loader = DataLoader(source_dataset, batch_size=1, shuffle=True)
    target_loader = DataLoader(target_dataset, batch_size=1, shuffle=True)

    model = VectorFieldNet(hidden_dim=128).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = ChamferLoss()

    model.train()
    print(f"Rozpoczynanie treningu na {args.epochs} epok...")

    loss_history = []
    best_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        source_cloud = next(iter(source_loader)).to(device)
        target_cloud = next(iter(target_loader)).to(device)

        optimizer.zero_grad()

        deformed_cloud = model.deform(source_cloud)

        loss = criterion(deformed_cloud, target_cloud)

        loss.backward()
        optimizer.step()

        current_loss = loss.item()
        loss_history.append(current_loss)

        # Zapisywanie najlepszego modelu gdy strata najnizsza
        if current_loss < best_loss:
            best_loss = current_loss
            best_path = output_path.parent / f"{output_path.stem}{output_path.suffix}"
            torch.save(model.state_dict(), best_path)

        if epoch % 100 == 0 or epoch == 1:
            print(f"Epoka [{epoch}/{args.epochs}] Loss: {current_loss:.6f}")
            
            if epoch % 100 == 0:
                ckpt_path = output_path.parent / f"{output_path.stem}_ep{epoch}{output_path.suffix}"
                torch.save(model.state_dict(), ckpt_path)

    torch.save(model.state_dict(), output_path)
    print(f"Model końcowy zapisany w: {output_path}")
    print(f"Najlepszy model (Loss: {best_loss:.6f}) zapisany jako: *.pth")

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, args.epochs + 1), loss_history, label='Chamfer Loss')
    plt.xlabel('Epoka')
    plt.ylabel('Loss')
    plt.title(f'Przebieg treningu: {output_path.stem}')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.legend()
    plt.yscale('log') # Skala logarytmiczna dla małych loss
    
    plot_path = output_path.parent / f"{output_path.stem}_loss.png"
    plt.savefig(plot_path)
    print(f"Wykres straty zapisany w: {plot_path}")

if __name__ == "__main__":
    args = parse_args()
    train(args)