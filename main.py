import argparse
import subprocess
import sys
import os
from config import SOURCE_PATH, TARGET_PATH, CHECKPOINTS_PATH

def run_command(command, description):
    print(f"START: {description}")
    print(f"CMD: {' '.join(command)}")
    
    try:
        subprocess.run(command, check=True)
        print(f"\nZakończono: {description}")
    except subprocess.CalledProcessError as e:
        print(f"\n[BŁĄD] : {description}")
        sys.exit(1)

def run_pipeline(obj_name, target_name, epochs, skip_train=False, generalization_test=False, model_name_override=None, output_path=None):
    """Uruchamia pełny pipelinel (Train -> Vis -> Eval) dla jednego obiektu"""
    source_file = f"{SOURCE_PATH}{obj_name}.obj"
    target_file = f"{TARGET_PATH}{target_name}.obj"
    
    # Definicja nazw plikow bazowych
    base_model_name = f"{obj_name}_flow.pth"
    if generalization_test:
        model_name = model_name_override
        pipeline_name = f"GENERALIZATION_{obj_name}_ON_{model_name.replace('_flow.pth', '').upper()}_MODEL"
        base_vis_name = f"vis_{obj_name}_to_{target_name}_using_{model_name.replace('.pth', '')}.png"
    else:
        model_name = base_model_name
        pipeline_name = f"FULL_PIPELINE_{obj_name}"
        base_vis_name = f"vis_{obj_name}_to_{target_name}.png"

    model_file = os.path.join(output_path, model_name) if output_path else f"{CHECKPOINTS_PATH}{model_name}"
    vis_file = os.path.join(output_path, base_vis_name) if output_path else base_vis_name
    eval_csv_file = os.path.join(output_path, "evaluation_results.csv") if output_path else "evaluation_results.csv"

    if output_path:
        os.makedirs(os.path.dirname(model_file), exist_ok=True)

    print(f"\nURUCHAMIANIE PIPELINE: {pipeline_name}\n")

    # TRENING
    if not skip_train and not generalization_test:
        cmd_train = [
            sys.executable, "-m", "train",
            "--source", source_file,
            "--target", target_file,
            "--output", model_file,
            "--epochs", str(epochs)
        ]
        run_command(cmd_train, f"Trening Modelu: {obj_name} -> {target_name}")
    else:
        print(f"\nPominięto trening dla {obj_name} (uzycie istniejącego modelu: {model_name}).")

    # WIZUALIZACJA
    cmd_vis = [
        sys.executable, "-m", "visualize",
        "--source", source_file,
        "--target", target_file,
        "--model", model_file,
        "--save", vis_file
    ]
    run_command(cmd_vis, f"Generowanie wizualizacji: {vis_file}")

    # EWALUACJA
    cmd_eval = [
        sys.executable, "-m", "evaluate",
        "--source", source_file,
        "--target", target_file,
        "--model", model_file,
        "--points", "4096",
        "--resolution", "32",
        "--save_csv", eval_csv_file
    ]
    run_command(cmd_eval, f"Obliczanie metryk: {obj_name}")

def main():
    parser = argparse.ArgumentParser(description="skrypt uruchamiający pipeline")
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--obj', type=str, 
                        help="Nazwa pliku obiektu źródłowego (bez rozszerzenia), np. 'bunny'")
    group.add_argument('--run_all_experiments', action='store_true',
                        help="Uruchom sekwencyjnie wszystkie eksperymenty (3 treningi + 3 testy generalizacji)")

    parser.add_argument('--target', type=str, default='teapot', 
                        help="Nazwa pliku obiektu docelowego (bez rozszerzenia), domyślnie 'teapot'")
    parser.add_argument('--epochs', type=str, default='2000', 
                        help="Liczba epok treningowych")
    parser.add_argument('--skip_train', action='store_true', 
                        help="Pomiń trening (tylko wizualizacja i ewaluacja) -  pojedynczego obiektu")
    
    parser.add_argument('--generalization_test', action='store_true',
                        help="tylko tryb testu generalizacji (istniejącego modelu do transformacji podanego obiektu).  --model, aby określić który.")

    parser.add_argument('--model', type=str, default='bunny_flow.pth',
                        help="Nazwa pliku modelu do użycia w teście generalizacji, np. 'bunny_flow.pth'")

    parser.add_argument('--output_path', type=str, help="Sciezka do folderu wyjściowego na wszystkie artefakty (checkpoints, wizualizacje, CSV)")
    
    args = parser.parse_args()

    if args.output_path:
        os.makedirs(args.output_path, exist_ok=True)
        print(f"Wszystkie pliki wyjściowe zostaną zapisane do: {args.output_path}")

    if args.run_all_experiments:
        print("URUCHAMIANIE WSZYSTKICH EKSPERYMENTÓW")
        
        # 1. Bunny -> Teapot
        run_pipeline('bunny', args.target, args.epochs, output_path=args.output_path)
        
        # 2. Dragon -> Teapot
        run_pipeline('dragon', args.target, args.epochs, output_path=args.output_path)
        
        # 3. Armadillo -> Teapot
        run_pipeline('armadillo', args.target, args.epochs, output_path=args.output_path)
        
        # TESTY GENERALIZACJI (Asian Dragon na wszystkich 3 modelach) ---
        
        # 4.na modelu Bunny
        run_pipeline('asian_dragon_small', args.target, args.epochs, generalization_test=True, model_name_override='bunny_flow.pth', output_path=args.output_path)
        
        # 5.na modelu Dragon
        run_pipeline('asian_dragon_small', args.target, args.epochs, generalization_test=True, model_name_override='dragon_flow.pth', output_path=args.output_path)
        
        # 6.na modelu Armadillo
        run_pipeline('asian_dragon_small', args.target, args.epochs, generalization_test=True, model_name_override='armadillo_flow.pth', output_path=args.output_path)
        
        print("EKSPERYMENTY ZAKOŃCZONE")
        final_csv_path = os.path.join(args.output_path, "evaluation_results.csv") if args.output_path else "evaluation_results.csv"
        print(f"Sprawdź plik '{final_csv_path}' oraz wygenerowane obrazy .png")
    else:    
        is_generalization = args.generalization_test
        run_pipeline(args.obj, args.target, args.epochs, args.skip_train, generalization_test=is_generalization, model_name_override=args.model, output_path=args.output_path)

# python main.py --run_all_experiments
# wizualizacje
# python -m visualize --source modele/bunny.obj --model checkpoints/bunny_flow.pth
    #*(Bez flagi `--save` otworzy się okno interaktywne)*.

# dla generalizacji
# python -m visualize --source modele/asian_dragon_small.obj --model checkpoints/bunny_flow.pth 
# mozna inne modele sprawdzics
if __name__ == "__main__":
    main()