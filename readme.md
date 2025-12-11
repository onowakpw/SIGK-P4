# **Instrukcja uruchamiania**

## **1\. main.py**

Uruchomienie pełnego potoku (trening -> wizualizacja -> ewaluacja) dla danego obiektu.  

Składnia: python main.py --obj \<nazwa_pliku_bez_rozszerzenia>  

`python main.py --obj bunny`  
`python main.py --obj dragon`  
`python main.py --obj armadillo`

Lub dla wszystkich obiektów + asian dragon (4 eksperymenty) - utworzy sie wszystko w odpowiednim domyślnym folderze (patrz: main.py --output_path)

`python main.py --run_all_experiments`

**Test generalizacji (Asian Dragon na modelu Bunny - domyslnie):**  
`python main.py --obj asian_dragon --generalization_test`

## **2. Pojedyncze uruchamianie**

### **Trening**

`python -m train --source modele/bunny.obj --target modele/teapot.obj --output checkpoints/bunny_flow.pth --epochs 2000`

### **Wizualizacja**

`python -m visualize --source modele/bunny.obj --model checkpoints/bunny_flow.pth --save wynik.png`

### **Ewaluacja/Metryki**

`python -m evaluate --source modele/bunny.obj --target modele/teapot.obj --model checkpoints/bunny_flow.pth`

### **Podgląd**

`python -m preview --file modele/bunny.obj`

### **Wizualizacja**

Interaktywne:

Pomiń flagę --save. Wykres otworzy się w oknie, które pozwala na obracanie i przybliżanie widoku.  

`python -m visualize --source modele/bunny.obj --model checkpoints/bunny_flow.pth`

Wizualizacja z "Duchem""  
Dodaj flagę \--target.

`python -m visualize --source modele/bunny.obj --model checkpoints/bunny_flow.pth --target modele/teapot.obj`

