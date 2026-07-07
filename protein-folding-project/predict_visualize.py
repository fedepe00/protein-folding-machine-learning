import torch
import pandas as pd
import matplotlib.pyplot as plt

from dataset import ProteinDistanceDataset
from model import ProteinDistanceModel


CSV_FILE = "dataset_index.csv"
MODEL_PATH = "protein_distance_model.pth"
MAX_LEN = 256
INDEX = 0


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device utilizzato:", device)


# Dataset
dataset = ProteinDistanceDataset(
    csv_file=CSV_FILE,
    max_len=MAX_LEN
)

# Recupero lunghezza reale della proteina dal CSV
df = pd.read_csv(CSV_FILE)
real_length = int(df.iloc[INDEX]["length"])
pdb_id = df.iloc[INDEX]["pdb_id"]

print(f"Proteina selezionata: {pdb_id}")
print(f"Lunghezza reale sequenza: {real_length}")


# Campione da visualizzare
sequence, real_map = dataset[INDEX]


# Modello
model = ProteinDistanceModel(
    vocab_size=21,
    embedding_dim=64,
    hidden_dim=128,
    max_len=MAX_LEN
).to(device)

checkpoint = torch.load(MODEL_PATH, map_location=device)

if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)
    
model.eval()


# Inferenza
with torch.no_grad():
    sequence = sequence.unsqueeze(0).to(device)
    predicted_map = model(sequence)


# Rimozione dimensione batch e ritorno su CPU
predicted_map = predicted_map.squeeze(0).cpu()
real_map = real_map.cpu()


# Rimozione del padding: visualizzo solo la parte reale della proteina
real_map = real_map[:real_length, :real_length]
predicted_map = predicted_map[:real_length, :real_length]


# Matrice dell'errore assoluto
error_map = torch.abs(real_map - predicted_map)


# Visualizzazione
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(real_map, cmap="viridis")
plt.title("Distance map reale")
plt.xlabel("Indice residuo")
plt.ylabel("Indice residuo")
plt.colorbar(label="Å")

plt.subplot(1, 3, 2)
plt.imshow(predicted_map, cmap="viridis")
plt.title("Distance map predetta")
plt.xlabel("Indice residuo")
plt.ylabel("Indice residuo")
plt.colorbar(label="Å")

plt.subplot(1, 3, 3)
plt.imshow(error_map, cmap="magma")
plt.title("Errore assoluto")
plt.xlabel("Indice residuo")
plt.ylabel("Indice residuo")
plt.colorbar(label="|errore| Å")

plt.suptitle(f"Confronto distance maps - {pdb_id}", fontsize=14)

plt.tight_layout()
plt.savefig(f"confronto_distance_maps_{pdb_id}.png", dpi=300)
plt.show()

print(f"Figura salvata in confronto_distance_maps_{pdb_id}.png")