import os
import torch
from torch_geometric.data import InMemoryDataset

# 1. Path to your perturbed PyG Data (from MRGC)
#PERT_PATH = "saved_for_bonsai/Cora_perturbed_pyg.pt" 
#PERT_PATH = "saved_for_bonsai/CiteSeer_perturbed_pyg.pt"  
PERT_PATH = "saved_for_bonsai/PubMed_perturbed_pyg.pt"  

# 2. Where Planetoid expects its processed file
ROOT = "datasets"
#NAME = "Cora"
NAME = "PubMed"
processed_dir = os.path.join(ROOT, NAME, "processed")
os.makedirs(processed_dir, exist_ok=True)
OUT_PATH = os.path.join(processed_dir, "data.pt")

# 3. Load perturbed Data object
data = torch.load(PERT_PATH, map_location="cpu")
print("Loaded perturbed Data:", data)

# 4. Pack into (data, slices) tuple as InMemoryDataset expects
data_collated, slices = InMemoryDataset.collate([data])

# 5. Save in Planetoid format
torch.save((data_collated, slices), OUT_PATH)
print(f"Saved Planetoid-compatible data.pt at: {OUT_PATH}")
