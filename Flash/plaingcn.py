import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

# -------------------------
# Config
# -------------------------
DATA_ROOT = "datasets/"
DATA_NAME = "cora"
#DATA_NAME = "citeseer"
#DATA_NAME = "pubmed"
HIDDEN_DIM = 16
DROPOUT = 0.5
LR = 0.01
WEIGHT_DECAY = 5e-4
EPOCHS = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------
# Dataset
# -------------------------
dataset = Planetoid(root=DATA_ROOT, name=DATA_NAME)
data = dataset[0].to(DEVICE)


# -------------------------
# Model
# -------------------------
class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index):
        # First layer
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        # Second layer
        x = self.conv2(x, edge_index)
        return x


model = GCN(
    in_dim=dataset.num_node_features,
    hidden_dim=HIDDEN_DIM,
    out_dim=dataset.num_classes,
    dropout=DROPOUT,
).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)


# -------------------------
# Train / Test functions
# -------------------------
def train():
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(mask):
    model.eval()
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)
    correct = (pred[mask] == data.y[mask]).sum().item()
    acc = correct / int(mask.sum())
    return acc


# -------------------------
# Main training loop
# -------------------------
best_val_acc = 0.0
best_test_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    loss = train()
    train_acc = evaluate(data.train_mask)
    val_acc = evaluate(data.val_mask)
    test_acc = evaluate(data.test_mask)

    # Simple tracking of best validation
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_test_acc = test_acc

    if epoch % 10 == 0 or epoch == 1:
        print(
            f"Epoch {epoch:03d} | "
            f"Loss: {loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Test Acc: {test_acc:.4f}"
        )

print("-" * 60)
print(f"Best Val Acc:  {best_val_acc:.4f}")
print(f"Test Acc @best: {best_test_acc:.4f}")
