import sys,os; sys.path.append(os.path.abspath('./'))
import warnings
warnings.filterwarnings('ignore')
import os
from dataset import Dataset
import deeprobust.graph.utils as utils
from train import Trainer as TransTrainer
import os
import numpy as np
import scipy.sparse as sp
import torch

from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix


def mrgc_dataset_to_pyg_data(dataset):
    """
    Convert MRGC's Dataset (perturbed Cora) into a torch_geometric.data.Data object.
    """
    # dataset.x: numpy [N, F]
    # dataset.adj: scipy.sparse csr
    # dataset.y: numpy [N]
    # idx_train/val/test: numpy arrays of indices

    x = torch.from_numpy(dataset.x).float()
    y = torch.from_numpy(dataset.y).long()

    # Convert scipy sparse adjacency to edge_index (+ optional edge_weight)
    edge_index, edge_weight = from_scipy_sparse_matrix(dataset.adj)

    data = Data(x=x, edge_index=edge_index, y=y)

    # Create boolean masks for splits (what Bonsai usually expects)
    num_nodes = x.size(0)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask   = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask  = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[torch.from_numpy(dataset.idx_train)] = True
    val_mask[torch.from_numpy(dataset.idx_val)]     = True
    test_mask[torch.from_numpy(dataset.idx_test)]   = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    # optional: store edge weights if you want them
    data.edge_weight = edge_weight

    return data


def main(args):
    dataset = Dataset(args)

    pyg_data = mrgc_dataset_to_pyg_data(dataset)

    import os
    os.makedirs("saved_for_bonsai", exist_ok=True)
    save_path = os.path.join("saved_for_bonsai", f"{args.name}_perturbed_pyg.pt")

    torch.save(pyg_data, save_path)
    print(f"[MRGC] Saved perturbed PyG Data for Bonsai at: {save_path}")



    ########
    # print(dataset)
    # print(dataset.x)
    #trainer = TransTrainer(dataset, args, device=args.device)
    #trainer.train()
    #device = torch.device(args.device)

    # # X, y, splits from perturbed version
    # X = torch.from_numpy(dataset.x).float().to(device)      # [N, F]
    # y = torch.from_numpy(dataset.y).long().to(device)       # [N]

    # idx_train = torch.from_numpy(dataset.idx_train).long().to(device)
    # idx_val   = torch.from_numpy(dataset.idx_val).long().to(device)
    # idx_test  = torch.from_numpy(dataset.idx_test).long().to(device)

    # nfeat = dataset.nfeat
    # nclass = dataset.nclass
    # print(nclass)
    # #     # ====== Build normalized adjacency (on attacked graph) ======
    # #dataset.adj is a SciPy CSR matrix of the attacked graph
    # adj = dataset.adj

    # # add self-loops then row-normalize (Kipf & Welling style)
    # adj_with_I = adj + sp.eye(adj.shape[0], dtype=adj.dtype, format="csr")
    # adj_norm = utils.normalize_adj(adj_with_I)   # returns SciPy sparse

    # # convert to torch sparse tensor
    # adj_norm = to_tensor(adj_norm).to(device) 
    # #     # ====== Define model, optimizer ======
    # model = SimpleGCN(
    #     nfeat=nfeat,
    #     nhid=64,
    #     nclass=nclass,
    #     dropout=0.5,
    # ).to(device)

    # optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    # # ====== Training loop ======
    # def train(epoch):
    #     model.train()
    #     optimizer.zero_grad()

    #     out = model(X, adj_norm )           # logits [N, nclass]
    #     loss_train = F.cross_entropy(out[idx_train], y[idx_train])

    #     loss_train.backward()
    #     optimizer.step()

    #     # simple val acc
    #     model.eval()
    #     with torch.no_grad():
    #         logits = model(X, adj_norm)
    #         val_loss = F.cross_entropy(logits[idx_val], y[idx_val]).item()
    #         preds_val = logits[idx_val].argmax(dim=1)
    #         acc_val = (preds_val == y[idx_val]).float().mean().item()

    #     print(
    #         f"Epoch {epoch:03d} | "
    #         f"Train loss: {loss_train.item():.4f} | "
    #         f"Val loss: {val_loss:.4f} | "
    #         f"Val acc: {acc_val*100:.2f}%"
    #     )

    # def test():
    #     model.eval()
    #     with torch.no_grad():
    #         logits = model(X, adj_norm)
    #         preds = logits[idx_test].argmax(dim=1)
    #         acc_test = (preds == y[idx_test]).float().mean().item()
    #     print(f"Test accuracy on perturbed Cora: {acc_test*100:.2f}%")

    # for epoch in range(1, 201):
    #     train(epoch)

    # test()



import json
import argparse
from easydict import EasyDict
def get_args():
    # ==================== Get ====================
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', type=str)
    #parser.add_argument('--log_index', type=int)
    parser.add_argument('--reduction_rate', type=float)
    parser.add_argument('--feature_attack', type=int, default=1)
    parser.add_argument('--structure_attack', type=int, default=1)
    parser.add_argument('--label_attack', type=int, default=1)
    parser.add_argument('--feature_budget', type=float, default=0.05)
    parser.add_argument('--structure_budget', type=float, default=0.05)
    parser.add_argument('--label_budget', type=float, default=0.05)
    parser.add_argument('--transductive', type=int, default=1)
    parser.add_argument('--save', type=int, default=1)
    parser.add_argument('--device', type=str, default='cpu')
    parsed_args = parser.parse_args()
    args = EasyDict(vars(parsed_args))
    # ==================== Load ====================
    json_file = f'./config/{args.name}.json'
    with open(json_file, 'r') as f:
        add_args = json.load(f)
        add_args = add_args[f'r-{args.reduction_rate}-{args.feature_budget}-{args.structure_budget}-{args.label_budget}']
    args.update(add_args)
    return args


if __name__ == "__main__":
    args = get_args()
    main(args)
