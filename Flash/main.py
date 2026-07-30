"""This is the implementation of Flash: Sublinear Graph Condensation for Node Classification: A Gradient-Free LSH Approach
"""

import gc
import copy
import time
import typing as t
import argparse
from pathlib import Path
from collections import defaultdict, Counter
import random
from tqdm import tqdm

import networkx as nx
import numpy as np
from scipy.sparse import coo_array

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch_geometric.utils import from_networkx
from torch_geometric.data import Data

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tensorboardX import SummaryWriter

from utils import wl2rknn, select_max_coverage_rknn_celf
from utils import transform_features_with_tree
from model import GCN, GCN_inductive, GIN, GAT, SGC, GraphSAGE, APPNP
from WL_Distance2 import compute_wl_representations


ADJ = None
FEAT_MULTIPLIER = 1
GLOBAL_NEIGHBORS_DICT = {}
GLOBAL_FEATS = None
FEAT_LEN = None
SAINT_DATASETS = ["flickr", "ogbn-arxiv", "reddit"]


def log(x: str) -> None:
    r"""Dummy logger (kept as-is)."""
    pass


def print_graph_stats(title: str, nnodes: int, nedges: int, nfeats: int, size_val: int = None) -> None:
    print("=" * 52)
    print(title)
    print("=" * 52)
    if size_val is not None:
        print(f"{'Total Size':<18}: {size_val}")
    print(f"{'|V| (Nodes)':<18}: {nnodes}")
    print(f"{'|E| (Edges)':<18}: {nedges}")
    print(f"{'d (Features)':<18}: {nfeats}")
    print("=" * 52)


def load_dataset(dataset_name: str, root: t.Union[str, Path]) -> dict:
    r"""Utility for loading dataset."""
    if dataset_name in SAINT_DATASETS:
        from sklearn.preprocessing import StandardScaler
        from load_saint_dataset import load_saint_dataset

        data = load_saint_dataset(dataset_name, root=root)
        feat_full = data.x.cpu().numpy()
        scaler = StandardScaler()
        scaler.fit(feat_full)
        feat_full = torch.tensor(scaler.transform(feat_full))
        data.x_normed = feat_full
        return {"data": data, "scaler": lambda feat: scaler.transform(feat)}

    from torch_geometric.datasets import Planetoid

    data = Planetoid(root=root, name=dataset_name)._data

    def nop_scaler(x):
        return x

    return {"data": data, "scaler": nop_scaler}


def dist2rknn_sorting(inter_cluster_dists: np.ndarray, nodes: np.ndarray, k: int) -> t.List[int]:
    r"""Converts WL Distance matrix into nodes sorted jointly by rev-k-nn and max-coverage."""
    rknn_result = wl2rknn(inter_cluster_dists, nodes, k=k)
    sorted_nodes = select_max_coverage_rknn_celf(rknn_result["rknn"])
    return sorted_nodes


def rknn_sorted2budget_select_merged(sorted_nodes: t.List[int], train: t.List[int], target_size: float) -> t.List[int]:
    r"""Budget selection (kept as-is)."""
    size_selected_nodes = []
    selected_nodes = set()
    selected_edges = set()
    ints_till_now_due_to_nodes = 0
    not_selected_for_n_consecutive_iters = 0

    for _, node in tqdm(
        enumerate(sorted_nodes),
        ascii=True,
        ncols=120,
        total=len(sorted_nodes),
        desc="rknn_sorted2budget_select_merged",
    ):
        candidate_selected_nodes = set()
        candidate_selected_edges = set()

        if train[node] not in selected_nodes:
            candidate_selected_nodes.add(train[node])
        node_adj_set = GLOBAL_NEIGHBORS_DICT[train[node]]

        for nbr_node in node_adj_set:
            if nbr_node not in selected_nodes:
                candidate_selected_nodes.add(nbr_node)

            edge = tuple(sorted([nbr_node, train[node]]))
            if edge not in selected_edges:
                candidate_selected_edges.add(edge)

            nbr_adj_set = GLOBAL_NEIGHBORS_DICT[nbr_node]
            ego_nodes = node_adj_set.intersection(nbr_adj_set)
            for nbr_nbr_node in ego_nodes:
                edge = tuple(sorted([nbr_node, nbr_nbr_node]))
                if edge not in selected_edges:
                    candidate_selected_edges.add(edge)

        num_edges = len(selected_edges) + len(candidate_selected_edges)
        added_nodes = candidate_selected_nodes

        ints_due_to_nodes = 0
        for added_node in added_nodes:
            feat_ints = FEAT_LEN[added_node]
            ints_due_to_nodes += feat_ints

        ints_due_to_nodes *= FEAT_MULTIPLIER
        ints_due_to_nodes += ints_till_now_due_to_nodes
        ints_due_to_edges = num_edges * 2
        total_ints = ints_due_to_nodes + ints_due_to_edges
        size_till_now = total_ints * 2

        if size_till_now < target_size:
            size_selected_nodes.append(node)
            selected_nodes.update(added_nodes)
            selected_edges.update(candidate_selected_edges)
            ints_till_now_due_to_nodes = ints_due_to_nodes
        else:
            not_selected_for_n_consecutive_iters += 1
            if not_selected_for_n_consecutive_iters > 100:
                break

    return size_selected_nodes


def train_backend_inductive(model: nn.Module, nepochs: int, data: Data, data_syn: Data, splits: dict, writer: SummaryWriter) -> float:
    opt = optim.Adam(model.parameters())
    loss_fn = F.nll_loss
    loop = tqdm(range(nepochs), ascii=True, ncols=120, desc="Training")
    best_acc_val = 0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    d = data.to(device, "x", "adj", "y")
    d_syn = data_syn.to(device, "x", "adj", "y", "target")
    test = splits["test"]
    val = splits["val"]

    for epoch in loop:
        model.train()
        out = model(d_syn.x, d_syn.adj)
        loss = loss_fn(out[d_syn.target], d_syn.y[d_syn.target])
        opt.zero_grad()
        loss.backward()
        opt.step()
        writer.add_scalar("loss/train", loss.item(), epoch)

        model.eval()
        with torch.no_grad():
            out = model(d.x, d.adj)
            loss = loss_fn(out[val], d.y[val])
            writer.add_scalar("loss/val", loss.item(), epoch)
            preds = out[val].max(1)[1].cpu().numpy()
            acc = accuracy_score(d.y[val].cpu().numpy(), preds)
            writer.add_scalar("acc/val", acc, epoch)
            if acc > best_acc_val:
                best_acc_val = acc
                weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(weights)
    with torch.no_grad():
        out = model(d.x, d.adj)
        preds = out[test].max(1)[1].cpu().numpy()
        acc = accuracy_score(d.y[test].cpu().numpy(), preds)

    writer.add_scalar("test_acc/test", acc)
    return acc


def train_backend_pyg(model: nn.Module, nepochs: int, data: Data, data_syn: Data, splits: dict, writer: SummaryWriter) -> float:
    opt = optim.Adam(model.parameters())
    loss_fn = nn.CrossEntropyLoss()
    loop = tqdm(range(nepochs), ascii=True, ncols=120, desc="Training")
    best_acc_val = 0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    d = data.to(device, "x", "edge_index", "y")
    d_syn = data_syn.to(device, "x", "edge_index", "y", "target")
    test = splits["test"]
    val = splits["val"]

    from my_profiling import profile

    with profile(False):
        for epoch in loop:
            model.train()
            out = model(d_syn.x, d_syn.edge_index)
            loss = loss_fn(out[d_syn.target], d_syn.y[d_syn.target])
            opt.zero_grad()
            loss.backward()
            opt.step()
            writer.add_scalar("loss/train", loss.item(), epoch)

            model.eval()
            with torch.no_grad():
                out = model(d.x, d.edge_index)
                loss = loss_fn(out[val], d.y[val])
                writer.add_scalar("loss/val", loss.item(), epoch)
                preds = out[val].max(1)[1].cpu().numpy()
                acc = accuracy_score(d.y[val].cpu().numpy(), preds)
                writer.add_scalar("acc/val", acc, epoch)
                if acc > best_acc_val:
                    best_acc_val = acc
                    weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(weights)
    with torch.no_grad():
        out = model(d.x, d.edge_index)
        preds = out[test].max(1)[1].cpu().numpy()
        acc = accuracy_score(d.y[test].cpu().numpy(), preds)

    writer.add_scalar("test_acc/test", acc)
    return acc


def train_model(model_type: str, model: nn.Module, nepochs: int, data: Data, data_syn: Data, splits: dict, writer: SummaryWriter) -> float:
    if model_type == "GCN_inductive":
        return train_backend_inductive(model, nepochs, data, data_syn, splits, writer)
    return train_backend_pyg(model, nepochs, data, data_syn, splits, writer)


def size(nnodes: int, nedges: int, feats: int, dtype: str = "int") -> int:
    r"""Utility to compute dataset size."""
    mx = 1 if dtype == "int" else 2 if dtype == "float" else None
    return (nnodes * feats * mx + nedges * 2) * 2


def build_neighborhood_dict_sparse() -> dict:
    r"""Utility to build dictionary of neighborhoods."""
    neighbors = defaultdict()
    for node in tqdm(
        range(ADJ.shape[0]),
        ascii=True,
        total=ADJ.shape[0],
        ncols=120,
        desc="build neighbor",
    ):
        node_nbrs = set(ADJ[[node]].tocoo().col)
        node_nbrs.add(node)
        neighbors[node] = node_nbrs
    return neighbors


def compute_degree_weighted_repr_for_node_orig(node_id: int) -> torch.Tensor:
    r"""Computes WL Representation for node."""
    node_neighbors = GLOBAL_NEIGHBORS_DICT[node_id]
    total_degree = 0
    weighted_sum = torch.zeros_like(GLOBAL_FEATS[node_id])

    for nbr in node_neighbors:
        nbr_neighbors = GLOBAL_NEIGHBORS_DICT[nbr]
        local_degree = (len(node_neighbors.intersection(nbr_neighbors)) - 1)
        total_degree += local_degree
        torch.add(weighted_sum, torch.mul(GLOBAL_FEATS[nbr], local_degree), out=weighted_sum)

    if total_degree > 0:
        WL_reps_n = weighted_sum / total_degree
    else:
        WL_reps_n = torch.zeros_like(GLOBAL_FEATS[node_id])

    return WL_reps_n


def FACH(X: np.ndarray, L: int, h: float, N: int, seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)

    d = X.shape[1]
    hash_matrix = np.zeros((L, N), dtype=np.int32)

    for ell in range(L):
        P = np.random.uniform(0, 1, size=d)
        b = np.random.uniform(-h, h)
        proj = X @ P + b
        #hash_indices = torch.floor(torch.tensor(proj / h)).to(torch.int32)
        hash_indices = torch.floor((proj / h).detach()).to(torch.int32)

        hash_matrix[ell] = hash_indices.numpy()

    labels = np.apply_along_axis(lambda x: Counter(x).most_common(1)[0][0], axis=0, arr=hash_matrix)
    n = len(np.unique(labels))
    return labels, n


def compute_bin_width(X, L, c_target, precision, max_iter=50, seed=42, verbose=True):
    N = X.shape[0]
    h = 1.0
    ratio = 1.0
    it = 0

    while abs(c_target - ratio) > precision and it < max_iter:
        _, n = FACH(X, L, h, N, seed)
        ratio = 1 - (n / N)

        if verbose:
            print(f"[{it+1:02d}] h = {h:.6f}, ratio = {ratio:.6f}, target = {c_target:.6f}")

        if ratio > c_target:
            h *= 0.5
        else:
            h *= 1.5

        it += 1

    return h, ratio, n


def lsh_hashing(X, L, h, seed=42):
    np.random.seed(seed)
    N, d = X.shape
    hash_matrix = np.zeros((L, N), dtype=int)

    for ell in range(L):
        P = np.random.uniform(0, 1, size=d)
        b = np.random.uniform(-h, h)
        proj = X @ P + b
        hash_indices = torch.floor(proj / h).to(torch.int)
        hash_matrix[ell] = hash_indices

    labels = np.apply_along_axis(lambda x: Counter(x).most_common(1)[0][0], axis=0, arr=hash_matrix)
    return labels


def compute_sampled_to_cluster_distances(
    X: np.ndarray,
    labels: t.List[int],
    sample_frac: float = 0.15,
    seed: int = 42,
) -> t.Tuple[np.ndarray, t.List[int]]:
    random.seed(seed)
    N = X.shape[0]
    labels = np.array(labels)

    cluster_to_nodes = defaultdict(list)
    for idx, label in enumerate(labels):
        cluster_to_nodes[label].append(idx)

    total_samples = int(sample_frac * N)

    sampled_indices = []
    for cluster_nodes in cluster_to_nodes.values():
        C = len(cluster_nodes)
        num_to_sample = int((C / N) * total_samples)
        num_to_sample = min(len(cluster_nodes), max(1, num_to_sample))
        sampled = random.sample(cluster_nodes, num_to_sample)
        sampled_indices.extend(sampled)

    while len(sampled_indices) > total_samples:
        sampled_indices.pop()
    while len(sampled_indices) < total_samples:
        for cluster_nodes in cluster_to_nodes.values():
            for node in cluster_nodes:
                if node not in sampled_indices:
                    sampled_indices.append(node)
                    break
            if len(sampled_indices) == total_samples:
                break

    M = len(sampled_indices)
    distance_matrix = np.full((M, N), -1.0)

    for out_idx, node_i in enumerate(sampled_indices):
        cluster_label = labels[node_i]
        cluster_members = np.array(cluster_to_nodes[cluster_label])
        cluster_members = cluster_members[cluster_members != node_i]

        if cluster_members.size == 0:
            continue

        diffs = X[cluster_members] - X[node_i]
        dists = np.linalg.norm(diffs, axis=1)
        distance_matrix[out_idx, cluster_members] = dists

    return distance_matrix, sampled_indices


def match_distribution(merged_graph: nx.Graph, data: Data, train: t.List[int], rknn_ranked_nodes: t.List[int]) -> nx.Graph:
    num_nodes = sum(1 for _, v in merged_graph.nodes(data=True) if v["target"])

    labels_train = data.y[train]
    class_counts = torch.bincount(labels_train).float()

    total_train_nodes = len(train)
    class_distribution_scaled = (class_counts / total_train_nodes) * num_nodes
    class_distribution_scaled = class_distribution_scaled.long()

    class_dict = {i: [] for i in range(len(class_distribution_scaled))}

    rknn_ranked_nodes = [train[node] for node in rknn_ranked_nodes]
    for node in rknn_ranked_nodes:
        node_class = data.y[node].item()
        class_dict[node_class].append(node)

    all_nodes_to_add = set()
    for class_label, scaled_count in enumerate(class_distribution_scaled):
        merged_class_nodes = [
            node
            for node, node_attrs in merged_graph.nodes(data=True)
            if data.y[node].item() == class_label and node_attrs["target"]
        ]

        lower_bound = 0.99 * scaled_count.item()
        upper_bound = 1.01 * scaled_count.item()
        current_count = len(merged_class_nodes)

        if current_count < lower_bound:
            nodes_to_add = class_dict[class_label]
            cnt = 0
            for node in nodes_to_add:
                if node not in merged_graph:
                    merged_graph.add_node(node)
                    all_nodes_to_add.add(node)
                    cnt += 1
                if cnt >= lower_bound - current_count:
                    break

        elif current_count > upper_bound:

            def sort_key(node):
                try:
                    return rknn_ranked_nodes.index(node)
                except ValueError:
                    return float("inf")

            merged_class_nodes_sorted = sorted(merged_class_nodes, key=lambda node: sort_key(node))
            nodes_to_remove = merged_class_nodes_sorted[-(current_count - int(upper_bound)) :]
            for node in nodes_to_remove:
                if node in merged_graph:
                    merged_graph.remove_node(node)

    P1 = lambda u, v: u in all_nodes_to_add and v in all_nodes_to_add
    P2 = lambda u, v: u in all_nodes_to_add and v in merged_graph.nodes
    P3 = lambda u, v: u in merged_graph.nodes and v in all_nodes_to_add

    for i in range(data.edge_index.shape[1]):
        u, v = data.edge_index[0, i].item(), data.edge_index[1, i].item()
        if P1(u, v) or P2(u, v) or P3(u, v):
            if not merged_graph.has_edge(u, v):
                merged_graph.add_edge(u, v)

    return merged_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_size_frac", required=True, type=float)
    parser.add_argument("--nepochs", default=100, type=int)
    parser.add_argument("--L", type=int)
    parser.add_argument("--k", default=5, type=int, help="The parameter `k` in kNN.")
    parser.add_argument("--save", default=False, action="store_true", help="Bool flag: save condensed dataset or not")
    parser.add_argument("--dataset",default="cora",choices=["cora", "citeseer", "pubmed", "ogbn-products", "flickr", "ogbn-arxiv", "reddit"],)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset, root="datasets")
    data = dataset["data"]
    scaler = dataset["scaler"]

    nnodes = data.x.shape[0]
    nfeats = data.x.shape[1]
    nedges = data.edge_index.shape[1]

    # Build adj
    t1 = time.perf_counter()
    row, col = data.edge_index
    weights = np.ones(len(row))
    row, col = row.cpu().numpy(), col.cpu().numpy()
    adj = coo_array((weights, (row, col)), shape=(nnodes, nnodes)).tocsr()
    t2 = time.perf_counter()
    log(f"sparse {t2 - t1:.2f}s")

    global ADJ
    ADJ = adj

    dtype = (
        "int"
        if args.dataset in ["cora", "citeseer", "flickr"]
        else "float"
        if args.dataset in ["ogbn-arxiv", "reddit", "pubmed"]
        else None
    )

    size_full = size(int(nnodes), int(nedges), int(nfeats), dtype)
    # ============================
    # PRINT: ORIGINAL GRAPH STATS
    # ============================
    print_graph_stats(
        "Original Dataset Summary",
        nnodes=int(nnodes),
        nedges=int(nedges),
        nfeats=int(nfeats),
        size_val=int(size_full),
    )

    target_size = float(f"{args.target_size_frac * size_full:.2f}")
    nclasses = len(set(data.y.reshape(-1).tolist()))

    train, test = train_test_split(range(nnodes), test_size=0.2, random_state=42)
    train = np.array(train)

    rng = np.random.RandomState(seed=6)
    idx_train = rng.choice(train, size=int(0.7 * len(train)), replace=False)
    idx_val = list(set(range(nnodes)) - set(idx_train).union(set(test)))
    splits = {"train": idx_train, "val": idx_val, "test": test}
    train = idx_train

    log("split done")
    log("nbr built")

    global GLOBAL_NEIGHBORS_DICT, GLOBAL_FEATS, FEAT_LEN, FEAT_MULTIPLIER
    GLOBAL_FEATS = data.x
    GLOBAL_NEIGHBORS_DICT = build_neighborhood_dict_sparse()

    t1 = time.perf_counter()
    degree_weighted_repr = compute_wl_representations(data.x, adj)
    degree_weighted_repr = degree_weighted_repr[train]

    # LSH pipeline (kept as-is)
    bin_width, ratio, super_nodes = compute_bin_width(
        degree_weighted_repr, L=args.L, c_target=0.50, precision=0.001, seed=42, verbose=False
    )
    bin_width = (super_nodes / degree_weighted_repr.shape[0]) * 100
    labels = lsh_hashing(degree_weighted_repr, L=args.L, h=bin_width)
    intra_cluster_dists, nodes = compute_sampled_to_cluster_distances(
        degree_weighted_repr, labels, sample_frac=0.15, seed=42
    )
    t2 = time.perf_counter()

    log("begin dtree")
    t4 = time.perf_counter()
    degree_weighted_repr, features_used = transform_features_with_tree(data, degree_weighted_repr, train)
    t5 = time.perf_counter()

    data.x = data.x[:, features_used]
    GLOBAL_FEATS = data.x
    log(f"end dtree time is {t5 - t4:.2f}s")

    # Feature length bookkeeping (kept as-is)
    if args.dataset not in ["ogbn-arxiv", "reddit", "flickr", "PubMed"]:
        FEAT_LEN = []
        FEAT_MULTIPLIER = 1
        nfeats = len(features_used)
        for x in range(data.x.shape[0]):
            FEAT_LEN.append(data.x[x].sum().item())
    elif args.dataset in ["PubMed", "flickr"]:
        FEAT_MULTIPLIER = 2 if args.dataset == "flickr" else 3
        FEAT_LEN = []
        nfeats = len(features_used)
        for x in range(data.x.shape[0]):
            nnz = torch.where(data.x[x] == 0, 0, 1).sum().item()
            FEAT_LEN.append(nnz)
    else:
        FEAT_LEN = []
        FEAT_MULTIPLIER = 2
        nfeats = len(features_used)
        FEAT_LEN = defaultdict(lambda: nfeats)

    log(f"{t2 - t1:.2f}s")

    sorted_nodes = dist2rknn_sorting(intra_cluster_dists, nodes, args.k)
    accs = {}
    del intra_cluster_dists
    gc.collect()

    def compute_ogsize_nodes():
        original_nodes = rknn_sorted2budget_select_merged(sorted_nodes, train, target_size)
        merged_nodes = set()
        for org_id_node in original_nodes:
            train_id_node = train[org_id_node]
            nbr_nodes = GLOBAL_NEIGHBORS_DICT[train_id_node]
            for nbrs in nbr_nodes:
                merged_nodes.add(nbrs)
            merged_nodes.add(train_id_node)
        return len(merged_nodes)

    ogsize = compute_ogsize_nodes()

    for m in [0.9]:
        log(f"{m = }")
        upscale = 1 + m / (1 - m)

        size_selected_nodes = rknn_sorted2budget_select_merged(sorted_nodes, train, target_size * upscale)
        log("selected nodes")

        merged_graph = nx.Graph()

        for org_id_node in size_selected_nodes:
            train_id_node = train[org_id_node]
            nbr_nodes = GLOBAL_NEIGHBORS_DICT[train_id_node]
            merged_graph.add_node(train_id_node)
            row_center = adj[[train_id_node]]

            for nbr in nbr_nodes:
                merged_graph.add_node(nbr)
                row_nbr = adj[[nbr]]
                ego = row_center.multiply(row_nbr)
                nbrnbrs = ego.tocoo().col

                for nbrnbr in nbrnbrs:
                    edge = sorted((nbr, nbrnbr))
                    merged_graph.add_edge(*edge)

                edge = sorted((train_id_node, nbr))
                merged_graph.add_edge(*edge)

        # Attach node attrs (FIXED: GPU-safe .detach().cpu())
        for node in merged_graph.nodes:
            merged_graph.nodes[node]["target"] = (node in train)
            merged_graph.nodes[node]["x"] = data.x[node].detach().cpu().numpy().tolist()
            merged_graph.nodes[node]["y"] = data.y[node]

        personalization = {node: 0 for node in merged_graph.nodes()}
        l = 1.0 / len(size_selected_nodes)
        log("before personlisation")
        for node in size_selected_nodes:
            personalization[train[node]] = l

        ppr = sorted(nx.pagerank(merged_graph, personalization=personalization).items(), key=lambda x: x[1])

        todel = len(ppr) - ogsize
        assert todel >= 0
        nodes_todel = []
        log(f"{todel=}")
        for node, _ in ppr:
            nodes_todel.append(node)
            if len(nodes_todel) >= todel:
                break

        for node in nodes_todel:
            merged_graph.remove_node(node)

        final_graph = match_distribution(merged_graph, data, train, sorted_nodes)
        merged_graph = final_graph

        # Re-attach attrs after match_distribution (FIXED: GPU-safe)
        for node in merged_graph.nodes:
            merged_graph.nodes[node]["target"] = (node in train)
            merged_graph.nodes[node]["x"] = data.x[node].detach().cpu().numpy().tolist()
            merged_graph.nodes[node]["y"] = data.y[node]

        merged_data = from_networkx(merged_graph, group_node_attrs=["x"])

        # ============================
        # PRINT: MERGED GRAPH STATS
        # ============================
        merged_nnodes = int(merged_data.num_nodes)
        merged_nedges = int(merged_data.edge_index.size(1))
        merged_nfeats = int(merged_data.x.size(1))
        merged_size = size(merged_nnodes, merged_nedges, merged_nfeats, dtype)

        print_graph_stats(
            "Merged (Condensed) Dataset Summary",
            nnodes=merged_nnodes,
            nedges=merged_nedges,
            nfeats=merged_nfeats,
            size_val=int(merged_size),
        )
        print(f"{'Size ratio (merged/full)':<24}: {merged_size / size_full:.6f}")
        print("-" * 52)

        if args.save:
            save_root = Path("saved_ours")
            save_dir = save_root / f"{args.dataset}-{args.target_size_frac}"
            save_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
            save_file = save_dir / f"data_m_{m}.pt"
            torch.save({"data": merged_data, "features_used": features_used}, save_file)

        #model_type = "GCN" if args.dataset not in SAINT_DATASETS else "GCN_inductive"
        #model_type = "GAT" if args.dataset not in SAINT_DATASETS else "GCN_inductive"
        #model_type = "GIN" if args.dataset not in SAINT_DATASETS else "GCN_inductive"
        #smodel_type = "SGC" if args.dataset not in SAINT_DATASETS else "GCN_inductive"
        #model_type = "GraphSAGE" if args.dataset not in SAINT_DATASETS else "GCN_inductive"
        model_type = "APPNP" if args.dataset not in SAINT_DATASETS else "GCN_inductive"

        hidim = 256 if args.dataset not in SAINT_DATASETS else 1024
        model = globals()[model_type](nfeats, nclasses, hidim=hidim)

        writer = SummaryWriter(f"tensorboard_logs/{args.dataset}_{model_type}_{args.target_size_frac}")

        if args.dataset in SAINT_DATASETS:
            merged_data.x = torch.tensor(scaler(merged_data.x.cpu().numpy()))
            import scipy.sparse as sp
            from torch_sparse import SparseTensor

            d = np.ones(merged_data.edge_index.shape[1])
            r = merged_data.edge_index[0].cpu().numpy()
            c = merged_data.edge_index[1].cpu().numpy()
            n = merged_data.x.shape[0]
            adj2 = sp.csr_matrix((d, (r, c)), shape=(n, n))
            adj2 = adj2.tolil()
            adj2 = adj2 + sp.eye(adj2.shape[0])
            rowsum = np.array(adj2.sum(1))
            r_inv = np.power(rowsum, -1 / 2).flatten()
            r_inv[np.isinf(r_inv)] = 0.0
            r_mat_inv = sp.diags(r_inv)
            adj2 = r_mat_inv.dot(adj2)
            adj2 = adj2.dot(r_mat_inv)
            adj2 = adj2.tocoo().astype(np.float32)
            sparserow = torch.LongTensor(adj2.row).unsqueeze(1)
            sparsecol = torch.LongTensor(adj2.col).unsqueeze(1)
            sparseconcat = torch.cat((sparserow, sparsecol), 1)
            sparsedata = torch.FloatTensor(adj2.data)
            adj2 = torch.sparse.FloatTensor(sparseconcat.t(), sparsedata, torch.Size(adj2.shape))
            adj2 = SparseTensor(
                row=adj2._indices()[0],
                col=adj2._indices()[1],
                value=adj2._values(),
                sparse_sizes=adj2.size(),
            )
            merged_data.adj = adj2

        data.x = (data.x_normed if hasattr(data, "x_normed") else data.x)

        kwargs = {"model": model, "model_type": model_type, "data_syn": merged_data, "nepochs": args.nepochs,"data": data,"splits": splits}

        acc = 0.0
        var = 0.0
        nruns = 5

        for run_num in range(1, nruns + 1):
            from timing import Timer
            writer = SummaryWriter(f"logs/flash_{args.dataset}_{model_type}_{args.target_size_frac}_{run_num}")
            with Timer(f"Training GNN for {args.nepochs} epochs") as timer:
                run_acc = train_model(**kwargs, writer=writer)

            writer.add_scalar("experiment/time", timer.dur)
            delta = run_acc - acc
            acc += (run_acc / run_num) - (acc / run_num)
            delta2 = run_acc - acc
            var += delta * delta2

        std = np.sqrt(var / nruns)
        accs[m] = rf"{acc*100:.2f}\pm {std*100:.2f}"

    for _, v in accs.items():
        print(v)


if __name__ == "__main__":
    main()
