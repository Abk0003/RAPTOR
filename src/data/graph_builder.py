#BUILDING NODES, EDGES AND CREATING NODE-EDGE RELATIONS OF OUR GRAPH
import os
import pandas as pd
import torch
from torch_geometric.data import Data
from tqdm import tqdm

#IMPORTING CONST AND FUNCTIONS FROM FEATURES.PY
from features import (
    HOST,
    TOKEN,
    TLD,
    MISC,
    MAX_TOKENS,
    one_hot,
    shannon_entropy,
    tokenize_url,
)

def build_graph(url,max_tokens = MAX_TOKENS):
    host, host_token, path_token = tokenize_url(url)
    hostl = min(len(host_token),MAX_TOKENS//2)
    pathl = MAX_TOKENS - hostl
    tokens = host_token[:hostl] + path_token[:pathl]

    node_name = []
    node_type = []
    def add_node(nodename,nodetype):
        index = len(node_name)
        node_name.append(nodename)
        node_type.append(nodetype)
        return index

    host_idx = add_node(host, HOST)
    token_idx = []
    for i in tokens:
        token_idx.append(add_node(i,TOKEN))
    tld = host.split(".")[-1] if host else ""
    tld_idx = add_node(tld, TLD)

    edge = []
    #HOST<->TOKEN EDGES
    for i in token_idx: #BIDIRECTIONAL EDGES
            edge.append((i,host_idx))
            edge.append((host_idx,i))
    #TLD<->TOKEN EDGES
    for i in token_idx: #BIDIRECTIONAL EDGES
            edge.append((i,tld_idx))
            edge.append((tld_idx,i))
    #HOST<->TLD EDGES
    edge.append((host_idx, tld_idx))
    edge.append((tld_idx, host_idx))

    edge_index = torch.tensor(edge, dtype=torch.long).t().contiguous()

    def build_node_feature(name, ntype):
        X = []
        for name, ntype in zip(name, ntype):
            feature = []
            feature += one_hot(ntype, 4)
            feature.append(shannon_entropy(name))
            feature.append(len(name))
            X.append(feature)
        return torch.tensor(X, dtype=torch.float)

    x = build_node_feature(node_name, node_type)

    return Data(x=x, edge_index=edge_index)













