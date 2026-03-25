import os
import pandas as pd
import torch
from torch_geometric.data import Data
from tqdm import tqdm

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
    host, host_tokens, path_tokens = tokenize_url(url)
    tokens = (host_tokens + path_tokens)[:max_tokens]
    X = []
    node_types = []
    names = []

    def add_nodes(name,ntype):



