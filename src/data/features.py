import math
import re
import typing as t
from urllib.parse import urlparse
from collections import Counter

import torch
from torch_geometric.data import Data

#config
TOKEN_SPLIT_RE = re.compile(r"[./?&#=_\-]+")
MAX_TOKENS = 20        # cap to keep graphs small
EMBED_DIM = 8          # node feature size

# node type IDs
HOST, TOKEN, TLD, MISC = 0, 1, 2, 3

def shannon_entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    probs = [c/len(s) for c in counts.values()]
    res = -sum(p*math.log2(p) for p in probs)
    return res
def one_hot(i,n):
    v = [0.0]*n
    v[i] = 1.0
    return v
def tokenize_url(url):
    parsed = urlparse(url if "://" in url else "http://"+url)
    host = parsed.hostname or ""
    path = parsed.path or ""
    host_tokens = [t for t in re.split(r"[.\-]", host) if t]
    path_tokens = [t for t in TOKEN_SPLIT_RE.split(path) if t]
    return host, host_tokens, path_tokens




