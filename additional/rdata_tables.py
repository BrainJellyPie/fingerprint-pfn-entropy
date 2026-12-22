"""Abundance tables stored as R data files."""

import numpy as np, pandas as pd, rdata, warnings

warnings.filterwarnings("ignore")


def microbial(path):
    """Counts per taxon, summed over all samples of the GlobalPatterns data set."""
    o = rdata.read_rda(path)["GlobalPatterns"].otu_table
    x = np.asarray(getattr(o, ".Data", o), float)
    rows = bool(np.ravel(getattr(o, "taxa_are_rows", True))[0])
    return x.sum(1 if rows else 0)


def receptors(path):
    """Counts per receptor clonotype (CDR3 nucleotide sequence, V and J gene), summed over all samples of the immunarch data set."""
    d = pd.concat(rdata.read_rda(path)["immdata"]["data"].values())
    return d.groupby(["CDR3.nt", "V.name", "J.name"])["Clones"].sum().values.astype(float)


def paracou(path):
    """Numbers of trees per species of the Paracou forest plot."""
    return np.asarray(rdata.read_rda(path)["Paracou618.MC"]["Ns"], float)


def microbial_samples(path):
    """Counts per taxon for each of the 26 samples of the GlobalPatterns data set."""
    o = rdata.read_rda(path)["GlobalPatterns"].otu_table
    x = np.asarray(getattr(o, ".Data", o), float)
    if not bool(np.ravel(getattr(o, "taxa_are_rows", True))[0]):
        x = x.T
    return {f"sample {j + 1}": x[:, j] for j in range(x.shape[1])}


def receptor_samples(path):
    """Counts per clonotype for each repertoire of the immunarch data set."""
    d = rdata.read_rda(path)["immdata"]["data"]
    return {k: v.groupby(["CDR3.nt", "V.name", "J.name"])["Clones"].sum().values.astype(float) for k, v in d.items()}
