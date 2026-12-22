"""Development and test sets (frequency tables and token streams)."""

import os, re, gzip, json, zipfile, numpy as np, pandas as pd
from paths import DATA


def _freq(lang):
    c = np.array(
        [
            float(l.rsplit(" ", 1)[1])
            for l in open(f"{DATA}/freq_{lang}_50k.txt", encoding="utf8").read().strip().split("\n")
        ]
    )
    return c


def _patches(fn):
    with gzip.open(f"{DATA}/{fn}") as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    Xb = (X[:10000] > 127).astype(np.int64)
    code = np.zeros((10000, 13, 13), dtype=np.int64)
    b = 0
    for i in range(4):
        for j in range(4):
            code += Xb[:, i : i + 26 : 2, j : j + 26 : 2][:, :13, :13] << b
            b += 1
    c = np.bincount(code.ravel(), minlength=65536).astype(float)
    return c[c > 0]


def _genome():
    return "".join(l.strip() for l in open(f"{DATA}/ecoli_genome.fasta") if not l.startswith(">"))


def _kmer_tokens(seq, k, alphabet):
    m = {ch: i for i, ch in enumerate(alphabet)}
    a = np.array([m.get(ch, -1) for ch in seq], np.int64)
    B = len(alphabet)
    ok = a >= 0
    code = np.zeros(len(a) - k + 1, np.int64)
    valid = np.ones(len(a) - k + 1, bool)
    for j in range(k):
        code = code * B + np.maximum(a[j : len(a) - k + 1 + j], 0)
        valid &= ok[j : len(a) - k + 1 + j]
    return code[valid]


def _proteins():
    txt = open(f"{DATA}/ecoli_proteome.fasta").read()
    return [s.replace("\n", "") for s in re.split(r">[^\n]*\n", txt) if s]


AA = "ACDEFGHIKLMNPQRSTVWY"


def _protein_kmers(k):
    return np.concatenate([_kmer_tokens(p, k, AA) for p in _proteins() if len(p) >= k])


def _chords():
    J = json.load(open(f"{DATA}/jsb16.json"))
    seq = []
    for split in ("train", "valid", "test"):
        for piece in J[split]:
            for ch in piece:
                seq.append(tuple(sorted(int(x) for x in ch)))
    _, inv = np.unique(np.array([hash(t) for t in seq]), return_inverse=True)
    return inv


def _bci():
    import pyreadr

    return list(pyreadr.read_r(f"{DATA}/BCI.rda").values())[0].values.sum(0).astype(float)


def iid_sets(which):
    if which == "dev":
        d = {
            "Words (English)": _freq("en"),
            "Words (German)": _freq("de"),
            "Words (Korean)": _freq("ko"),
            "US surnames": pd.read_csv(f"{DATA}/surnames.csv")["count"].values.astype(float),
            "MNIST 4x4 patches": _patches("mnist_train_images.gz"),
        }
    else:
        g = _genome()
        d = {
            "Words (French)": _freq("fr"),
            "Words (Russian)": _freq("ru"),
            "Words (Turkish)": _freq("tr"),
            "Words (Arabic)": _freq("ar"),
            "Fashion-MNIST 4x4 patches": _patches("fashion_train_images.gz"),
            "E. coli genome 8-mers": np.bincount(_kmer_tokens(g, 8, "ACGT")).astype(float),
            "E. coli genome 11-mers": np.bincount(_kmer_tokens(g, 11, "ACGT")).astype(float),
            "E. coli protein 3-mers": np.bincount(_protein_kmers(3)).astype(float),
            "Bach chorale chords": np.bincount(_chords()).astype(float),
            "BCI tree species": _bci(),
        }
    return {k: (v[v > 0] / v[v > 0].sum()) for k, v in d.items()}


def _as_integers(tokens):
    d = {}
    return np.fromiter((d.setdefault(t, len(d)) for t in tokens), dtype=np.int64)


def _words(text, pat=r"[a-z']+"):
    return _as_integers(re.findall(pat, text.lower()))


def _identifiers(pkgname):
    import importlib

    pkg = importlib.import_module(pkgname)
    txt = []
    for root, _, files in os.walk(os.path.dirname(pkg.__file__)):
        for f in sorted(files):
            if f.endswith(".py"):
                txt.append(open(os.path.join(root, f), encoding="utf8", errors="ignore").read())
    return _as_integers(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", "\n".join(txt)))


def stream_sets(which):
    z = zipfile.ZipFile(f"{DATA}/gutenberg.zip")
    G = lambda f: z.read("gutenberg/" + f).decode("latin-1")
    if which == "dev":
        ko = [
            l.split("\t")[1]
            for l in open(f"{DATA}/nsmc_train.txt", encoding="utf8").read().split("\n")[1:]
            if l.count("\t") == 2
        ]
        return {
            "Shakespeare (tiny)": _words(open(f"{DATA}/tinyshakespeare.txt", encoding="utf8").read()),
            "Norvig big.txt": _words(open(f"{DATA}/big.txt", encoding="utf8", errors="ignore").read()),
            "NSMC Korean syllables": _as_integers(ch for ch in "".join(ko) if not ch.isspace()),
            "Moby Dick": _words(G("melville-moby_dick.txt")),
            "Emma": _words(G("austen-emma.txt")),
            "KJV Bible": _words(G("bible-kjv.txt")),
            "numpy identifiers": _identifiers("numpy"),
            "Chesterton (3 novels)": _words(
                G("chesterton-ball.txt") + G("chesterton-brown.txt") + G("chesterton-thursday.txt")
            ),
            "Whitman": _words(G("whitman-leaves.txt")),
            "Milton": _words(G("milton-paradise.txt")),
            "scipy identifiers": _identifiers("scipy"),
        }
    g = _genome()
    return {
        "Austen, Sense and Sensibility": _words(G("austen-sense.txt")),
        "Austen, Persuasion": _words(G("austen-persuasion.txt")),
        "Edgeworth, Parent's Assistant": _words(G("edgeworth-parents.txt")),
        "Bryant, Stories": _words(G("bryant-stories.txt")),
        "pandas identifiers": _identifiers("pandas"),
        "scikit-learn identifiers": _identifiers("sklearn"),
        "matplotlib identifiers": _identifiers("matplotlib"),
        "E. coli genome 8-mer stream": _kmer_tokens(g, 8, "ACGT"),
        "E. coli proteome 3-mer stream": _protein_kmers(3),
    }
