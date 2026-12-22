"""Second confirmation set: 11 token streams and seven frequency tables."""

import os, re, glob, sys, pathlib, numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from paths import DATA
import evalsets
from eval_confirmation import seq, prots

ADDITIONAL = os.environ.get("FPPFN_ADDITIONAL", DATA + "/additional")
WORD = r"[^\W\d_]+(?:'[^\W\d_]+)*"
IDENT = r"[A-Za-z_][A-Za-z_0-9]*"


def _europarl(lang):
    fs = sorted(glob.glob(f"{ADDITIONAL}/europarl_raw/{lang}/*"))
    return evalsets._words("\n".join(open(f, encoding="utf8").read() for f in fs), WORD)


def _source(folder, ext):
    fs = sorted(
        p for p in glob.glob(f"{ADDITIONAL}/{folder}/**/*", recursive=True) if p.endswith(ext) and os.path.isfile(p)
    )
    return evalsets._as_integers(
        re.findall(IDENT, "\n".join(open(f, encoding="utf8", errors="ignore").read() for f in fs))
    )


def _protein(fn, k=3):
    return np.concatenate([evalsets._kmer_tokens(p, k, evalsets.AA) for p in prots(fn) if len(p) >= k])


def streams():
    return {
        "Parliament, Finnish": _europarl("finnish"),
        "Parliament, French": _europarl("french"),
        "Parliament, German": _europarl("german"),
        "Parliament, Spanish": _europarl("spanish"),
        "Redis, C": _source("redis/src", (".c", ".h")),
        "Guava, Java": _source("guava/guava/src", (".java",)),
        "three.js, JavaScript": _source("three/package/src", (".js",)),
        "B. subtilis genome, 8-mers": evalsets._kmer_tokens(seq("bsub_genome.fasta"), 8, "ACGT"),
        "Yeast chr. IV, 8-mers": evalsets._kmer_tokens(seq("yeast_chrIV.fasta"), 8, "ACGT"),
        "B. subtilis proteome, 3-mers": _protein("bsub_proteome.fasta"),
        "Yeast proteome, 3-mers": _protein("yeast_proteome.fasta"),
    }


def _complete_list(lang):
    c = [l.rsplit(" ", 1)[1] for l in open(f"{ADDITIONAL}/{lang}_full.txt", encoding="utf8") if " " in l.strip()]
    return np.array(c, float)


def tables():
    import rdata_tables

    d = {
        "Arabic words, full list": _complete_list("ar"),
        "French words, full list": _complete_list("fr"),
        "Russian words, full list": _complete_list("ru"),
        "Turkish words, full list": _complete_list("tr"),
        "Microbial taxa": rdata_tables.microbial(f"{ADDITIONAL}/GlobalPatterns.RData"),
        "T-cell receptors": rdata_tables.receptors(f"{ADDITIONAL}/immdata.rda"),
        "Paracou tree species": rdata_tables.paracou(f"{ADDITIONAL}/Paracou618.RData"),
    }
    return {k: v[v > 0] / v[v > 0].sum() for k, v in d.items()}


def large_corpora():
    """Three text corpora of more than a million words: news (Reuters), film reviews and the Brown corpus, whose part-of-speech tags are removed."""
    read = lambda pat: [open(f, encoding="latin-1").read() for f in sorted(glob.glob(f"{ADDITIONAL}/corpora/{pat}"))]
    return {
        "Reuters news": evalsets._words("\n".join(read("reuters/training/*") + read("reuters/test/*")).lower()),
        "Film reviews": evalsets._words("\n".join(read("movie_reviews/*/*.txt")).lower()),
        "Brown corpus": evalsets._words(
            " ".join(re.sub(r"/[^\s/]+(?=\s|$)", " ", t) for t in read("brown/c[a-r][0-9][0-9]")).lower()
        ),
    }
