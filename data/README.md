# Input data

All data sets are public. Place the following files in this folder (or point the environment variable `FPPFN_DATA` to another folder).

| File | Content | Source |
|---|---|---|
| `freq_{lang}_50k.txt` | 50,000 most frequent subtitle words of each of the 23 languages (`ar cs da de el en es fa fi fr he hu id it ko nl pl pt ro ru sv tr vi`), one `word count` pair per line | https://github.com/hermitdave/FrequencyWords (`content/2018/{lang}/{lang}_50k.txt`) |
| `surnames.csv` | US surname counts with a `count` column | https://github.com/fivethirtyeight/data/tree/master/most-common-name |
| `mnist_train_images.gz` | MNIST training images (IDX format, gzipped) | http://yann.lecun.com/exdb/mnist/ |
| `fashion_train_images.gz` | Fashion-MNIST training images (IDX format, gzipped) | https://github.com/zalandoresearch/fashion-mnist |
| `jsb16.json` | Bach chorales at sixteenth-note resolution (`train`, `valid`, `test`) | https://github.com/czhuang/JSB-Chorales-dataset |
| `BCI.rda` | Barro Colorado Island tree census | R package vegan (`data/BCI.rda`), https://cran.r-project.org/package=vegan |
| `ecoli_genome.fasta` | *E. coli* K-12 MG1655 genome | NCBI RefSeq NC_000913.3 |
| `bsub_genome.fasta` | *B. subtilis* 168 genome | NCBI RefSeq NC_000964.3 |
| `yeast_chrIV.fasta` | *S. cerevisiae* S288C chromosome IV | NCBI RefSeq NC_001136.10 |
| `ecoli_proteome.fasta`, `bsub_proteome.fasta`, `yeast_proteome.fasta` | Reference proteomes | UniProt UP000000625, UP000001570, UP000002311 |
| `gutenberg.zip` | Project Gutenberg texts of the NLTK data collection (`gutenberg/*.txt`) | https://www.nltk.org/nltk_data/ |
| `tinyshakespeare.txt` | Shakespeare excerpts | https://github.com/karpathy/char-rnn |
| `big.txt` | Mixed English text corpus | https://norvig.com/big.txt |
| `nsmc_train.txt` | Korean movie reviews | https://github.com/e9t/nsmc |

## Second confirmation set

These files belong in the subfolder `additional/` (or in the folder of the environment variable `FPPFN_ADDITIONAL`).

| File or folder | Content | Source |
|---|---|---|
| `{lang}_full.txt` | Complete subtitle word lists of `ar fr ru tr` | https://github.com/hermitdave/FrequencyWords (`content/2016/{lang}/{lang}_full.txt`) |
| `lang2016/{lang}_full.txt` | Complete subtitle word lists of the 23 languages | https://github.com/hermitdave/FrequencyWords (`content/2016/{lang}/{lang}_full.txt`) |
| `GlobalPatterns.RData` | Microbial taxa in 26 samples | R package phyloseq (`data/`), https://github.com/joey711/phyloseq |
| `immdata.rda` | T-cell receptors of 12 repertoires | R package immunarch (`data/`), https://github.com/immunomind/immunarch |
| `Paracou618.RData` | Tree species of the Paracou forest | R package entropart (`data/Paracou618.rda`), https://cran.r-project.org/package=entropart |
| `europarl_raw/` | Proceedings of the European Parliament | NLTK data collection (`europarl_raw`), https://www.nltk.org/nltk_data/ |
| `corpora/` | Reuters news, film reviews and Brown corpus (folders `reuters`, `movie_reviews`, `brown`) | NLTK data collection, https://www.nltk.org/nltk_data/ |
| `redis/` | Source code of Redis 7.2.4 | https://github.com/redis/redis |
| `guava/` | Source code of Guava 33.0.0 | https://github.com/google/guava |
| `three/` | npm package three 0.160.0 (release r160), unpacked | https://github.com/mrdoob/three.js |

The identifier streams are read from the installed Python packages pandas, scikit-learn and matplotlib (test streams) and numpy and scipy (development streams); see `requirements.txt` for the versions.

The corpora of the Python libraries are read in the directory order of the file system, which determines the position of the windows. The predictions in `results/` of the Supplementary Software belong to the samples of the article.
