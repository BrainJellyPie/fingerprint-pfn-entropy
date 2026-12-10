# Input data

All data sets are public. Place the following files in this folder (or point the environment variable `FPPFN_DATA` to another folder).

| File | Content | Source |
|---|---|---|
| `freq_{lang}_50k.txt` | 50,000 most frequent subtitle words of each of the 23 languages (`ar cs da de el en es fa fi fr he hu id it ko nl pl pt ro ru sv tr vi`), one `word count` pair per line | https://github.com/hermitdave/FrequencyWords (`content/2016/{lang}/{lang}_50k.txt`) |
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

The identifier streams are read from the installed Python packages pandas, scikit-learn and matplotlib (test streams) and numpy and scipy (development streams); see `requirements.txt` for the versions.
