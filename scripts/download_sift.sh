#!/usr/bin/env bash
# Downloads SIFT1M (INRIA TEXMEX corpus) into data/sift/.
#   sift_base.fvecs         1,000,000 x 128 base vectors
#   sift_query.fvecs           10,000 x 128 queries
#   sift_groundtruth.ivecs     10,000 x 100 true nearest neighbors (L2), as base row indices
#   sift_learn.fvecs          100,000 x 128 training vectors (for k-means / IVF)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
if [ -f data/sift/sift_base.fvecs ]; then echo "already downloaded: data/sift/"; exit 0; fi
curl -fL --retry 3 -o data/sift.tar.gz ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
tar -xzf data/sift.tar.gz -C data
rm data/sift.tar.gz
ls -lh data/sift/
