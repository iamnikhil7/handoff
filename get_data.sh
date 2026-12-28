#!/bin/sh
set -e
mkdir -p data
B=https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data
curl -fsSL $B/train.csv -o data/train.csv
curl -fsSL $B/test.csv -o data/test.csv
curl -fsSL https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json -o data/clinc.json
