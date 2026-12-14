# text.similarity

Groups Portuguese documents by what they are about, without labels. Point it at a folder of `.txt` files and it returns a group for each file, the words that describe each group and a dendrogram.

I wrote the first version at a consulting firm to group invoice texts before review. This version runs on a synthetic corpus of 48 expense descriptions in four themes (energy bills, vehicle maintenance, pest control and cleaning, internet and software), each mixed with sentences that all documents share.

![Dendrogram of the 48 sample documents](results/dendrogram.png)

## Result on the sample corpus

```text
48 documents -> 5 groups (silhouette 0.589)
  group 1 (12 docs): equipe, base, plano, telefonia, móvel
  group 2 (4 docs): placa, caminhonete, oficina, revisão, veículo
  group 3 (8 docs): troca, caminhão, óleo, filtro, pastilha
  group 4 (12 docs): energia, elétrico, conta, consumo, pagamento
  group 5 (12 docs): limpeza, controle, serviço, dedetização, praga
Adjusted Rand index against labels.csv: 0.917
```

Three themes come back exactly. Vehicle maintenance splits in two: documents about workshop visits and the pickup's scheduled service on one side, documents about oil, filters and brake pads on the other. The silhouette score is slightly higher at five groups (0.589) than at four (0.565), so the split is what the data supports. The full curve is in [`results/silhouette.csv`](results/silhouette.csv).

## How it works

1. Each document becomes the average spaCy vector of its content words. Stop words, numbers and punctuation are left out because every document has them and they pull the vectors together.
2. Ward linkage builds the tree on the normalised vectors.
3. The tree is cut at every k from 2 to `--max-k`, and the k with the best cosine silhouette score wins.
4. The most frequent lemmas in each group give it a readable label.

## Run it

```bash
pip install -r requirements.txt
python -m spacy download pt_core_news_md
python sample_data/make_samples.py              # rebuilds the sample corpus
python cluster_documents.py --input sample_data/docs --truth sample_data/labels.csv
pytest
```

Use `--input` with your own folder of `.txt` files; `--truth` is optional. Results go to `results/`: `clusters.csv`, `silhouette.csv` and `dendrogram.png`.
