# Weights

Weights are distributed through GitHub Releases, not Git history.

Expected primary archive:

```text
gram-stain-ai-primary-v1.0.0-weights.tar.gz
manifest.json
thresholds.json
SHA256SUMS
mil/fold_0.pth
mil/fold_1.pth
mil/fold_2.pth
mil/fold_3.pth
mil/fold_4.pth
embedders/embedder-low.pth
embedders/embedder-high.pth
```

The embedder files are included only when the released model requires SimCLR features. BMCA-CLIP is referenced externally from Hugging Face and should be downloaded by the user or by the optional CLIP workflow.

Use a released fold ensemble like this:

```bash
tar -xzf gram-stain-ai-primary-v1.0.0-weights.tar.gz -C weights/primary
gram-stain-ai predict \
  --config configs/gram_stain_example.yaml \
  --features outputs/features/feature_manifest.csv \
  --weights weights/primary/mil \
  --thresholds weights/primary/thresholds.json \
  --output outputs/predictions.csv
```

The release archive includes checksums. Verify them after download:

```bash
cd weights/primary
sha256sum -c SHA256SUMS
```
