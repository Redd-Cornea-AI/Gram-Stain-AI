# Data Schema

## Slide Manifest

The slide manifest is the only required input table:

```csv
slide_id,slide_path,label,split,patient_id
slide_a,/path/to/slide_a.svs,0,train,subject_a
slide_b,/path/to/slide_b.svs,1,val,subject_b
```

Required columns:

- `slide_id`: unique slide or bag identifier.
- `slide_path`: path to a WSI or ordinary image file.
- `label`: integer target label. Binary workflows use `0` and `1`.
- `split`: `train`, `val`, or `test`.

Optional column:

- `patient_id`: grouping identifier for patient-level aggregation.

Column names can be remapped in the YAML config. If `patient_id` is omitted, the framework treats each slide as its own group.

## Feature Manifest

`gram-stain-ai extract-features` writes:

```csv
slide_id,feature_path,label,split,patient_id
```

Each `feature_path` points to a per-slide CSV with `tile_path` and numeric feature columns:

```csv
tile_path,f0,f1,f2
outputs/tiles/slide_a/level_0/x0_y0.jpg,0.1,0.2,0.3
```

Training and inference ignore non-feature metadata columns such as `tile_path`, `x`, `y`, and `level`.
