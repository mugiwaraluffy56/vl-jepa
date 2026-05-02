# Dataset Directory

Place your training and validation data here following one of the supported layouts.

## Supported Layouts

### 1. JSON metadata file (recommended)

```
dataset/
  train/
    metadata.json
    image_0001.jpg
    image_0002.jpg
    ...
  val/
    metadata.json
    image_0001.jpg
    ...
```

`metadata.json` format:
```json
[
  {"image": "image_0001.jpg", "caption": "a dog running on the beach"},
  {"image": "image_0002.jpg", "caption": "a sunset over the mountains"}
]
```

### 2. TSV file (tab-separated)

```
dataset/
  train/
    captions.tsv      # image_relative_path\tcaption
    image_0001.jpg
    ...
```

### 3. Auto-discovery (image + companion .txt file)

```
dataset/
  train/
    image_0001.jpg
    image_0001.txt    # "a dog running on the beach"
    image_0002.jpg
    image_0002.txt
```

## Sample Data

Run the script below to generate a small synthetic dataset for testing:

```bash
python dataset/generate_sample_data.py
```

This creates 64 training images and 16 validation images in `dataset/train/` and `dataset/val/`.

## Config

Set `data.data_root` in `config.yaml` to point to this folder:

```yaml
data:
  data_root: dataset/
```
