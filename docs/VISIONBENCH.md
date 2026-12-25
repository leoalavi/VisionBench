# VisionBench

VisionBench compares modern pretrained vision backbones on CIFAR-10 under one
protocol. It sits next to the original project and does not change the original
models, results, scripts or CLI. The repository was previously named
`CIFAR-10-Image-Classification`.

## Protocol

| Step | Rule |
|:--|:--|
| Split | The 50,000 official training images become 45,000 train and 5,000 validation, stratified, seed 42. The split's hash is stored in every result. |
| Selection | Regularisation strength and fine-tuning epoch are chosen on **validation** accuracy. |
| Test | The 10,000 official test images are scored after selection has finished. The probe selection function does not accept test data. |
| Preprocessing | Images are centre-cropped to a square and resized to 224. Interpolation and normalisation follow each checkpoint. |
| Linear probe | Frozen backbone and L2-regularised logistic regression (L-BFGS), with the same grid for every model. |
| Zero-shot | SigLIP 2 with one fixed prompt, `This is a photo of {label}.` No labels are used. |
| Fine-tuned | Only the last network stage and the head are updated, starting from the linear probe. |
| Historical | The original checkpoint is re-scored with its original preprocessing. |

**The historical score is not directly comparable.** The original scripts chose
their best epoch by test accuracy, which makes 87.48% slightly optimistic. It is
preserved as published. The ResNet-18 linear probe row is its leakage-free counterpart.

## Efficiency measurements

Each model runs in a fresh process, in float32, on random preprocessed tensors.
Latency is the median for one image after warm-up. CPU memory is the increase in
peak resident memory from loading and running the model, including a batch of 16.
MPS memory is what the Metal driver has allocated at the end. Results depend on
hardware and are recorded with the software versions in `efficiency.json`.

A second full run on the same machine agreed within about 6% for CPU latency and
memory, and within about 15% for MPS latency. Do not read meaning into smaller gaps.

## Recommendation

**Use DINOv2 ViT-S/14 with a linear probe as the default.** Full figures are in
[SUMMARY.md](../results/visionbench/SUMMARY.md).

| Option | Decision | Why |
|:--|:--|:--|
| DINOv2 ViT-S/14 | **Default** | Highest validation (97.82%) and test (97.47%) accuracy, lowest CPU memory, 84 MB, Apache-2.0 |
| SigLIP 2 Base/16 | For text search or custom labels | The only model here that relates images to text. About 2.5 times slower, and 1.4 GB with its text tower |
| ResNet-18, fine-tuned | If latency matters most | About half the latency of DINOv2 and half its size, but 4.4 points less accurate |
| ConvNeXt Tiny | Not preferred | Permissive licence, but larger, slower and less accurate than DINOv2 |
| ConvNeXt V2 Tiny | **Excluded** | Weights are CC-BY-NC, so commercial use is not allowed |

DINOv2 also ranks first on validation accuracy alone, so the choice does not
depend on the test set.

This recommends a *backbone*. The shipped head knows only the ten CIFAR-10
classes: a real product needs its own data, head and evaluation. Read the
training-data notes in [MODEL_LICENSES.md](MODEL_LICENSES.md) before a commercial launch.

## Commands

```bash
python -m visionbench list                                        # models and licences
python -m visionbench run configs/visionbench/dinov2-small__linear_probe.toml
python -m visionbench measure                                     # latency, size, memory
python -m visionbench report                                      # tables from result files

python -m visionbench classify examples/cat.png --model dinov2-small
python -m visionbench classify examples/cat.png --labels cat dog car
python -m visionbench similarity examples/cat.png "a photo of a cat" "a photo of a car"
python -m visionbench embed examples/cat.png
python -m visionbench --allow-noncommercial classify examples/cat.png --model convnextv2-tiny
```

### Reproducing every result

```bash
# Train and evaluate. Order matters: fine-tuning starts from the linear probe.
python -m visionbench run \
  configs/visionbench/resnet18__historical.toml \
  configs/visionbench/resnet18__linear_probe.toml \
  configs/visionbench/dinov2-small__linear_probe.toml \
  configs/visionbench/convnext-tiny__linear_probe.toml \
  configs/visionbench/convnextv2-tiny__linear_probe.toml \
  configs/visionbench/siglip2-base__linear_probe.toml \
  configs/visionbench/siglip2-base__zero_shot.toml \
  configs/visionbench/resnet18__fine_tuned.toml

python -m visionbench measure   # with nothing else running
python -m visionbench report    # paste the tables into SUMMARY.md and README.md
pytest -q                       # fails if the documented tables are out of date
```

This takes about an hour on an Apple M4. Seeds, split and weight revisions are
fixed, and each result records its software versions. GPU arithmetic is not fully
deterministic, so expect small differences. For the exact package versions used,
see [UPGRADING.md](UPGRADING.md).

`run` overwrites the matching file in `results/visionbench/`. It never writes to
the original project's results.

The first `run` downloads CIFAR-10 to `data/cifar10/` and caches features in
`data/visionbench-features/`. Both are git-ignored. Fine-tuning needs that
model's linear probe to exist first. Use `--device cpu` before the command to
force CPU execution.

## Explanations

| Model | Method | Reason |
|:--|:--|:--|
| ResNet-18, ConvNeXt | Grad-CAM | Spatial feature maps feed the classifier directly. |
| SigLIP 2 | Grad-CAM on patch tokens | Attention pooling passes gradients to the patch tokens. |
| DINOv2 | Gradient-weighted attention rollout | The classifier reads only the CLS token, so final patch tokens get no gradient. |

Heatmaps show sensitivity, not reasoning. The original `gradcam.py` is unchanged.

## Using VisionBench from another application

`VisionService` is the integration point. It returns plain dataclasses, and
`to_dict()` adds a schema version for use over HTTP or a queue.

```python
from PIL import Image
from visionbench.inference import VisionService

service = VisionService()                       # refuses non-commercial weights
image = Image.open("photo.jpg")

service.embed(image).to_dict()                  # DINOv2 vector, for image-to-image search
service.embed(image, "siglip2-base")            # shares a space with embed_text()
service.embed_text("a handwritten diagram")
service.classify_zero_shot(image, ["poster", "timetable"]).evaluated   # False
```

- Only compare embeddings with the same `space`. It changes with the weights, so
  store it next to each vector and re-embed when it differs.
- `evaluated` is `True` only for the CIFAR-10 classes, which have a measured score.

### Possible future consumers

No integration exists today, and no other repository has been changed. The table
lists what each project would need before it could rely on VisionBench.

| Project | Candidate use | Needed first |
|:--|:--|:--|
| Syllabus Sync | Grouping uploaded images by type | A labelled sample of real uploads and measured accuracy |
| Sylla | Image embeddings as retrieval context | A retrieval evaluation on its own content |
| Campus Navigation | Place recognition | Rights-cleared campus photos, a trained head and field testing |
| KnowledgeFlow | Text-to-image search | A relevance benchmark on its own library |

**CIFAR-10 heads recognise ten classes** (airplane, automobile, bird, cat, deer,
dog, frog, horse, ship, truck). They cannot recognise university buildings or
educational documents, and nothing here has been evaluated for those tasks.
SigLIP 2 is not an OCR system and should not be used to read documents.

## Adding a model

1. Check the licence in the publisher's own repository and add it to
   [MODEL_LICENSES.md](MODEL_LICENSES.md).
2. Register a `ModelSpec` with a pinned revision in `visionbench/registry.py`,
   and a builder in `backbones.py` if none fits.
3. Add a config, run it, then run `measure` and update the tables with `report`.
   Tests fail if the documented tables differ from the result files.

## Limits on uploaded images

Both demo tabs accept images from anyone, so the work per image is bounded.

| Limit | Value | Applies to |
|:--|:--|:--|
| Upload size | 30 MB | Both tabs |
| Decoded pixels | 64 million, refused before decoding | Both tabs |
| Aspect ratio | Ends trimmed beyond 4:1 before resizing | Original MobileNetV2 and ResNet-18 |
| Letterbox side | 8,000 px | Original Custom CNN |
| Crop | Central square, before resizing | VisionBench models |
| Heatmap side | 1,024 px | VisionBench explanations |

Ordinary photos are below the limits on the original models, so their
preprocessing is unchanged. The pixel and upload limits are set in `app.py`. Code
that calls `VisionService` directly must set its own.

## Troubleshooting

**`bad err=11 in Xbyak::Error`, then "Python quit unexpectedly" on macOS.**
PyTorch 2.16 reads `hw.optional.neon` and `hw.optional.floatingpoint` from the
kernel while its library loads, and aborts if either query is refused. Some
process sandboxes refuse them. Run Python outside that sandbox. PyTorch 2.12
was not affected. It is not a fault in the models or the data.

## Limitations

- CIFAR-10 images are 32×32 and are upscaled to 224×224. Rankings may differ on
  natural-resolution images.
- CIFAR-10 has known near-duplicates between its training and test sets, and
  web-scale pretraining data may include its images. Neither is corrected here.
- **Single run.** Each trained result comes from one seed (42). The intervals cover
  test-set sampling error only, not variation between training runs. DINOv2 leads
  SigLIP 2 by 0.7 points, so repeat with several seeds before relying on a gap that small.
- **Historical leakage.** The original scripts chose their epoch on the test set.
  This affects the historical row only and cannot be corrected without retraining.
- The backbones differ in pretraining data as well as architecture, so this is a
  comparison of available checkpoints, not of architectures alone.
