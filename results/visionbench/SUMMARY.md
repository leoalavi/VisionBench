# VisionBench results

Generated from the JSON files in this folder. Do not edit the tables by hand: run
`python -m visionbench report`. See [the protocol](../../docs/VISIONBENCH.md) and
[model licences](../../docs/MODEL_LICENSES.md).

### Accuracy

| Method | Model | Test accuracy | Macro F1 | Trained params | Training time | Weights licence | Commercial use |
|:--|:--|--:|--:|--:|--:|:--|:--:|
| Historical checkpoint | ResNet-18 | 87.48% ± 0.65 | 87.45% | 5,130 | not recorded | BSD-3-Clause (torchvision) | Yes |
| Zero-shot | SigLIP 2 Base/16 | 94.10% ± 0.46 | 94.15% | 0 | none | Apache-2.0 | Yes |
| Linear probe | DINOv2 ViT-S/14 | 97.47% ± 0.31 | 97.47% | 3,850 | 7.2 min | Apache-2.0 | Yes |
| Linear probe | SigLIP 2 Base/16 | 96.77% ± 0.35 | 96.77% | 7,690 | 14.3 min | Apache-2.0 | Yes |
| Linear probe | ConvNeXt V2 Tiny | 96.35% ± 0.37 | 96.35% | 7,690 | 9.7 min | CC-BY-NC-4.0 | **No** |
| Linear probe | ConvNeXt Tiny | 94.45% ± 0.45 | 94.45% | 7,690 | 6.9 min | MIT | Yes |
| Linear probe | ResNet-18 | 87.59% ± 0.65 | 87.56% | 5,130 | 2.4 min | BSD-3-Clause (torchvision) | Yes |
| Fine-tuned | ResNet-18 | 93.08% ± 0.50 | 93.07% | 8,398,858 | 10.3 min | BSD-3-Clause (torchvision) | Yes |

### Efficiency

| Model | Size | CPU latency | MPS latency | CPU peak memory | MPS memory |
|:--|--:|--:|--:|--:|--:|
| ResNet-18 | 42.7 MB | 11.2 ms | 4.1 ms | 526 MB | 1113 MB |
| ConvNeXt Tiny | 106.2 MB | 25.2 ms | 10.3 ms | 609 MB | 1221 MB |
| ConvNeXt V2 Tiny | 106.3 MB | 32.2 ms | 11.3 ms | 699 MB | 1221 MB |
| DINOv2 ViT-S/14 | 84.2 MB | 22.0 ms | 8.4 ms | 390 MB | 1195 MB |
| SigLIP 2 Base/16 | 354.4 MB | 56.4 ms | 21.1 ms | 688 MB | 1535 MB |
| SigLIP 2 Base/16 (with text tower) | 1431.2 MB | 58.9 ms | 20.9 ms | 1600 MB | 2607 MB |
