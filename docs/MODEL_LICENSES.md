# Model Licences

Checked on 2026-12-25 against each publisher's own repository, not only the
Hugging Face model card. This is an engineering summary, not legal advice.

| Model | Weights | Licence applied | Commercial use | Redistribution |
|:--|:--|:--|:--:|:--|
| ResNet-18 | torchvision `IMAGENET1K_V1` | BSD-3-Clause | Yes | Keep the copyright notice |
| ConvNeXt Tiny | `facebook/convnext-tiny-224` | [MIT](https://github.com/facebookresearch/ConvNeXt#license) | Yes | Keep the copyright notice |
| ConvNeXt V2 Tiny | `facebook/convnextv2-tiny-22k-224` | [CC-BY-NC](https://github.com/facebookresearch/ConvNeXt-V2#license) | **No** | Non-commercial only, with attribution |
| DINOv2 ViT-S/14 | `facebook/dinov2-small` | [Apache-2.0](https://github.com/facebookresearch/dinov2#license) | Yes | Include the licence and notices |
| SigLIP 2 Base/16 | `google/siglip2-base-patch16-224` | [Apache-2.0](https://huggingface.co/google/siglip2-base-patch16-224) | Yes | Include the licence and attribution |

Exact revisions are pinned in [`visionbench/registry.py`](../visionbench/registry.py).

## What this repository contains

| File | Contents | Committed |
|:--|:--|:--:|
| Pretrained backbones | Downloaded from the publisher at runtime | No |
| `visionbench/heads/*.safetensors` | Linear heads trained here on MIT, BSD and Apache-2.0 backbones | Yes |
| ConvNeXt V2 head | Trained on a CC-BY-NC backbone | No |
| Fine-tuned ResNet-18 | Contains modified torchvision weights | No |

The last two are written to the git-ignored `checkpoints/visionbench/` folder.
ConvNeXt V2's measured scores are published for comparison. No ConvNeXt V2 weights are.

Three controls keep it apart from commercial use:

1. `VisionService` raises `LicenseError` unless `commercial_only=False` is passed.
   The CLI needs `--allow-noncommercial`.
2. The Gradio demo lists commercially usable models only.
3. Tests read the licence stored inside each committed head and fail on a restricted one.

`run` and `measure` do load ConvNeXt V2 when asked, because they are research
tools. Do not run them on it for commercial work.

## Points to note

- **ConvNeXt V2 has conflicting labels.** Its Hugging Face card says Apache-2.0,
  but the publisher's repository says that the ImageNet pre-trained and
  fine-tuned models are CC-BY-NC. VisionBench applies the stricter term.
  `VisionService` refuses this model by default, the demo does not offer it, and
  its trained head is not committed. ConvNeXt Tiny (V1) is the permissive alternative.
- **DINOv3 is not used.** Its weights are under Meta's custom DINOv3 License,
  which has not been accepted for this project. DINOv2 is used instead. Only the
  original DINOv2 models are Apache-2.0: the XRay-DINO and Cell-DINO weights in
  the same upstream repository are for non-commercial research.
- **SigLIP 2.** The model card says Apache-2.0. The upstream README licenses
  software as Apache-2.0 and "other materials" as CC-BY-4.0. Both allow
  commercial use; keep attribution to satisfy either reading.
- **Training data.** ResNet-18 and both ConvNeXt models were trained on ImageNet,
  whose access terms are for non-commercial research. torchvision warns that
  weights may inherit terms from their training data. DINOv2 and SigLIP 2 were
  trained on other web-scale data. Take legal advice before a commercial launch.
- **CIFAR-10** is published for research without an explicit licence. The
  heads in `visionbench/heads/` were trained on it. A commercial product should
  train its own heads on data that it has the rights to use.
