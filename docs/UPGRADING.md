# Upgrading the environment

VisionBench adds two packages, declares a third and raises two minimum versions.

| Package | Before | Now | Why |
|:--|:--|:--|:--|
| `transformers` | not used | `>=5.13.0,<6.0.0` | DINOv2, SigLIP 2 and ConvNeXt. Earlier 5.x releases fail with SigLIP 2. The major version is capped because its API changes between majors |
| `safetensors` | not used | `>=0.4.3` | Stores the trained heads without pickle, so loading one cannot run code |
| `requests` | not declared | `>=2.28.1` | Gradio 5 imports it without declaring it, and recent `huggingface_hub` releases no longer install it |
| `torch` | `>=2.1.0` | `>=2.6.0` | Minimum that `transformers` 5 supports |
| `torchvision` | `>=0.16.0` | `>=0.21.0` | The release that matches PyTorch 2.6 |

`app.py` imports VisionBench, so it does not start until these are installed.
VisionBench needs Python 3.11 or later. `runtime.txt` specifies 3.11.

The full test suite was run with Python 3.11 on the pinned and the lowest allowed
versions, and with Python 3.14 on an upgraded copy of an existing environment.

## Safe procedure

Build a second environment and switch only when it works. Your current one is
not modified, so going back needs no reinstall.

```bash
python3.11 -m venv venv
venv/bin/python -m pip install -r requirements-dev.txt -c constraints-tested.txt
venv/bin/python -m pytest -q
venv/bin/python app.py
```

`constraints-tested.txt` pins the versions used for the published results. Leave
out `-c constraints-tested.txt` to get the newest compatible releases. Both
`venv/` and `.venv/` are git-ignored.

**To go back:** keep using `.venv` and check out `main`.

### Upgrading `.venv` in place

This is quicker, but record the current state first:

```bash
.venv/bin/python -m pip freeze > .venv/before-visionbench.txt
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

**To go back:** check out `main`, then run
`.venv/bin/python -m pip install -r .venv/before-visionbench.txt`. The added
packages stay installed but are not used.

## Before deploying to the Hugging Face Space

The Space has its own Git history (the `hf` remote) and is not affected by
commits or pushes to GitHub. Before a deployment:

- The Space pins Gradio 5.29.0 in its README header. The test suite passes with
  that version.
- **The Space has an existing rebuild risk.** A fresh install of its current
  requirements with Gradio 5.29.0 fails with `No module named 'requests'`. The
  running container is not affected, but a rebuild could be. Adding `requests`
  to the Space's `requirements.txt` fixes it. This was found in a local
  environment, not on the Space itself.
- Merge `app.py` with care, because the Space's copy differs from this one. Keep
  the Space's README header.
- The Modern Backbones tab downloads weights on first use. SigLIP 2 needs about
  1.4 GB of disk and 1.6 GB of memory on top of the current app.
- Do not rename the Space or `mrpouyaalavi/cifar10-models` to match the repository.
  The live address, the custom domain and the app's weight downloads depend on them.
- Record the commit that the Space is running, so that it can be restored.
