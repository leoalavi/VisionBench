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

## Deploying the Hugging Face Space

The live demo is the Space `mrpouyaalavi/CIFAR-10-Image-Classification`. It has its own
Git history and does not change when you push to GitHub. Its settings and pinned
requirements are in [`deploy/space`](../deploy/space).

1. Commit your changes. The script deploys the committed files only.
2. Test on a private staging Space first, then deploy to the live one:

   ```bash
   python deploy/space/deploy.py --space mrpouyaalavi/YOUR-STAGING-SPACE
   python deploy/space/deploy.py --space mrpouyaalavi/CIFAR-10-Image-Classification
   ```

3. Wait for the build, then open every tab and run each action once.

**To roll back**, redeploy an earlier branch, tag or commit of the Space. The branch
`original-models` holds the previous three-model demo with its missing `requests`
dependency and upload limits fixed. Do not roll back to an older revision than that,
because it no longer builds.

```bash
python deploy/space/deploy.py --space mrpouyaalavi/CIFAR-10-Image-Classification --rollback original-models
```

- With every model loaded, the app used about 2.1 GB of memory in a local CPU test.
  The free `cpu-basic` hardware has 16 GB.
- Do not rename the Space or `mrpouyaalavi/cifar10-models` to match the repository.
  The live address, both custom domains and the app's weight downloads depend on them.

## Custom domains

`visionbench.leoalavi.dev` redirects to the Space through the small Cloudflare Worker in
[`deploy/domain`](../deploy/domain). `cifar10.leoalavi.dev` is the original address and
must keep working for existing links.
