# Maintenance and upgrades

## Project status (December 2026)

VisionBench is **complete and in maintenance-only mode for 2027**: security fixes,
dependency updates and link changes, with no new features or models planned.

Audited on 2026-12-28:

| Check | Result |
|:--|:--|
| Tests | 177 pass on the pinned versions and on the lowest allowed versions (Python 3.11). CI also covers 3.12 |
| Reported metrics | Accuracy and macro F1 of all eight results recomputed from the stored confusion matrices, with no differences |
| Stored models | All eight re-scored on the 10,000 test images with identical accuracy. DINOv2 linear probe: 9,747 correct, **97.47%** |
| Live demo | Every model, heatmap and zero-shot scoring work. Corrupt, truncated, oversized and very thin images are refused or handled |
| Memory | 2.4 GB peak in a Linux container with every model loaded (limit set to 4 GB) |
| Licences | Checked again at the publishers. Only heads trained on MIT, BSD and Apache-2.0 backbones are committed |

**Not re-measured in this audit:** latency, training time and the memory columns of the
results tables. They are the values recorded with the original runs in
`results/visionbench/` and, for the original models, in `benchmark_data.py`.

### Known limitations

- Each trained result is a single run (seed 42), so small gaps between models are not
  conclusive. More limits are in [VISIONBENCH.md](VISIONBENCH.md#limitations).
- The historical 87.48% was selected on the test set and is slightly optimistic.
- The EfficientNet-B0 and ViT-Small figures in `benchmark_data.py` come from the original
  notebook study and were not verified again. The notebook's INT8 section has no recorded results.
- **Pillow [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)
  (CVE-2026-137940)** affects every release up to 13.0.0 and had no fix on 2026-12-28.
  It can crash programs that divide images with `ImageMath`. VisionBench never uses `ImageMath`.
- The free Space sleeps when unused and takes a minute or more to wake.

### Routine maintenance

Every few months, or when GitHub reports a Dependabot alert:

1. Run `pip-audit` in an up-to-date environment, and update Pillow once a fixed release exists.
2. Run the tests with the newest allowed versions: `pip install -U -r requirements-dev.txt`,
   then `pytest -q`. Commit to `main` only when CI passes.
3. If a version pinned for the Space changes, test it in the container below before deploying.
   Pushing to GitHub does not update the Space.
4. Open <https://visionbench.leoalavi.dev> and <https://cifar10.leoalavi.dev>, and classify one image.

Retraining is not needed for maintenance. `run` overwrites the published results.

### Running the demo offline

Start it once online so the weights are downloaded, using the same cache folder:

```bash
HF_HUB_CACHE="$PWD/data/hf-cache" python app.py
```

After that it works without a connection:

```bash
HF_HUB_CACHE="$PWD/data/hf-cache" HF_HUB_OFFLINE=1 python app.py
```

## Hugging Face username change (`mrpouyaalavi` to `leoalavi`)

Requested from Hugging Face support in December 2026. **Change nothing until they confirm it.**
Never delete, duplicate or recreate the Space: its free hosting predates the paid-plan rule.

Hugging Face documents redirects for renamed repositories. That does **not** cover the direct
`hf.space` address: since the Space was renamed, the old one returns 404. Expect both
custom domains to fail until steps 2 and 3 are done.

1. Find the new direct address in the Space's *Embed this Space* menu. It should be
   `https://leoalavi-visionbench.hf.space`. Check that the Space is running on `cpu-basic`.
2. `visionbench.leoalavi.dev`: change `DEMO` in [`deploy/domain/worker.js`](../deploy/domain/worker.js)
   and run `npx wrangler deploy` in that folder.
3. `cifar10.leoalavi.dev`: change the target of its redirect rule in the Cloudflare dashboard.
4. Check that `leoalavi/cifar10-models` opens, then change `HF_MODEL_REPO` in `model_utils.py`.
5. Update the links and comments: `README.md` (three), `benchmark_data.py`, `model_utils.py`
   and this file. Find them with `git grep -n mrpouyaalavi`. Leave `results/` unchanged, because
   it records where the files were at the time.
6. Update the local remote: `git remote set-url hf https://huggingface.co/spaces/leoalavi/VisionBench`.
   Sign in again with `hf auth login` if the saved token stops working.
7. Run the tests, then `python predict.py --image examples/cat.png` with an empty `HF_HUB_CACHE`
   to prove the weights still download.
8. Commit, push, and deploy with `--space leoalavi/VisionBench`. Then open both domains.

The portfolio and GitHub profile use the custom domains, so they need no change.

## Upgrading the environment

These are the minimum versions that matter. `app.py` does not start without them.

| Package | Range | Why |
|:--|:--|:--|
| `transformers` | `>=5.13.0,<6.0.0` | DINOv2, SigLIP 2 and ConvNeXt. Earlier 5.x releases fail with SigLIP 2. The major version is capped because its API changes between majors |
| `safetensors` | `>=0.4.3` | Stores the trained heads without pickle, so loading one cannot run code |
| `requests` | `>=2.28.1` | Gradio 5 imports it without declaring it, and recent `huggingface_hub` releases no longer install it |
| `torch` | `>=2.6.0` | Minimum that `transformers` 5 supports |
| `torchvision` | `>=0.21.0` | The release that matches PyTorch 2.6 |

VisionBench needs Python 3.11 or later. `runtime.txt` specifies 3.11.

Build a second environment and switch only when it works. Your current one is
not modified, so going back needs no reinstall.

```bash
python3.11 -m venv venv
venv/bin/python -m pip install -r requirements-dev.txt -c constraints-tested.txt
venv/bin/python -m pytest -q
venv/bin/python app.py
```

`constraints-tested.txt` pins the versions used for the published results, except where
a security fix required a newer one. Leave out `-c constraints-tested.txt` to get the
newest compatible releases. Both `venv/` and `.venv/` are git-ignored.

To upgrade `.venv` in place instead, record its state first:

```bash
.venv/bin/python -m pip freeze > .venv/before-upgrade.txt
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

To go back, run `.venv/bin/python -m pip install -r .venv/before-upgrade.txt`.

## Deploying the Hugging Face Space

The live demo is the Space `mrpouyaalavi/VisionBench`. It has its own
Git history and does not change when you push to GitHub. Its settings and pinned
requirements are in [`deploy/space`](../deploy/space).

1. Commit your changes. The script deploys the committed files only.
2. Test in a local container with the Space's Python version and pinned requirements,
   then open <http://localhost:7860>. A staging Space is not an option on a free account:
   new Gradio Spaces need a paid plan.

   ```bash
   docker run --rm -p 7860:7860 -v "$PWD":/app:ro -w /app \
     -e GRADIO_SERVER_NAME=0.0.0.0 -e PYTHONDONTWRITEBYTECODE=1 python:3.11-slim \
     sh -c 'pip install -r deploy/space/requirements.txt "gradio[oauth,mcp]==6.34.0" spaces && python app.py'
   ```

3. Deploy to the live Space:

   ```bash
   python deploy/space/deploy.py --space mrpouyaalavi/VisionBench
   ```

4. Wait for the build, then open every tab and run each action once.

**To roll back**, redeploy an earlier branch, tag or commit of the Space. Commit
`e376a6b` is the last version with both the original and modern models. The branch
`original-models` holds the previous three-model demo with its missing `requests`
dependency and upload limits fixed. Do not roll back to an older revision than that,
because it no longer builds.

```bash
python deploy/space/deploy.py --space mrpouyaalavi/VisionBench --rollback original-models
```

- With every model loaded, the app peaked at 2.4 GB of memory in a container on CPU.
  The free `cpu-basic` hardware has 16 GB.
- Do not delete or recreate the Space: its free hosting predates the paid-plan rule.
- Renaming the Space changes its `hf.space` address, and the old address stops working.
  Both custom domains then need their redirect target updated.
- Do not rename `mrpouyaalavi/cifar10-models`. `predict.py` and `gradcam.py` download their weights from there.

## Custom domains

`visionbench.leoalavi.dev` redirects to the Space through the small Cloudflare Worker in
[`deploy/domain`](../deploy/domain). `cifar10.leoalavi.dev` is the original address and
must keep working for existing links. Its redirect is a rule in the Cloudflare dashboard,
not part of this repository.
