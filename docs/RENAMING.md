# Renaming the repository to VisionBench

Preparation only. **Nothing below has been done**, and each step needs the
owner's approval. The Python package is already called `visionbench`, so no code
has to move.

## Order of work

1. Merge the VisionBench branch into `main` and confirm that CI passes.
2. Rename the GitHub repository in **Settings → General**. GitHub redirects the
   old web and Git addresses, as long as no new repository takes the old name.
3. Update the local remote:
   `git remote set-url origin https://github.com/leoalavi/VisionBench.git`
4. Change the references listed below, then run `pytest -q`.
5. Check the profile README, portfolio and CV for links to the old address.

## References to change

| File | What |
|:--|:--|
| `README.md` | Clone command and folder name, title, header banner |
| `app.py` | "Source Code" link in the About tab |

Find any others with `git grep -n "CIFAR-10-Image-Classification"`.

## Keep unchanged

| Item | Why |
|:--|:--|
| `mrpouyaalavi/cifar10-models` | The app downloads the original weights from this address |
| The Hugging Face Space and `cifar10.leoalavi.dev` | The live demo. Renaming the Space changes its address and can break the custom domain |
| `results/` and `benchmark_data.py` | Historical record |
| "CIFAR-10" wherever it names the dataset | It is still the dataset that is measured |
