# Uploading this repository to GitHub

Recommended repository name:

```text
nonlinear-multiscale-variational-learning
```

From Anaconda Prompt or Git Bash, run inside the extracted folder:

```text
git init
git add .
git commit -m "Initial reproducibility release"
git branch -M main
git remote add origin https://github.com/karjxenval/nonlinear-multiscale-variational-learning.git
git push -u origin main
```

Before pushing, create an empty public repository with the same name on GitHub. Do not initialize it with another README, license, or `.gitignore`, because those files are already included here.

After the first push:

1. Confirm that the GitHub Actions test workflow passes.
2. Open the repository's **About** settings and add topics such as `multiscale-pde`, `scientific-machine-learning`, `homogenization`, and `reproducibility`.
3. Create a release tagged `v1.0.0` so the reported code has a stable version.
4. Optionally archive the GitHub release with Zenodo to obtain a DOI.
