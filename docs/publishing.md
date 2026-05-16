# Publishing Checklist

Before pushing to GitHub:

1. Create a standalone repository.
2. Enable Git LFS.
3. Copy this directory into the repository root.
4. Run `git lfs track` or keep the included `.gitattributes`.
5. Run the smoke test:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tests/test_coreml_models.py
```

6. Regenerate metadata:

```sh
.venv/bin/python scripts/generate_manifest.py
```

7. Verify `NOTICE`, `UPSTREAM.md`, `MODEL_LICENSE.md`, and `README.md`.
8. Commit with LFS pointers for model artifacts.

Recommended first commit:

```sh
git add -A
git commit -m "Initial Supertonic v1 Core ML export"
```

Before publishing to Hugging Face, create a separate model-card-oriented bundle
and include the upstream OpenRAIL-M license text or a direct license file copied
from the upstream model repository.
