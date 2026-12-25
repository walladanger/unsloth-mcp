# Give the local model a coding job

`unsloth-mcp delegate` hands one small, well-defined job to the model that is loaded in Unsloth
and returns a patch to review. A person or a stronger model writes the job, reviews the patch and
applies it.

```
unsloth-mcp delegate --repo D:\GitHub\my-app --task job.md ^
  --edit src/app/models.py --edit tests/test_models.py --read src/app/config.py ^
  --test "D:\GitHub\my-app\.venv\Scripts\python.exe -m pytest -q tests/test_models.py"
```

What happens:

1. The repository's last commit is cloned to a temporary folder. Uncommitted changes are not seen,
   and your own files are never changed.
2. The model gets the job and the `--edit` and `--read` files. It may change only the `--edit` files.
3. `--test` runs in the clone. If it fails, the output goes back to the model, up to `--rounds`
   tries (3 by default).
4. The patch is written next to the job file (or to `--out`) and a JSON report is printed. The status
   is `passed`, `untested`, `failed`, `blocked` (the model says what is missing) or `error`.

Then review the patch, `git apply` it, and run the full tests.

The default address is Unsloth Studio on this PC, `http://127.0.0.1:8888/v1`. Use `--api` for a model
loaded by this server (`connection_info` shows the address). Set `UNSLOTH_API_KEY` if the address
needs a key. An address on another machine is refused unless you add `--allow-remote`, because the
files are sent there.

**`--test` runs code the model wrote, with your user's rights.** The clone protects your files from
the model's edits, but it is not a sandbox. For
Python projects the clone's own `src` folder and root come first on `PYTHONPATH`, so an editable
install (`pip install -e`) does not make the tests import your real folder.

## What to give it

Good jobs name the files, say exactly what should happen, and have a test that can fail: a small
command, a new field, a bug with a known cause, tests for an existing function. Keep design choices,
changes across many files, security code and anything without a test for the reviewer.

A passing test is not a review. In the first trial the model's code passed hidden tests and still
had a loop that did nothing.
