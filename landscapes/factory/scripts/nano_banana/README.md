# Nano Banana for Thrum Environments

The factory uses the [Gemini API](https://aistudio.google.com/docs/image-generation) directly with Python 3.11+ and its standard library. The [model requires a paid project](https://aistudio.google.com/docs/pricing#gemini-nano-banana-3). Keep the key and generation calls out of the viewer, game, recipes, source control and chat.

## Connect

On macOS run `python3 factory/scripts/nano_banana/client.py setup` from the checkout in an interactive terminal. Choose a Gemini API key for the intended project in [AI Studio](https://aistudio.google.com/apikey). The shortcut reads it privately, checks Google's model metadata and saves it to the current user's Keychain under `asset-library.gemini`. Run the shortcut again to replace that entry. Delete the entry in Keychain Access to forget it. The client checks `GEMINI_API_KEY`, then the dedicated Mac Keychain entry, then `GOOGLE_API_KEY`. A successful metadata check does not verify billing, quotas or image output.

From the repository root, check the connection, run the offline tests and preview the first request with these commands.

```sh
python3 factory/scripts/nano_banana/client.py check
python3 factory/scripts/nano_banana/test_client.py
python3 factory/scripts/nano_banana/generate.py factory/scripts/nano_banana/conifer.json
```

## Generate and inspect

Add `--submit` to the last command to authorise one billable request on a cache miss. An optional `--source path.png` sends that PNG with the prompt. The example asks for a square 1K transparent Douglas fir spray. Inspect the needles, gaps, margins and alpha against both bright and dark backgrounds before accepting the source for production.

The cache under `tmp/generations/nano-banana` is keyed by model, API revision, settings, prompt and optional input hash. Each job has a request record, an image and a receipt. A cache hit verifies the image hash. Incomplete jobs stop before another submission. Check provider activity before choosing a new `--cache` directory for any intentional retry. Retain selected source files and their records together before cleaning temporary files.
