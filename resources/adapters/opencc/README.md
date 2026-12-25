# adapter.opencc

Managed local LLM adapter that converts ASR transcripts between Simplified and Traditional Chinese variants using the system `opencc` CLI.

Operates as a stateless command pipe filter (`stdin -> stdout`) for `vinput-daemon`, allowing you to bind any scene (or set it as your default scene) for deterministic Simplified/Traditional Chinese conversion without calling an LLM.

## Entry

- `entry.py`

## Runtime

- command: `python3`
- architecture: Unix command pipe filter (`RewriteWithCommandAdapter`)
- system requirement: `opencc` installed and available in `PATH` (e.g. `opencc` package on Arch/Debian/Fedora)
- dependencies: Python 3 standard library only (`dataclasses`, `json`, `os`, `shutil`, `subprocess`, `sys`)

## Environment Variables

### Optional
- `OPENCC_CONFIG` (optional, default: `s2t`): OpenCC conversion profile name (with or without `.json` suffix). Common profiles:
  - `s2hk`: Simplified Chinese to Traditional Chinese (Hong Kong standard)
  - `s2tw`: Simplified Chinese to Traditional Chinese (Taiwan standard)
  - `s2twp`: Simplified Chinese to Traditional Chinese (Taiwan standard with idioms/phrases)
  - `s2t`: Simplified Chinese to Traditional Chinese (OpenCC standard)
  - `t2s`: Traditional Chinese to Simplified Chinese
  - `hk2s`: Traditional Chinese (Hong Kong) to Simplified Chinese
  - `tw2s`: Traditional Chinese (Taiwan) to Simplified Chinese
  - `tw2sp`: Traditional Chinese (Taiwan) to Simplified Chinese (with phrases)

## Usage

1. Install `opencc` on your system (e.g. `sudo pacman -S opencc` or `sudo apt install opencc`).
2. Install `adapter.opencc` from **Vinput GUI → Resources → Adapters** (or via CLI).
3. Optionally set `OPENCC_CONFIG` (e.g. `s2hk` or `s2twp`) in the adapter's environment settings.
4. Bind a scene to `adapter.opencc` (and set it as your active scene if you want conversion by default).
