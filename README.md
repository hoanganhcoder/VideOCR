# VideOCR

CLI-only subtitle extraction with local GPU PaddleOCR.

## What is included

- `CLI/videocr_cli.py` for running subtitle extraction from the command line
- `build.py` for CLI-only packaging
- `CLI/videocr/` for the OCR and subtitle pipeline

## What was removed

- GUI application
- Google Lens / cloud processing
- language packs and GUI assets
- installer assets

## Usage

Run the CLI directly from the source tree:

```bash
python CLI/videocr_cli.py --video_path input.mp4 --output subtitle.srt --lang en
```

## Linux Release / Colab

GitHub Actions can build a Linux release archive for you. For Linux, this repo now keeps the CUDA 11.8 line only. The workflow is:

- `.github/workflows/linux-bin.yml`
- output: `Releases/*.7z`
- inside the archive: the Linux CLI binary and the PaddleOCR runtime files
- target: `gpu-cuda11.8`

On Colab or any Linux machine, install the unpacking tools first:

```bash
apt-get update -y
apt-get install -y p7zip-full ffmpeg libgl1 libglib2.0-0 libgomp1
```

Then download and extract the release archive:

```bash
wget -O videocr.7z "https://github.com/<owner>/<repo>/releases/download/vX.Y.Z/<archive-name>.7z"
7z x videocr.7z -o./videocr -y
chmod +x ./videocr/videocr-cli.bin
./videocr/videocr-cli.bin --video_path input.mp4 --output subtitle.srt --lang en
```

The release archive is meant to be self-contained: after extraction, you run the binary directly and do not need to `pip install` PaddleOCR or download extra model files manually.

## Build

Build the CLI package with:

```bash
python build.py --cli-only true
```

The build script now rejects GUI builds and only supports the CLI path.
