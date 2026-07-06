---
name: notebooklm-watermark-remover
description: Batch-remove the small NotebookLM text/logo watermark from the lower-right corner of user-owned image folders. Use when the user asks in Chinese or English to 去水印, 去掉 NotebookLM, remove a lower-right text watermark, batch-clean images, process folders of PNG/JPG/WEBP/BMP/TIFF images, or repeat the prior safe watermark-removal workflow with QA evidence.
---

# NotebookLM Watermark Remover

Use the bundled script to remove only the matched NotebookLM lower-right watermark strokes from image batches. Preserve the original files and write cleaned copies to a new output directory.

Only use this for images the user owns or has permission to edit. Do not use it to remove attribution from third-party copyrighted material.

## Workflow

1. Resolve this skill folder and run `scripts/remove_notebooklm_watermark.py`.
2. Put outputs in a new directory ending with `_watermark_removed_safe`; never overwrite source images.
3. Let the script preserve input folder structure, print one line per image, and create `_qa_source_output_diff.jpg` unless the user explicitly declines QA.
4. Verify before reporting completion:
   - Run `python -m py_compile <skill>/scripts/remove_notebooklm_watermark.py`.
   - Confirm the script output says `Done. Processed ... removed=..., skipped=...`.
   - Inspect or reference `_qa_source_output_diff.jpg`; the right column marks actual changed pixels in red.
5. Report the output directory, processed count, removed/skipped count, and QA image path.

## Command

Use a command shaped like this, replacing paths with the user's folder and a safe output folder:

```powershell
python "<skill-folder>\scripts\remove_notebooklm_watermark.py" "<input-folder>" -o "<output-folder>_watermark_removed_safe"
```

For multiple folders:

```powershell
python "<skill-folder>\scripts\remove_notebooklm_watermark.py" "<folder-1>" "<folder-2>" -o "<output-folder>_watermark_removed_safe"
```

Useful options:

- `--reference <png>`: use a different watermark reference image.
- `--confidence-threshold <number>`: raise for stricter matching; default is tuned for NotebookLM.
- `--qa-path <jpg>`: write the QA contact sheet to a custom path.
- `--no-qa`: skip QA only if the user asks for speed over inspection.

## Output Semantics

`REMOVED` means the watermark matched the reference strongly enough and the script repaired the detected strokes. `SKIPPED` means the script copied the image unchanged because the watermark was absent, uncertain, or the reference asset was missing.

For lossless images such as PNG, the red QA overlay should be limited to the lower-right watermark area. For lossy source formats such as JPG, compression can make pixel-diff overlays noisier; rely on the script's mask-bounded repair and visually inspect the cleaned output.
