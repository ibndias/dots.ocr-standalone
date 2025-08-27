# Dots OCR - Command Line Usage

## Basic Usage

```bash
python3 appku.py
```

## Command Line Options

### Disable Bounding Box Generation (Faster Processing)
```bash
python3 appku.py --no-bbox
# or
python3 appku.py --disable-bbox
```

### Save Results to Files (Default: Enabled)
```bash
# Uses default ./output directory
python3 appku.py

# Use custom output directory
python3 appku.py --output-dir ./my_results

# Disable file saving
python3 appku.py --output-dir ""
```

### Custom Port and Host
```bash
python3 appku.py --port 8080 --host 127.0.0.1
```

### Enable Public Sharing
```bash
python3 appku.py --share
```

### Combined Options
```bash
python3 appku.py --no-bbox --output-dir ./results --port 8080 --share
```

## Performance Options

- `--no-bbox`: Disables bounding box visualization generation, significantly speeds up processing especially for multi-page PDFs
- `--output-dir`: Specify directory to save converted files (default: ./output, use empty string "" to disable)
- `--port`: Change the default port (7860) to avoid conflicts
- `--host`: Change the bind address (default: 0.0.0.0)
- `--share`: Create a public Gradio link (useful for remote access)

## Output File Structure

When using `--output-dir`, the application creates the following structure:

```
output_directory/
└── document_name_YYYYMMDD_HHMMSS/
    ├── page_001.md          # Individual page markdown
    ├── page_001.json        # Individual page layout JSON
    ├── page_001_raw.txt     # Individual page raw output
    ├── page_002.md
    ├── page_002.json
    ├── page_002_raw.txt
    ├── ...
    ├── complete_document.md  # Combined markdown for all pages
    ├── complete_document.json # Combined JSON with metadata
    └── processing_summary.txt # Processing summary and file list
```

### File Contents

- **`page_XXX.md`**: Formatted markdown for each page
- **`page_XXX.json`**: Layout analysis JSON with bounding boxes and text
- **`page_XXX_raw.txt`**: Raw model output before processing
- **`complete_document.md`**: All pages combined with page headers
- **`complete_document.json`**: Structured JSON with all pages and metadata
- **`processing_summary.txt`**: Processing details and file inventory

## Example Performance Comparison

**With bounding boxes (default):**
- Single page: ~15-30 seconds
- 10-page PDF: ~3-5 minutes

**Without bounding boxes (--no-bbox):**
- Single page: ~10-20 seconds  
- 10-page PDF: ~1-3 minutes

The speed improvement is especially noticeable for multi-page PDFs since bounding box generation is one of the most time-consuming post-processing steps.
