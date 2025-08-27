import spaces
import json
import math
import os
import traceback
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple
import re
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
from functools import partial
import argparse
import datetime
from pathlib import Path

import fitz  # PyMuPDF
import gradio as gr
import requests
import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw, ImageFont
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForCausalLM, AutoProcessor

# Constants
MIN_PIXELS = 3136
MAX_PIXELS = 11289600
IMAGE_FACTOR = 28

# Parse command line arguments
parser = argparse.ArgumentParser(description='Dots OCR - Document Text Extraction')
parser.add_argument('--no-bbox', '--disable-bbox', action='store_true', 
                   help='Disable bounding box generation for faster processing')
parser.add_argument('--output-dir', '--output', type=str, default='./output',
                   help='Output directory to save converted markdown and JSON files (default: ./output)')
parser.add_argument('--port', type=int, default=7860, 
                   help='Port to run the server on (default: 7860)')
parser.add_argument('--host', type=str, default='0.0.0.0', 
                   help='Host to bind the server to (default: 0.0.0.0)')
parser.add_argument('--share', action='store_true', 
                   help='Create a public link for the interface')

# Global configuration
ENABLE_BBOX_GENERATION = True  # Will be set based on command line args
OUTPUT_DIRECTORY = None  # Will be set based on command line args

# Prompts
prompt = """Please output the layout information from the PDF image, including each layout element's bbox, its category, and the corresponding text content within the bbox.

1. Bbox format: [x1, y1, x2, y2]

2. Layout Categories: The possible categories are ['Caption', 'Footnote', 'Formula', 'List-item', 'Page-footer', 'Page-header', 'Picture', 'Section-header', 'Table', 'Text', 'Title'].

3. Text Extraction & Formatting Rules:
    - Picture: For the 'Picture' category, the text field should be omitted.
    - Formula: Format its text as LaTeX.
    - Table: Format its text as HTML.
    - All Others (Text, Title, etc.): Format their text as Markdown.

4. Constraints:
    - The output text must be the original text from the image, with no translation.
    - All layout elements must be sorted according to human reading order.

5. Final Output: The entire output must be a single JSON object.
"""

# Utility functions
def round_by_factor(number: int, factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 3136,
    max_pixels: int = 11289600,
):
    """Rescales the image so that the following conditions are met:
    1. Both dimensions (height and width) are divisible by 'factor'.
    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].
    3. The aspect ratio of the image is maintained as closely as possible.
    """
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = round_by_factor(height / beta, factor)
        w_bar = round_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = round_by_factor(height * beta, factor)
        w_bar = round_by_factor(width * beta, factor)
    return h_bar, w_bar


def fetch_image(image_input, min_pixels: int = None, max_pixels: int = None):
    """Fetch and process an image - optimized version"""
    if isinstance(image_input, str):
        if image_input.startswith(("http://", "https://")):
            response = requests.get(image_input)
            image = Image.open(BytesIO(response.content)).convert('RGB')
        else:
            image = Image.open(image_input).convert('RGB')
    elif isinstance(image_input, Image.Image):
        image = image_input.convert('RGB')
    else:
        raise ValueError(f"Invalid image input type: {type(image_input)}")
    
    if min_pixels is not None or max_pixels is not None:
        min_pixels = min_pixels or MIN_PIXELS
        max_pixels = max_pixels or MAX_PIXELS
        height, width = smart_resize(
            image.height, 
            image.width, 
            factor=IMAGE_FACTOR,
            min_pixels=min_pixels,
            max_pixels=max_pixels
        )
        # Use LANCZOS for better quality but consider NEAREST for speed if quality is not critical
        image = image.resize((width, height), Image.LANCZOS)
    
    return image


def load_images_from_pdf(pdf_path: str) -> List[Image.Image]:
    """Load images from PDF file"""
    images = []
    try:
        pdf_document = fitz.open(pdf_path)
        for page_num in range(len(pdf_document)):
            page = pdf_document.load_page(page_num)
            # Convert page to image
            mat = fitz.Matrix(2.0, 2.0)  # Increase resolution
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("ppm")
            image = Image.open(BytesIO(img_data)).convert('RGB')
            images.append(image)
        pdf_document.close()
    except Exception as e:
        print(f"Error loading PDF: {e}")
        return []
    return images


def draw_layout_on_image(image: Image.Image, layout_data: List[Dict]) -> Image.Image:
    """Draw layout bounding boxes on image"""
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy)
    
    # Colors for different categories
    colors = {
        'Caption': '#FF6B6B',
        'Footnote': '#4ECDC4', 
        'Formula': '#45B7D1',
        'List-item': '#96CEB4',
        'Page-footer': '#FFEAA7',
        'Page-header': '#DDA0DD',
        'Picture': '#FFD93D',
        'Section-header': '#6C5CE7',
        'Table': '#FD79A8',
        'Text': '#74B9FF',
        'Title': '#E17055'
    }
    
    try:
        # Load a font
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
        except Exception:
            font = ImageFont.load_default()
        
        for item in layout_data:
            if 'bbox' in item and 'category' in item:
                bbox = item['bbox']
                category = item['category']
                color = colors.get(category, '#000000')
                
                # Draw rectangle
                draw.rectangle(bbox, outline=color, width=2)
                
                # Draw label
                label = category
                label_bbox = draw.textbbox((0, 0), label, font=font)
                label_width = label_bbox[2] - label_bbox[0]
                label_height = label_bbox[3] - label_bbox[1]
                
                # Position label above the box
                label_x = bbox[0]
                label_y = max(0, bbox[1] - label_height - 2)
                
                # Draw background for label
                draw.rectangle(
                    [label_x, label_y, label_x + label_width + 4, label_y + label_height + 2],
                    fill=color
                )
                
                # Draw text
                draw.text((label_x + 2, label_y + 1), label, fill='white', font=font)
                
    except Exception as e:
        print(f"Error drawing layout: {e}")
    
    return img_copy


def is_arabic_text(text: str) -> bool:
    """Check if text in headers and paragraphs contains mostly Arabic characters"""
    if not text:
        return False
    
    # Extract text from headers and paragraphs only
    # Match markdown headers (# ## ###) and regular paragraph text
    header_pattern = r'^#{1,6}\s+(.+)$'
    paragraph_pattern = r'^(?!#{1,6}\s|!\[|```|\||\s*[-*+]\s|\s*\d+\.\s)(.+)$'
    
    content_text = []
    
    for line in text.split('\n'):
        line = line.strip()
        if not line:
            continue
            
        # Check for headers
        header_match = re.match(header_pattern, line, re.MULTILINE)
        if header_match:
            content_text.append(header_match.group(1))
            continue
            
        # Check for paragraph text (exclude lists, tables, code blocks, images)
        if re.match(paragraph_pattern, line, re.MULTILINE):
            content_text.append(line)
    
    if not content_text:
        return False
    
    # Join all content text and check for Arabic characters
    combined_text = ' '.join(content_text)
    
    # Arabic Unicode ranges
    arabic_chars = 0
    total_chars = 0
    
    for char in combined_text:
        if char.isalpha():
            total_chars += 1
            # Arabic script ranges
            if ('\u0600' <= char <= '\u06FF') or ('\u0750' <= char <= '\u077F') or ('\u08A0' <= char <= '\u08FF'):
                arabic_chars += 1
    
    if total_chars == 0:
        return False
    
    # Consider text as Arabic if more than 50% of alphabetic characters are Arabic
    return (arabic_chars / total_chars) > 0.5


def layoutjson2md(image: Image.Image, layout_data: List[Dict], text_key: str = 'text') -> str:
    """Convert layout JSON to markdown format"""
    import base64
    from io import BytesIO
    
    markdown_lines = []
    
    try:
        # Sort items by reading order (top to bottom, left to right)
        sorted_items = sorted(layout_data, key=lambda x: (x.get('bbox', [0, 0, 0, 0])[1], x.get('bbox', [0, 0, 0, 0])[0]))
        
        for item in sorted_items:
            category = item.get('category', '')
            text = item.get(text_key, '')
            bbox = item.get('bbox', [])
            
            if category == 'Picture':
                # Extract image region and embed it
                if bbox and len(bbox) == 4:
                    try:
                        # Extract the image region
                        x1, y1, x2, y2 = bbox
                        # Ensure coordinates are within image bounds
                        x1, y1 = max(0, int(x1)), max(0, int(y1))
                        x2, y2 = min(image.width, int(x2)), min(image.height, int(y2))
                        
                        if x2 > x1 and y2 > y1:
                            cropped_img = image.crop((x1, y1, x2, y2))
                            
                            # Convert to base64 for embedding
                            buffer = BytesIO()
                            cropped_img.save(buffer, format='PNG')
                            img_data = base64.b64encode(buffer.getvalue()).decode()
                            
                            # Add as markdown image
                            markdown_lines.append(f"![Image](data:image/png;base64,{img_data})\n")
                        else:
                            markdown_lines.append("![Image](Image region detected)\n")
                    except Exception as e:
                        print(f"Error processing image region: {e}")
                        markdown_lines.append("![Image](Image detected)\n")
                else:
                    markdown_lines.append("![Image](Image detected)\n")
            elif not text:
                continue
            elif category == 'Title':
                markdown_lines.append(f"# {text}\n")
            elif category == 'Section-header':
                markdown_lines.append(f"## {text}\n")
            elif category == 'Text':
                markdown_lines.append(f"{text}\n")
            elif category == 'List-item':
                markdown_lines.append(f"- {text}\n")
            elif category == 'Table':
                # If text is already HTML, keep it as is
                if text.strip().startswith('<'):
                    markdown_lines.append(f"{text}\n")
                else:
                    markdown_lines.append(f"**Table:** {text}\n")
            elif category == 'Formula':
                # If text is LaTeX, format it properly
                if text.strip().startswith('$') or '\\' in text:
                    markdown_lines.append(f"$$\n{text}\n$$\n")
                else:
                    markdown_lines.append(f"**Formula:** {text}\n")
            elif category == 'Caption':
                markdown_lines.append(f"*{text}*\n")
            elif category == 'Footnote':
                markdown_lines.append(f"^{text}^\n")
            elif category in ['Page-header', 'Page-footer']:
                # Skip headers and footers in main content
                continue
            else:
                markdown_lines.append(f"{text}\n")
            
            markdown_lines.append("")  # Add spacing
            
    except Exception as e:
        print(f"Error converting to markdown: {e}")
        return str(layout_data)
    
    return "\n".join(markdown_lines)

# Initialize model and processor at script level
model_id = "rednote-hilab/dots.ocr"
model_path = "./models/dots-ocr-local"
snapshot_download(
    repo_id=model_id,
    local_dir=model_path,
    local_dir_use_symlinks=False, # Recommended to set to False to avoid symlink issues
)

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Number of GPUs: {torch.cuda.device_count()}")

# Set to use only GPU 7
torch.cuda.set_device(7)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    device_map={"": "cuda:7"},
    trust_remote_code=True
)

# Compile model for faster inference (PyTorch 2.0+)
print("Compiling model for faster inference...")
model = torch.compile(model, mode="max-autotune")

# Clear GPU cache
torch.cuda.empty_cache()

# Print GPU memory info
if torch.cuda.is_available():
    gpu_memory = torch.cuda.get_device_properties(7).total_memory / 1e9
    print(f"GPU 7 Total Memory: {gpu_memory:.1f} GB")
    print(f"GPU 7 Memory Allocated: {torch.cuda.memory_allocated(7) / 1e9:.1f} GB")
    print(f"GPU 7 Memory Cached: {torch.cuda.memory_reserved(7) / 1e9:.1f} GB")

print(f"Model device map: {model.hf_device_map}")
print(f"Model device: {next(model.parameters()).device}")
print("Model ready for fast inference!")

processor = AutoProcessor.from_pretrained(
    model_path, 
    trust_remote_code=True,
    use_fast=True
)

# Global state variables
device = "cuda:7" if torch.cuda.is_available() else "cpu"

# PDF handling state
pdf_cache = {
    "images": [],
    "current_page": 0,
    "total_pages": 0,
    "file_type": None,
    "is_parsed": False,
    "results": []
}
def sanitize_filename(filename: str) -> str:
    """Sanitize filename for safe filesystem usage"""
    import re
    # Remove or replace invalid characters
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    filename = re.sub(r'\s+', '_', filename)  # Replace spaces with underscores
    filename = filename.strip('.')  # Remove leading/trailing dots
    return filename[:200]  # Limit length


def create_output_filename(original_path: str, page_num: int = None, extension: str = "md") -> str:
    """Create output filename with page information"""
    base_name = Path(original_path).stem
    base_name = sanitize_filename(base_name)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if page_num is not None:
        return f"{base_name}_page_{page_num:03d}_{timestamp}.{extension}"
    else:
        return f"{base_name}_complete_{timestamp}.{extension}"


def save_results_to_files(file_path: str, results: List[Dict], output_dir: str = None, doc_folder: str = None):
    """Save processing results to markdown and JSON files"""
    if not output_dir or not output_dir.strip():
        return
    
    try:
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        base_name = Path(file_path).stem
        base_name = sanitize_filename(base_name)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Use existing doc_folder or create a new one
        if doc_folder:
            doc_folder = Path(doc_folder)
        else:
            # Create a subdirectory for this document
            doc_folder = output_path / f"{base_name}_{timestamp}"
        doc_folder.mkdir(exist_ok=True)
        
        # Save individual pages
        all_markdown = []
        all_json_data = []
        
        for i, result in enumerate(results):
            if result:
                page_num = i + 1
                
                # Save individual page markdown
                if result.get('markdown_content'):
                    md_filename = doc_folder / f"page_{page_num:03d}.md"
                    with open(md_filename, 'w', encoding='utf-8') as f:
                        f.write(f"# Page {page_num}\n\n")
                        f.write(result['markdown_content'])
                    all_markdown.append(f"# Page {page_num}\n\n{result['markdown_content']}")
                
                # Save individual page JSON
                if result.get('layout_result'):
                    json_filename = doc_folder / f"page_{page_num:03d}.json"
                    with open(json_filename, 'w', encoding='utf-8') as f:
                        json.dump(result['layout_result'], f, indent=2, ensure_ascii=False)
                    all_json_data.append({
                        "page": page_num,
                        "layout": result['layout_result']
                    })
                
                # Save raw output
                if result.get('raw_output'):
                    raw_filename = doc_folder / f"page_{page_num:03d}_raw.txt"
                    with open(raw_filename, 'w', encoding='utf-8') as f:
                        f.write(result['raw_output'])
        
        # Save combined files
        if all_markdown:
            combined_md = doc_folder / "complete_document.md"
            with open(combined_md, 'w', encoding='utf-8') as f:
                f.write(f"# Complete Document: {base_name}\n\n")
                f.write(f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write("---\n\n")
                f.write("\n\n---\n\n".join(all_markdown))
        
        if all_json_data:
            combined_json = doc_folder / "complete_document.json"
            with open(combined_json, 'w', encoding='utf-8') as f:
                json.dump({
                    "document": base_name,
                    "timestamp": datetime.datetime.now().isoformat(),
                    "total_pages": len(all_json_data),
                    "pages": all_json_data
                }, f, indent=2, ensure_ascii=False)
        
        # Create summary file
        summary_file = doc_folder / "processing_summary.txt"
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(f"Document Processing Summary\n")
            f.write(f"========================\n\n")
            f.write(f"Original file: {file_path}\n")
            f.write(f"Processing date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total pages processed: {len(results)}\n")
            f.write(f"Output directory: {doc_folder}\n\n")
            f.write(f"Files generated:\n")
            f.write(f"- Individual page markdown files (page_XXX.md)\n")
            f.write(f"- Individual page JSON files (page_XXX.json)\n")
            f.write(f"- Individual page raw output (page_XXX_raw.txt)\n")
            f.write(f"- Complete document markdown (complete_document.md)\n")
            f.write(f"- Complete document JSON (complete_document.json)\n")
            f.write(f"- This summary file (processing_summary.txt)\n")
        
        print(f"✅ Results saved to: {doc_folder}")
        return str(doc_folder)
        
    except Exception as e:
        print(f"❌ Error saving results: {e}")
        return None


def save_single_page_result(file_path: str, result: Dict, page_num: int, output_dir: str, doc_folder: str = None):
    """Save a single page result immediately after processing"""
    if not output_dir or not output_dir.strip() or not result:
        return None
    
    try:
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        base_name = Path(file_path).stem
        base_name = sanitize_filename(base_name)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Use existing doc_folder or create a new one
        if doc_folder:
            doc_folder = Path(doc_folder)
        else:
            # Create a subdirectory for this document
            doc_folder = output_path / f"{base_name}_{timestamp}"
        doc_folder.mkdir(exist_ok=True)
        
        # Save individual page markdown
        if result.get('markdown_content'):
            md_filename = doc_folder / f"page_{page_num:03d}.md"
            with open(md_filename, 'w', encoding='utf-8') as f:
                f.write(f"# Page {page_num}\n\n")
                f.write(result['markdown_content'])
            print(f"📄 Saved page {page_num} markdown: {md_filename}")
        
        # Save individual page JSON
        if result.get('layout_result'):
            json_filename = doc_folder / f"page_{page_num:03d}.json"
            with open(json_filename, 'w', encoding='utf-8') as f:
                json.dump(result['layout_result'], f, indent=2, ensure_ascii=False)
            print(f"📄 Saved page {page_num} JSON: {json_filename}")
        
        # Save raw output
        if result.get('raw_output'):
            raw_filename = doc_folder / f"page_{page_num:03d}_raw.txt"
            with open(raw_filename, 'w', encoding='utf-8') as f:
                f.write(result['raw_output'])
            print(f"📄 Saved page {page_num} raw output: {raw_filename}")
        
        return str(doc_folder)
        
    except Exception as e:
        print(f"❌ Error saving page {page_num} result: {e}")
        return None


def finalize_document_results(file_path: str, all_results: List[Dict], doc_folder: str):
    """Create combined files after all pages are processed"""
    if not doc_folder or not all_results:
        return
    
    try:
        doc_folder = Path(doc_folder)
        base_name = Path(file_path).stem
        base_name = sanitize_filename(base_name)
        
        # Collect all markdown and JSON data
        all_markdown = []
        all_json_data = []
        
        for i, result in enumerate(all_results):
            if result:
                page_num = i + 1
                
                if result.get('markdown_content'):
                    all_markdown.append(f"# Page {page_num}\n\n{result['markdown_content']}")
                
                if result.get('layout_result'):
                    all_json_data.append({
                        "page": page_num,
                        "layout": result['layout_result']
                    })
        
        # Save combined files
        if all_markdown:
            combined_md = doc_folder / "complete_document.md"
            with open(combined_md, 'w', encoding='utf-8') as f:
                f.write(f"# Complete Document: {base_name}\n\n")
                f.write(f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write("---\n\n")
                f.write("\n\n---\n\n".join(all_markdown))
            print(f"📋 Saved complete document markdown: {combined_md}")
        
        if all_json_data:
            combined_json = doc_folder / "complete_document.json"
            with open(combined_json, 'w', encoding='utf-8') as f:
                json.dump({
                    "document": base_name,
                    "timestamp": datetime.datetime.now().isoformat(),
                    "total_pages": len(all_json_data),
                    "pages": all_json_data
                }, f, indent=2, ensure_ascii=False)
            print(f"📋 Saved complete document JSON: {combined_json}")
        
        # Create summary file
        summary_file = doc_folder / "processing_summary.txt"
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(f"Document Processing Summary\n")
            f.write(f"========================\n\n")
            f.write(f"Original file: {file_path}\n")
            f.write(f"Processing date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total pages processed: {len(all_results)}\n")
            f.write(f"Output directory: {doc_folder}\n\n")
            f.write(f"Files generated:\n")
            f.write(f"- Individual page markdown files (page_XXX.md)\n")
            f.write(f"- Individual page JSON files (page_XXX.json)\n")
            f.write(f"- Individual page raw output (page_XXX_raw.txt)\n")
            f.write(f"- Complete document markdown (complete_document.md)\n")
            f.write(f"- Complete document JSON (complete_document.json)\n")
            f.write(f"- This summary file (processing_summary.txt)\n")
        print(f"📋 Saved processing summary: {summary_file}")
        
        print(f"✅ Document processing completed. All results in: {doc_folder}")
        
    except Exception as e:
        print(f"❌ Error finalizing document results: {e}")


def print_gpu_utilization():
    """Print current GPU utilization and memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(7) / 1e9
        cached = torch.cuda.memory_reserved(7) / 1e9
        total = torch.cuda.get_device_properties(7).total_memory / 1e9
        print(f"GPU Memory: {allocated:.1f}GB allocated, {cached:.1f}GB cached, {total:.1f}GB total")


@spaces.GPU()
def inference(image: Image.Image, prompt: str, max_new_tokens: int = 12000) -> str:
    """Run inference on an image with the given prompt - optimized for speed"""
    try:
        if model is None or processor is None:
            raise RuntimeError("Model not loaded. Please check model initialization.")
        
        print_gpu_utilization()  # Monitor GPU before inference
        
        # Prepare messages in the expected format
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image
                    },
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        # Apply chat template
        text = processor.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # Process vision information
        image_inputs, video_inputs = process_vision_info(messages)
        
        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        
        # Move to device (use model's device)
        model_device = next(model.parameters()).device
        inputs = inputs.to(model_device)
        
        # Generate output with optimized parameters for speed and GPU utilization
        with torch.no_grad():
            # Enable optimizations for better GPU utilization
            with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False):
                generated_ids = model.generate(
                    **inputs, 
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,  # Greedy decoding for speed
                    use_cache=True,  # Enable KV cache
                    pad_token_id=processor.tokenizer.eos_token_id,
                    # Additional optimizations for GPU utilization
                    repetition_penalty=1.0,
                    length_penalty=1.0,
                    early_stopping=True
                )
        
        # Decode output
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output_text = processor.batch_decode(
            generated_ids_trimmed, 
            skip_special_tokens=True, 
            clean_up_tokenization_spaces=False
        )
        
        return output_text[0] if output_text else ""
        
    except Exception as e:
        print(f"Error during inference: {e}")
        traceback.print_exc()
        return f"Error during inference: {str(e)}"


def process_images_batch(images: List[Image.Image], batch_size: int = 2, min_pixels=None, max_pixels=None):
    """Process multiple images in batches for better GPU utilization"""
    if len(images) <= 1:
        # Single image processing
        return [process_image(images[0], min_pixels, max_pixels)] if images else []
    
    results = []
    
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        print(f"Processing batch {i//batch_size + 1} with {len(batch)} images...")
        
        # Process batch sequentially for now (can be optimized further for true batch inference)
        batch_results = []
        for img in batch:
            result = process_image(img, min_pixels, max_pixels)
            batch_results.append(result)
        
        results.extend(batch_results)
    
    return results


def process_multiple_pages_parallel(images: List[Image.Image], min_pixels=None, max_pixels=None, max_workers=4, 
                                   file_path=None, output_dir=None):
    """Process multiple pages in parallel for faster PDF processing with progressive saving"""
    print(f"Processing {len(images)} pages in parallel with {max_workers} workers...")
    
    # For GPU inference, we'll use a simpler approach with controlled concurrency
    # to avoid GPU memory issues while still getting speedup
    
    results = [None] * len(images)
    doc_folder = None
    
    # Create document folder for progressive saving
    if output_dir and file_path:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        base_name = Path(file_path).stem
        base_name = sanitize_filename(base_name)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        doc_folder = output_path / f"{base_name}_{timestamp}"
        doc_folder.mkdir(exist_ok=True)
        print(f"📁 Created output directory: {doc_folder}")
    
    if max_workers == 1 or len(images) == 1:
        # Sequential processing with progressive saving
        for i, img in enumerate(images):
            print(f"Processing page {i + 1}/{len(images)}")
            result = process_image(
                img, 
                min_pixels=min_pixels,
                max_pixels=max_pixels
            )
            results[i] = result
            
            # Save page result immediately
            if doc_folder and result:
                save_single_page_result(file_path, result, i + 1, output_dir, str(doc_folder))
    else:
        # Batch processing for better GPU utilization with progressive saving
        batch_size = max(1, len(images) // max_workers)
        
        def process_batch(batch_args):
            batch_idx, image_batch = batch_args
            batch_results = []
            for i, img in enumerate(image_batch):
                page_idx = batch_idx * batch_size + i
                print(f"Processing page {page_idx + 1}/{len(images)}")
                try:
                    result = process_image(
                        img, 
                        min_pixels=min_pixels,
                        max_pixels=max_pixels
                    )
                    batch_results.append((page_idx, result))
                    
                    # Save page result immediately
                    if doc_folder and result:
                        save_single_page_result(file_path, result, page_idx + 1, output_dir, str(doc_folder))
                        
                except Exception as e:
                    print(f"Error processing page {page_idx + 1}: {e}")
                    error_result = {
                        'original_image': img,
                        'raw_output': f"Error processing page {page_idx + 1}: {str(e)}",
                        'processed_image': img,
                        'layout_result': None,
                        'markdown_content': f"Error processing page {page_idx + 1}: {str(e)}"
                    }
                    batch_results.append((page_idx, error_result))
                    
                    # Save error result too
                    if doc_folder:
                        save_single_page_result(file_path, error_result, page_idx + 1, output_dir, str(doc_folder))
            return batch_results
        
        # Create batches
        batches = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            batches.append((i // batch_size, batch))
        
        # Process batches in parallel (but each batch processes sequentially for GPU stability)
        with ThreadPoolExecutor(max_workers=min(max_workers, len(batches))) as executor:
            future_to_batch = {executor.submit(process_batch, batch_args): batch_args for batch_args in batches}
            
            for future in future_to_batch:
                try:
                    batch_results = future.result()
                    for page_idx, result in batch_results:
                        results[page_idx] = result
                except Exception as e:
                    batch_idx, _ = future_to_batch[future]
                    print(f"Error processing batch {batch_idx}: {e}")
    
    print(f"✅ Completed processing {len(images)} pages")
    
    # Create final combined files if we saved progressively
    if doc_folder and any(results):
        finalize_document_results(file_path, results, str(doc_folder))
    
    return results


def process_image(
    image: Image.Image, 
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None
) -> Dict[str, Any]:
    """Process a single image with the specified prompt mode - optimized for speed"""
    try:
        # Resize image if needed
        if min_pixels is not None or max_pixels is not None:
            image = fetch_image(image, min_pixels=min_pixels, max_pixels=max_pixels)
        
        # Run inference with the default prompt
        raw_output = inference(image, prompt)
        
        # Process results based on prompt mode
        result = {
            'original_image': image,
            'raw_output': raw_output,
            'processed_image': image,  # Default to original
            'layout_result': None,
            'markdown_content': None
        }
        
        # Try to parse JSON and create visualizations (since we're doing layout analysis)
        try:
            # Try to parse JSON output
            layout_data = json.loads(raw_output)
            result['layout_result'] = layout_data
            
            # Generate markdown from layout data (prioritize this over visualization for speed)
            try:
                markdown_content = layoutjson2md(image, layout_data, text_key='text')
                result['markdown_content'] = markdown_content
            except Exception as e:
                print(f"Error generating markdown: {e}")
                result['markdown_content'] = raw_output
            
            # Create visualization with bounding boxes only if enabled
            if ENABLE_BBOX_GENERATION:
                try:
                    processed_image = draw_layout_on_image(image, layout_data)
                    result['processed_image'] = processed_image
                except Exception as e:
                    print(f"Error drawing layout: {e}")
                    # Keep original image if drawing fails
            else:
                print("Bounding box generation disabled - skipping visualization")
            
        except json.JSONDecodeError:
            print("Failed to parse JSON output, using raw output")
            result['markdown_content'] = raw_output
        
        return result
        
    except Exception as e:
        print(f"Error processing image: {e}")
        traceback.print_exc()
        return {
            'original_image': image,
            'raw_output': f"Error processing image: {str(e)}",
            'processed_image': image,
            'layout_result': None,
            'markdown_content': f"Error processing image: {str(e)}"
        }


def load_file_for_preview(file_path: str) -> Tuple[Optional[Image.Image], str]:
    """Load file for preview (supports PDF and images)"""
    global pdf_cache
    
    if not file_path or not os.path.exists(file_path):
        return None, "No file selected"
    
    file_ext = os.path.splitext(file_path)[1].lower()
    
    try:
        if file_ext == '.pdf':
            # Load PDF pages
            images = load_images_from_pdf(file_path)
            if not images:
                return None, "Failed to load PDF"
            
            pdf_cache.update({
                "images": images,
                "current_page": 0,
                "total_pages": len(images),
                "file_type": "pdf",
                "is_parsed": False,
                "results": []
            })
            
            return images[0], f"Page 1 / {len(images)}"
            
        elif file_ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            # Load single image
            image = Image.open(file_path).convert('RGB')
            
            pdf_cache.update({
                "images": [image],
                "current_page": 0,
                "total_pages": 1,
                "file_type": "image",
                "is_parsed": False,
                "results": []
            })
            
            return image, "Page 1 / 1"
        else:
            return None, f"Unsupported file format: {file_ext}"
            
    except Exception as e:
        print(f"Error loading file: {e}")
        return None, f"Error loading file: {str(e)}"


def turn_page(direction: str) -> Tuple[Optional[Image.Image], str, Any, Optional[Image.Image], Optional[Dict]]:
    """Navigate through PDF pages and update all relevant outputs."""
    global pdf_cache

    if not pdf_cache["images"]:
        return None, '<div class="page-info">No file loaded</div>', "No results yet", None, None

    if direction == "prev":
        pdf_cache["current_page"] = max(0, pdf_cache["current_page"] - 1)
    elif direction == "next":
        pdf_cache["current_page"] = min(
            pdf_cache["total_pages"] - 1,
            pdf_cache["current_page"] + 1
        )

    index = pdf_cache["current_page"]
    current_image_preview = pdf_cache["images"][index]
    page_info_html = f'<div class="page-info">Page {index + 1} / {pdf_cache["total_pages"]}</div>'

    # Initialize default result values
    markdown_content = "Page not processed yet"
    processed_img = None
    layout_json = None

    # Get results for current page if available
    if (pdf_cache["is_parsed"] and
        index < len(pdf_cache["results"]) and
        pdf_cache["results"][index]):

        result = pdf_cache["results"][index]
        markdown_content = result.get('markdown_content') or result.get('raw_output', 'No content available')
        processed_img = result.get('processed_image', None) # Get the processed image
        layout_json = result.get('layout_result', None) # Get the layout JSON

    # Check for Arabic text to set RTL property
    if is_arabic_text(markdown_content):
        markdown_update = gr.update(value=markdown_content, rtl=True)
    else:
        markdown_update = markdown_content

    return current_image_preview, page_info_html, markdown_update, processed_img, layout_json


def create_gradio_interface():
    """Create the Gradio interface"""
    
    # Custom CSS
    css = """
    .main-container {
        max-width: 1400px;
        margin: 0 auto;
    }
    
    .header-text {
        text-align: center;
        color: #2c3e50;
        margin-bottom: 20px;
    }
    
    .process-button {
        border: none !important;
        color: white !important;
        font-weight: bold !important;
    }
    
    .process-button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2) !important;
    }
    
    .info-box {
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }
    
    .page-info {
        text-align: center;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        margin: 10px 0;
    }
    
    .model-status {
        padding: 10px;
        border-radius: 8px;
        margin: 10px 0;
        text-align: center;
        font-weight: bold;
    }
    
    .status-ready {
        background: #d1edff;
        color: #0c5460;
        border: 1px solid #b8daff;
    }
    
    .config-info {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 10px;
        margin: 10px 0;
        font-size: 0.9em;
    }
    """
    
    bbox_status = "Enabled" if ENABLE_BBOX_GENERATION else "Disabled (--no-bbox flag used)"
    output_status = f"Enabled: {OUTPUT_DIRECTORY}" if OUTPUT_DIRECTORY and OUTPUT_DIRECTORY.strip() else "Disabled (no output directory specified)"
    
    with gr.Blocks(theme=gr.themes.Soft(), css=css, title="Dots.OCR Demo") as demo:
        
        # Header
        gr.HTML(f"""
        <div class="title" style="text-align: center">
            <h1>🔍 Dot-OCR - Multilingual Document Text Extraction</h1>
            <p style="font-size: 1.1em; color: #6b7280; margin-bottom: 0.6em;">
                A state-of-the-art image/pdf-to-markdown vision language model for intelligent document processing
            </p>
            <div class="config-info">
                <strong>Configuration:</strong><br>
                📊 Bounding Box Generation: {bbox_status}<br>
                💾 File Output: {output_status}
            </div>
            <div style="display: flex; justify-content: center; gap: 20px; margin: 15px 0;">
                <a href="https://huggingface.co/rednote-hilab/dots.ocr" target="_blank" style="text-decoration: none; color: #2563eb; font-weight: 500;">
                    📚 Hugging Face Model
                </a>
                <a href="https://github.com/rednote-hilab/dots.ocr/blob/master/assets/blog.md" target="_blank" style="text-decoration: none; color: #2563eb; font-weight: 500;">
                    📝 Release Blog
                </a>
                <a href="https://github.com/rednote-hilab/dots.ocr" target="_blank" style="text-decoration: none; color: #2563eb; font-weight: 500;">
                    💻 GitHub Repository
                </a>
            </div>
        </div>
        """)
        
        # Main interface
        with gr.Row():
            # Left column - Input and controls
            with gr.Column(scale=1):
                
                # File input
                file_input = gr.File(
                    label="Upload Image or PDF",
                    file_types=[".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".pdf"],
                    type="filepath"
                )
                
                # Image preview
                image_preview = gr.Image(
                    label="Preview",
                    type="pil",
                    interactive=False,
                    height=300
                )
                
                # Page navigation for PDFs
                with gr.Row():
                    prev_page_btn = gr.Button("◀ Previous", size="md")
                    page_info = gr.HTML('<div class="page-info">No file loaded</div>')
                    next_page_btn = gr.Button("Next ▶", size="md")
                
                # Advanced settings
                with gr.Accordion("Advanced Settings", open=False):
                    max_new_tokens = gr.Slider(
                        minimum=1000,
                        maximum=32000,
                        value=12000,
                        step=1000,
                        label="Max New Tokens",
                        info="Maximum number of tokens to generate (lower = faster)"
                    )
                    
                    parallel_workers = gr.Slider(
                        minimum=1,
                        maximum=8,
                        value=4,
                        step=1,
                        label="Parallel Workers (PDF)",
                        info="Number of parallel workers for multi-page PDFs (higher = faster but uses more GPU memory)"
                    )
                    
                    batch_size = gr.Slider(
                        minimum=1,
                        maximum=4,
                        value=1,
                        step=1,
                        label="Batch Size",
                        info="Process multiple images in batches for better GPU utilization (experimental)"
                    )
                    
                    min_pixels = gr.Number(
                        value=MIN_PIXELS,
                        label="Min Pixels",
                        info="Minimum image resolution"
                    )
                    
                    max_pixels = gr.Number(
                        value=MAX_PIXELS,
                        label="Max Pixels", 
                        info="Maximum image resolution"
                    )
                
                # Process button
                process_btn = gr.Button(
                    "🚀 Process Document",
                    variant="primary",
                    elem_classes=["process-button"],
                    size="lg"
                )
                
                # Clear button
                clear_btn = gr.Button("🗑️ Clear All", variant="secondary")
            
            # Right column - Results
            with gr.Column(scale=2):
                
                # Results tabs
                with gr.Tabs():
                    # Processed image tab
                    with gr.Tab("🖼️ Processed Image"):
                        processed_image = gr.Image(
                            label="Image with Layout Detection",
                            type="pil",
                            interactive=False,
                            height=500
                        )
                    # Markdown output tab  
                    with gr.Tab("📝 Extracted Content"):
                        markdown_output = gr.Markdown(
                            value="Click 'Process Document' to see extracted content...",
                            height=500
                        )
                    # JSON layout tab
                    with gr.Tab("📋 Layout JSON"):
                        json_output = gr.JSON(
                            label="Layout Analysis Results",
                            value=None
                        )
        
        # Event handlers
        def process_document(file_path, max_tokens, workers, min_pix, max_pix):
            """Process the uploaded document"""
            global pdf_cache
            
            try:
                if not file_path:
                    return None, "Please upload a file first.", None
                
                if model is None:
                    return None, "Model not loaded. Please refresh the page and try again.", None
                
                # Load and preview file
                image, page_info = load_file_for_preview(file_path)
                if image is None:
                    return None, page_info, None
                
                # Process the image(s)
                if pdf_cache["file_type"] == "pdf":
                    # Process all pages for PDF using parallel processing
                    print(f"Starting parallel processing of {len(pdf_cache['images'])} pages...")
                    
                    # Determine optimal number of workers
                    max_workers = min(int(workers), len(pdf_cache["images"]))
                    
                    # Process pages in parallel with progressive saving
                    all_results = process_multiple_pages_parallel(
                        pdf_cache["images"],
                        min_pixels=int(min_pix) if min_pix else None,
                        max_pixels=int(max_pix) if max_pix else None,
                        max_workers=max_workers,
                        file_path=file_path,
                        output_dir=OUTPUT_DIRECTORY
                    )
                    
                    # Generate combined markdown
                    all_markdown = []
                    for i, result in enumerate(all_results):
                        if result and result.get('markdown_content'):
                            all_markdown.append(f"## Page {i+1}\n\n{result['markdown_content']}")
                    
                    pdf_cache["results"] = all_results
                    pdf_cache["is_parsed"] = True
                    
                    # Results are already saved progressively during processing
                    # Just show a summary message
                    if OUTPUT_DIRECTORY and any(all_results):
                        print(f"📁 All pages saved progressively. Check output directory for files.")
                    
                    # Show results for first page
                    first_result = all_results[0] if all_results else None
                    if first_result:
                        combined_markdown = "\n\n---\n\n".join(all_markdown)
                        
                        # Check if the combined markdown contains mostly Arabic text
                        if is_arabic_text(combined_markdown):
                            markdown_update = gr.update(value=combined_markdown, rtl=True)
                        else:
                            markdown_update = combined_markdown
                        
                        return (
                            first_result['processed_image'],
                            markdown_update,
                            first_result['layout_result']
                        )
                    else:
                        return None, "Error processing PDF pages", None
                else:
                    # Process single image
                    result = process_image(
                        image,
                        min_pixels=int(min_pix) if min_pix else None,
                        max_pixels=int(max_pix) if max_pix else None
                    )
                    
                    pdf_cache["results"] = [result]
                    pdf_cache["is_parsed"] = True
                    
                    # Save results to files if output directory is specified
                    if OUTPUT_DIRECTORY and result:
                        # Create document folder for single image
                        output_path = Path(OUTPUT_DIRECTORY)
                        output_path.mkdir(parents=True, exist_ok=True)
                        base_name = Path(file_path).stem
                        base_name = sanitize_filename(base_name)
                        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        doc_folder = output_path / f"{base_name}_{timestamp}"
                        doc_folder.mkdir(exist_ok=True)
                        
                        # Save single page result
                        save_single_page_result(file_path, result, 1, OUTPUT_DIRECTORY, str(doc_folder))
                        
                        # Create final combined files (same as individual for single image)
                        finalize_document_results(file_path, [result], str(doc_folder))
                        
                        print(f"📁 Single image results saved to: {doc_folder}")
                    
                    # Check if the content contains mostly Arabic text
                    content = result['markdown_content'] or "No content extracted"
                    if is_arabic_text(content):
                        markdown_update = gr.update(value=content, rtl=True)
                    else:
                        markdown_update = content
                    
                    return (
                        result['processed_image'],
                        markdown_update,
                        result['layout_result']
                    )
                    
            except Exception as e:
                error_msg = f"Error processing document: {str(e)}"
                print(error_msg)
                traceback.print_exc()
                return None, error_msg, None
        
        def handle_file_upload(file_path):
            """Handle file upload and show preview"""
            if not file_path:
                return None, "No file loaded"
            
            image, page_info = load_file_for_preview(file_path)
            return image, page_info
        
        def handle_page_turn(direction):
            """Handle page navigation"""
            image, page_info, result = turn_page(direction)
            return image, page_info, result
        
        def clear_all():
            """Clear all data and reset interface"""
            global pdf_cache

            pdf_cache = {
                "images": [], "current_page": 0, "total_pages": 0,
                "file_type": None, "is_parsed": False, "results": []
            }

            return (
                None,  # file_input
                None,  # image_preview
                '<div class="page-info">No file loaded</div>',  # page_info
                None,  # processed_image
                "Click 'Process Document' to see extracted content...",  # markdown_output
                None,  # json_output
            )
        
        # Wire up event handlers
        file_input.change(
            handle_file_upload,
            inputs=[file_input],
            outputs=[image_preview, page_info]
        )
        
        # The outputs list is now updated to include all components that need to change
        prev_page_btn.click(
            lambda: turn_page("prev"),
            outputs=[image_preview, page_info, markdown_output, processed_image, json_output]
        )

        next_page_btn.click(
            lambda: turn_page("next"),
            outputs=[image_preview, page_info, markdown_output, processed_image, json_output]
        )
        
        process_btn.click(
            process_document,
            inputs=[file_input, max_new_tokens, parallel_workers, min_pixels, max_pixels],
            outputs=[processed_image, markdown_output, json_output]
        )
        
        # The outputs list for the clear button is now correct
        clear_btn.click(
            clear_all,
            outputs=[
                file_input, image_preview, page_info, processed_image,
                markdown_output, json_output
            ]
        )
    
    return demo


if __name__ == "__main__":
    # Parse command line arguments
    args = parser.parse_args()
    
    # Set global configuration based on arguments
    ENABLE_BBOX_GENERATION = not args.no_bbox
    OUTPUT_DIRECTORY = args.output_dir
    
    print(f"Configuration:")
    print(f"  - Bounding box generation: {'Enabled' if ENABLE_BBOX_GENERATION else 'Disabled (--no-bbox)'}")
    print(f"  - Output directory: {OUTPUT_DIRECTORY if OUTPUT_DIRECTORY and OUTPUT_DIRECTORY.strip() else 'Disabled (no output directory specified)'}")
    print(f"  - Server host: {args.host}")
    print(f"  - Server port: {args.port}")
    print(f"  - Public sharing: {'Enabled' if args.share else 'Disabled'}")
    print()
    
    # Create and launch the interface
    demo = create_gradio_interface()
    demo.queue(max_size=10).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        debug=True,
        show_error=True
    )