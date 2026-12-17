"""Convert SVG diagrams to high-resolution PNG using headless Chrome.

Usage: python diagrams/convert_svg.py
Converts all .svg files in the diagrams/ directory to .png files.
"""

import os
import subprocess
import sys
import tempfile
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Find Chrome or Edge
BROWSER = None
for path in [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
]:
    if os.path.exists(path):
        BROWSER = path
        break


def convert_svg_to_png(svg_path, png_path, scale=2):
    """Render SVG to PNG via headless Chrome screenshot."""
    if not BROWSER:
        print("ERROR: No Chrome or Edge found. Install Chrome or convert SVGs manually.")
        return False

    # Read SVG to get viewBox dimensions
    with open(svg_path, "r", encoding="utf-8") as f:
        svg_content = f.read()

    # Parse viewBox for width/height
    import re
    vb = re.search(r'viewBox="([^"]+)"', svg_content)
    if vb:
        parts = vb.group(1).split()
        vb_width, vb_height = float(parts[2]), float(parts[3])
    else:
        vb_width, vb_height = 800, 600

    width = int(vb_width * scale)
    height = int(vb_height * scale)

    # Create a minimal HTML wrapper that fills the viewport with the SVG
    html_content = f"""<!DOCTYPE html>
<html><head><style>
  * {{ margin: 0; padding: 0; }}
  body {{ width: {width}px; height: {height}px; background: white; }}
  img {{ width: 100%; height: 100%; }}
</style></head>
<body><img src="file:///{svg_path.replace(os.sep, '/')}"></body></html>"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html_content)
        html_path = tmp.name

    try:
        cmd = [
            BROWSER,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            f"--window-size={width},{height}",
            f"--screenshot={png_path}",
            "--default-background-color=00000000",
            f"file:///{html_path.replace(os.sep, '/')}",
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=15)
        if os.path.exists(png_path) and os.path.getsize(png_path) > 0:
            # Crop to exact content size using Pillow
            try:
                from PIL import Image
                img = Image.open(png_path)
                img = img.crop((0, 0, width, height))
                img.save(png_path)
            except ImportError:
                pass
            return True
        return False
    finally:
        os.unlink(html_path)


def main():
    svg_files = [f for f in os.listdir(SCRIPT_DIR) if f.endswith(".svg")]
    if not svg_files:
        print("No SVG files found in diagrams/")
        return

    print(f"Using browser: {BROWSER}")
    print(f"Converting {len(svg_files)} SVG files...\n")

    for svg_file in sorted(svg_files):
        svg_path = os.path.join(SCRIPT_DIR, svg_file)
        png_path = svg_path.replace(".svg", ".png")
        print(f"  {svg_file} -> {svg_file.replace('.svg', '.png')} ... ", end="")
        if convert_svg_to_png(svg_path, png_path):
            size_kb = os.path.getsize(png_path) / 1024
            print(f"OK ({size_kb:.0f} KB)")
        else:
            print("FAILED")

    print("\nDone. Now run: python build_paper.py")


if __name__ == "__main__":
    main()
