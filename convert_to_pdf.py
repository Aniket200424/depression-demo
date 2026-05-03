#!/usr/bin/env python3
"""Convert README.md to PDF using markdown and weasyprint."""

import markdown
from weasyprint import HTML, CSS
from pathlib import Path

def md_to_pdf(md_file, pdf_file):
    """Convert Markdown file to PDF with styling."""
    
    # Read markdown file
    with open(md_file, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # Convert markdown to HTML
    html_content = markdown.markdown(
        md_content,
        extensions=['tables', 'fenced_code', 'toc']
    )
    
    # Add CSS styling for better PDF appearance
    css_styling = """
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            margin: 20px;
            background: white;
        }
        h1 {
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
            page-break-after: avoid;
        }
        h2 {
            color: #34495e;
            margin-top: 30px;
            page-break-after: avoid;
        }
        h3 {
            color: #7f8c8d;
            page-break-after: avoid;
        }
        code {
            background: #f4f4f4;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
            font-size: 0.9em;
        }
        pre {
            background: #2c3e50;
            color: #ecf0f1;
            padding: 15px;
            border-radius: 5px;
            overflow-x: auto;
            page-break-inside: avoid;
        }
        pre code {
            background: none;
            color: inherit;
            padding: 0;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
            page-break-inside: avoid;
        }
        th, td {
            border: 1px solid #bdc3c7;
            padding: 12px;
            text-align: left;
        }
        th {
            background: #34495e;
            color: white;
        }
        tr:nth-child(even) {
            background: #ecf0f1;
        }
        a {
            color: #3498db;
            text-decoration: none;
        }
        a:hover {
            text-decoration: underline;
        }
        blockquote {
            border-left: 4px solid #3498db;
            padding-left: 15px;
            color: #7f8c8d;
            page-break-inside: avoid;
        }
        ul, ol {
            margin: 10px 0;
        }
        li {
            margin: 5px 0;
        }
        .disclaimer, [class*="warning"] {
            background: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 10px 15px;
            margin: 15px 0;
            page-break-inside: avoid;
        }
    </style>
    """
    
    # Wrap HTML content
    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Depression Screening - Multimodal AI Analysis System</title>
        {css_styling}
    </head>
    <body>
        {html_content}
    </body>
    </html>
    """
    
    # Convert to PDF
    HTML(string=full_html).write_pdf(pdf_file)
    print(f"✅ Successfully converted {md_file} to {pdf_file}")

if __name__ == "__main__":
    md_file = Path("README.md")
    pdf_file = Path("README.pdf")
    
    if md_file.exists():
        md_to_pdf(md_file, pdf_file)
    else:
        print(f"❌ Error: {md_file} not found")
