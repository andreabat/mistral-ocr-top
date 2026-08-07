# Mistral OCR Top

A powerful Dify plugin that leverages Mistral AI's latest OCR capabilities to extract structured text and layout information from documents.
Built on the Mistral OCR 4 model (`mistral-ocr-4-0`) and the Mistral AI Python SDK v2.

## Features

- **Document Understanding**: Extract text while preserving structure (headings, lists, tables).
- **Multi-format Support**: Process PDFs and common image formats.
- **Markdown Output**: Results are returned in clean markdown for easy LLM integration.
- **Customizable Extraction**: Define page ranges and image extraction limits.
- **Header/Footer Extraction**: Split page headers/footers out of the markdown body.
- **Table Rendering**: Choose markdown or HTML table output.
- **Confidence Scores**: Request per-word, per-page, or per-block confidence scores.

## Requirements

- Dify plugin runtime
- Mistral AI API key
- `mistralai>=2.9.1` (SDK v2)

## Installation

1. Import the plugin into your Dify workspace.
2. Configure your Mistral AI API key in the plugin settings.
3. Start using the Mistral OCR Top tool in your workflows.

## Author

- **Topcs**


