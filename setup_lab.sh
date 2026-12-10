#!/usr/bin/env bash

set -e

cd "$(dirname "$0")"

echo "========================================"
echo "Information Retrieval - Assignment 01"
echo "BITS Virtual Lab Environment Setup"
echo "========================================"

echo "Installing Python dependencies..."
python -m pip install -r requirements.txt

echo "Downloading NLTK resources..."
python -m nltk.downloader stopwords wordnet

echo "Verifying Python dependencies..."
python -c "import streamlit, pymupdf, docx, openpyxl, pandas, nltk, jupyter_server_proxy; print('All dependencies available')"

echo "Verifying dataset..."
find dataset -type f | wc -l

echo "Environment setup completed."
