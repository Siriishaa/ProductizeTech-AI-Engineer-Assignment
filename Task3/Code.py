# task_3_code.py

import os
import io
import json
import requests
import streamlit as st
from docx import Document
import pdfplumber


# ============ LLM CALL (OpenRouter-style) ============

def call_llm(template_text: str, reports_text: str) -> str:
    """
    Calls an LLM to generate a filled insurance template.
    You can adapt this to any LLM provider you like.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set in environment.")

    url = "https://openrouter.ai/api/v1/chat/completions"

    prompt = f"""
You are an insurance assistant. You will receive:

1) An insurance template (with placeholders or blank fields).
2) The text extracted from insurance photo reports.

Your job:
- Understand the template fields.
- Extract relevant values from the report text.
- Return the completed template as plain text, preserving the structure and headings
  as much as possible.

TEMPLATE:
----------------
{template_text}
----------------

PHOTO REPORT TEXT:
----------------
{reports_text}
----------------

Now produce the COMPLETED TEMPLATE below:
"""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # Optional but recommended:
        "HTTP-Referer": "https://your-app-url.example.com",
        "X-Title": "Insurance GLR Streamlit App",
    }

    data = {
        "model": "deepseek/deepseek-chat",  # You can change to any model available on OpenRouter
        "messages": [
            {"role": "system", "content": "You are a helpful assistant for auto-insurance claim reports."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }

    resp = requests.post(url, headers=headers, data=json.dumps(data))
    resp.raise_for_status()
    result = resp.json()
    content = result["choices"][0]["message"]["content"]
    return content


# ============ UTILITIES ============

def extract_text_from_docx(uploaded_file) -> str:
    doc = Document(uploaded_file)
    lines = []
    for para in doc.paragraphs:
        lines.append(para.text)
    # Also handle tables if present
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                lines.append(cell.text)
    return "\n".join(lines)


def extract_text_from_pdfs(uploaded_files) -> str:
    all_text = []
    for uf in uploaded_files:
        # Streamlit's UploadedFile is a file-like object; we must wrap since pdfplumber needs bytes or path
        bytes_data = uf.read()
        # reset pointer after read for safety if needed
        uf.seek(0)
        with pdfplumber.open(io.BytesIO(bytes_data)) as pdf:
            for page in pdf.pages:
                all_text.append(page.extract_text() or "")
    return "\n\n".join(all_text)


def create_docx_from_text(text: str) -> io.BytesIO:
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


# ============ STREAMLIT APP ============

def main():
    st.title("Insurance GLR Automation – Template Filler")

    st.markdown(
        """
Upload:
1. An insurance **template (.docx)**  
2. One or more **photo report PDFs (.pdf)**  

The app will:
- Extract text from the PDFs  
- Use an LLM to understand and fill the template  
- Provide a **filled .docx** for download  
        """
    )

    template_file = st.file_uploader("Upload Insurance Template (.docx)", type=["docx"])
    pdf_files = st.file_uploader("Upload Photo Reports (.pdf)", type=["pdf"], accept_multiple_files=True)

    if template_file and pdf_files:
        if st.button("Generate Filled Template"):
            with st.spinner("Processing template and reports with LLM..."):
                try:
                    template_text = extract_text_from_docx(template_file)
                    reports_text = extract_text_from_pdfs(pdf_files)

                    # Call LLM
                    filled_text = call_llm(template_text, reports_text)

                    # Show preview
                    st.subheader("Preview of Filled Template (Text)")
                    st.text_area("LLM Output (first part):", filled_text[:4000], height=300)

                    # Create downloadable DOCX
                    filled_docx_bytes = create_docx_from_text(filled_text)

                    st.download_button(
                        label="Download Filled Template (.docx)",
                        data=filled_docx_bytes,
                        file_name="filled_insurance_template.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )

                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        st.info("Please upload both a .docx template and at least one .pdf report.")


if __name__ == "__main__":
    main()
