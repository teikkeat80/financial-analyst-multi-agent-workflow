from bs4 import BeautifulSoup
from markdownify import markdownify as md
from typing import List
import re
import uuid
from langchain_text_splitters import RecursiveCharacterTextSplitter
from models import FilingChunkedEmbeddings

# Convert html with tables to texts
def process_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table")

    for table in tables:
        markdown_table = md(str(table))
        replacement_text = f"\n<<<TABLE_START>>>\n{markdown_table}\n<<<TABLE_END>>>\n"
        table.replace_with(replacement_text)
    
    text = soup.get_text(separator="\n")

    return text

# Split large table (without preserving headers)
def table_splitter(table_text: str, chunk_size: int) -> List[str]:
    rows = table_text.split("\n")
    table_chunks = []
    current_chunk = ""

    for row in rows:
        if len(current_chunk) + len(row) > chunk_size:
            table_chunks.append(current_chunk)
            current_chunk = ""
        else:
            current_chunk += "\n" + row
    table_chunks.append(current_chunk)

    return table_chunks

# Chunk markdown texts with special handling for tables
def chunk_texts(raw_text: str, chunk_size: int, chunk_overlap: int) -> List[FilingChunkedEmbeddings]:
    segments = re.split(r"(<<<TABLE_START>>>[\s\S]*?<<<TABLE_END>>>)", raw_text)
    final_chunks = []
    current_buffer = ""
    chunk_index = 0

    def commit_buffer():
        nonlocal current_buffer, chunk_index
        if current_buffer.strip():
            final_chunks.append(FilingChunkedEmbeddings(
                chunk_index=chunk_index,
                text_content=current_buffer.strip()
            ))
            chunk_index += 1
            current_buffer = ""

    for segment in segments:
        if not segment.strip():
            continue

        is_table = "<<<TABLE_START>>>" in segment
        segment_len = len(segment)
        buffer_len = len(current_buffer)

        if buffer_len + segment_len <= chunk_size:
            current_buffer += "\n" + segment
        elif segment_len <= chunk_size:
            commit_buffer()
            current_buffer = segment
        else:
            commit_buffer()
            if is_table:
                table_id = str(uuid.uuid4())
                table_chunks = table_splitter(segment)
                for sub in table_chunks:
                    final_chunks.append(FilingChunkedEmbeddings(
                        chunk_index=chunk_index,
                        text_content=sub,
                        table_id=table_id
                    ))
                    chunk_index += 1
            else:
                text_chunks = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    separators=["\n\n", "\n", ". ", " ", ""]
                ).split_text(segment)
                for sub in text_chunks:
                    final_chunks.append(FilingChunkedEmbeddings(
                        chunk_index=chunk_index,
                        text_content=sub
                    ))
                    chunk_index += 1
            current_buffer = ""        
    
    commit_buffer()

    return final_chunks