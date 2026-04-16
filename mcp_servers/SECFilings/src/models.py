from config import FORM_TYPES, VALID_SECTIONS, SECTION10K_ITEMS, SECTION10Q_ITEMS, SECTION8K_ITEMS
from pydantic import BaseModel, Field, model_validator
from typing import List, Optional, Callable
from datetime import date
from services.embedding_service import EmbeddingGeneratorLocal

class FilingChunkedEmbeddings(BaseModel):
    chunk_index: int
    text_content: str
    chunk_table_id: Optional[str] = None
    embedding: Optional[List[float]] = None

    def to_record(self, filing_id: int) -> tuple:
        return (
            filing_id,
            self.chunk_index,
            self.text_content,
            self.chunk_table_id,
            self.embedding
        )
    
class FilingData(BaseModel):
    ticker: str
    form_type: FORM_TYPES
    filing_date: date
    section_item: str
    source_url: str
    html_content: str
    chunked_embeddings: List[FilingChunkedEmbeddings] = Field(default_factory=list)

    def generate_embeddings(
            self, 
            embedding_generator: EmbeddingGeneratorLocal
    ) -> None:  
        if not self.chunked_embeddings:
            return
        
        text_chunks = [chunk.text_content for chunk in self.chunked_embeddings]
        vectors = embedding_generator.generate(text_chunks)

        if len(vectors) != len(self.chunked_embeddings):
            return
            
        for i, vector in enumerate(vectors):
            self.chunked_embeddings[i].embedding = vector

    def chunk(
            self, 
            chunk_size, 
            chunk_overlap, 
            chunk_func: Callable[[str, int, int], List[FilingChunkedEmbeddings]], 
            process_func: Callable[[str], str]
    ) -> None:
        text = process_func(self.html_content)
        self.chunked_embeddings = chunk_func(text, chunk_size, chunk_overlap)
    
    def to_record(self) -> tuple:
        return (
            self.ticker,
            self.form_type,
            self.filing_date,
            self.section_item,
            self.source_url,
            self.html_content
        )

class FilingQueryParams(BaseModel):
    ticker: str = Field(..., description="US's stock ticker symbol, e.g. AAPL")
    form_type: FORM_TYPES = Field(
        ...,
        description="SEC form type. Must be one of:\n"
        "'10-K' (for Annual Reports)\n"
        "'10-Q' (for Quarterly Reports)\n"
        "'8-K' (for Current Events Reports)"
    )
    section_item: str = Field(
        ...,
        description=(
            "The exact section item number/string. Must correspond to the selected form_type.\n"
            "If form_type is '10-K', valid section items include:\n"
            "\n".join([f"'{key}' ({value})" for key, value in SECTION10K_ITEMS.items()]) + "\n\n"
            "If form_type is '10-Q', valid section items include:\n"
            "\n".join([f"'{key}' ({value})" for key, value in SECTION10Q_ITEMS.items()]) + "\n\n"
            "If form_type is '8-K', valid section items include:\n"
            "\n".join([f"'{key}' ({value})" for key, value in SECTION8K_ITEMS.items()]) + "\n\n"
            "DO NOT write words like 'Risk Factors'; write the exact code (e.g., '1A')."
        )
    )
    from_date: Optional[date] = Field(
        None, 
        description=(
            "Start date range to search for the filing. MUST be in YYYY-MM-DD format."
            "Depends on the query, whether the user asks for a yearly/quarterly/recent filing," 
            "set this date as the BEGINNING of the date range you want to search for."
            "For example, if the user asks for the most recent 10-K risk factors, "
            "you can set 'from_date' to be 2 or 3 years ago from today "
            "to cover the typical range of 10-K filings that would contain relevant information."
        )
    )
    to_date: Optional[date] = Field(
        None, 
        description=(
            "End date range to search for the filing. MUST be in YYYY-MM-DD format."
            "Depends on the query, whether the user asks for a yearly/quarterly/recent filing," 
            "set this date as the END of the date range you want to search for."
            "For example, if the user asks for the most recent 10-K risk factors, "
            "you can set 'to_date' as today to cover the latest 10-K filings that would contain relevant information."
        )
    )

    @model_validator(mode="after")
    def check_date(self):
        if (self.from_date is None) != (self.to_date is None):
            raise ValueError(
                "Date validation failed: You must provide BOTH 'from_date' and 'to_date', or NEITHER."
            )
        if self.to_date <= self.from_date:
            raise ValueError("to_date must be later than from_date")
        return self
    
    @model_validator(mode="after")
    def check_section_item(self):
        if self.section_item not in VALID_SECTIONS.get(self.form_type, set()):
            raise ValueError(f"Invalid section_item '{self.section_item}' for form_type '{self.form_type}'")
        return self

    def to_sql_params(self) -> tuple:
        return (
            self.ticker,
            self.form_type,
            self.section_item,
            self.from_date,
            self.from_date,
            self.to_date,
            self.to_date
        )
