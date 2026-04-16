from contextlib import asynccontextmanager
from mcp.server.fastmcp import FastMCP, Context
from typing import AsyncIterator
from services.storage_service import VectorStore
from dataclasses import dataclass
from psycopg_pool import AsyncConnectionPool
import config as cfg
from models import FilingQueryParams
from services.embedding_service import EmbeddingGeneratorLocal
from services.extractor_service import FilingExtractor
from utils import chunk_texts, process_html

# Define a type-safe context class
@dataclass
class AppContext:
    vectorstore: VectorStore
    embedding_generator: EmbeddingGeneratorLocal
    extractor: FilingExtractor

# Create the lifespan context manager
@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]: 

    # Initialise db
    vectorstore = VectorStore(AsyncConnectionPool(conninfo=cfg.DB_URL))
    await vectorstore.init_storage()

    # Initialise embedding generator
    embedding_generator = EmbeddingGeneratorLocal(model=cfg.EMBEDDING_MODEL, dimension=cfg.EMBEDDING_DIMENSION)

    # Initialise extractor
    extractor = FilingExtractor(api_key=cfg.SEC_API_KEY)

    try:
        yield AppContext(vectorstore=vectorstore, embedding_generator=embedding_generator, extractor=extractor)
    finally:
        await vectorstore.pool.close()

# Create the MCP server with the lifespan
mcp = FastMCP(
    name="SECFilings_mcp_server",
    host="0.0.0.0", 
    port=8050,
    lifespan=app_lifespan
)

# Ideally integrate into the query tool, here I just wanted to play with langgraph
@mcp.tool()
async def fetch_sec_filings(params: FilingQueryParams, ctx: Context):
    """
    Downloads a missing SEC filing from sec_api (sec-api.io) and saves it to the internal database.
    
    Instruction: 
    - DO NOT use this tool first. ONLY use this tool if 'query_sec_filings' returns exactly 'NO_FILING_FOUND' as per your SOP.
    - After this tool succeeded, you MUST immediately call 'query_sec_filings' again with the same parameters to retrieve the filing text, as per your SOP.
    
    Args:
        params: The exact SAME FilingQueryParams object used in your failed query.
            
    Returns:
        A success message indicating the filing was successfully saved. 
        As per your SOP, you MUST immediately call 'query_sec_filings' again after receiving this success message.
    """
    app_context: AppContext = ctx.request_context.lifespan_context

    filing_data = await app_context.extractor.extract(params)
    filing_data.chunk(chunk_size=cfg.CHUNK_SIZE, chunk_overlap=cfg.CHUNK_OVERLAP, chunk_func=chunk_texts, process_func=process_html)
    filing_data.generate_embeddings(embedding_generator=app_context.embedding_generator)

    await app_context.vectorstore.save_filings(filing_data)

    return "Filings fetched and stored."

# Query tool
@mcp.tool()
async def query_sec_filings(query: str, params: FilingQueryParams, ctx: Context) -> str:
    """
    Searches the internal SEC vector database for specific information within a company's filings.
    
    Instruction: 
    - ALWAYS use this tool FIRST when looking for SEC data, as per your SOP.
    
    Args:
        query: The specific financial question or topic to search for within the SEC filing context. This should be a concise question summarised from the data requirements and/or initial user query.
        params: The FilingQueryParams defining the ticker, form, section, and date range (from and to date).
            
    Returns:
        The relevant text extracted from the filing. 
        If the filing is missing from the database, it returns exactly 'NO_FILING_FOUND'.
    """
    app_context: AppContext = ctx.request_context.lifespan_context

    query_results = await app_context.vectorstore.query_filings(params)

    if not query_results:
        return "NO_FILING_FOUND"
    
    query_embedding = app_context.embedding_generator.generate([query])[0]

    retrieved_chunks = await app_context.vectorstore.retrieve_filings(query_results, query_embedding)

    if not retrieved_chunks:
        return "Filing found, but no relevant text matched the query"
    
    return f"--- SEC Context ---\n\n" + "\n\n...[CHUNK BREAK]...\n\n".join(retrieved_chunks)

if __name__ == "__main__":
    mcp.run(transport="streamable-http")