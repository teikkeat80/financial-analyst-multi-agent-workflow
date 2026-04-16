from models import FilingData, FilingQueryParams
from psycopg_pool import AsyncConnectionPool
from pgvector.psycopg import register_vector_async
from typing import List
import numpy as np

class VectorStore:
    def __init__(self, pool: AsyncConnectionPool):
        self.pool = pool

    async def init_storage(self):
        async with self.pool.connection() as conn:
            await register_vector_async(conn)

    async def save_filings(self, filing_data: FilingData):

        filings_sql = (
            "INSERT INTO filings\n"
            "(ticker, form_type, filing_date, section_item, source_url, html_content)\n"
            "VALUES (%s, %s, %s, %s, %s, %s)\n"
            "ON CONFLICT (ticker, form_type, filing_date, section_item)\n"
            "DO NOTHING\n"
            "RETURNING id;"
        )
        chunked_embeddings_sql = (
            "INSERT INTO filings_embeddings\n"
            "(filing_id, chunk_index, text_content, chunk_table_id, embedding)\n"
            "VALUES (%s, %s, %s, %s, %s)"
        )

        try:
            async with self.pool.connection() as conn:
                async with conn.transaction():
                    async with conn.cursor() as cur:

                        await cur.execute(filings_sql, filing_data.to_record())
                        result = await cur.fetchone()

                        if not result:
                            raise Exception("Filing already exists in database.")
                    
                        filing_id = result[0]
                        chunked_embeddings_records = [c.to_record(filing_id) for c in filing_data.chunked_embeddings if c.embedding is not None]

                        if chunked_embeddings_records:
                            await cur.executemany(chunked_embeddings_sql, chunked_embeddings_records)
        
        except Exception as e:
            print(f"Error saving filing data: {e}")
            raise e

    async def query_filings(self, params: FilingQueryParams):
        
        query_sql = (
            "SELECT id\n"
            "FROM filings\n"
            "WHERE ticker = %s\n"
            "AND form_type = %s\n"
            "AND section_item = %s\n"
            "AND (%s IS NULL OR filing_date >= %s)\n"
            "AND (%s IS NULL OR filing_date <= %s)"
        )        
        
        try:
            async with self.pool.connection() as conn:
                async with conn.cursor() as cur:
                
                    await cur.execute(query_sql, params.to_sql_params())
                    results = await cur.fetchall()

                    return [row[0] for row in results]

        except Exception as e:
            print(f"Error querying filing data: {e}")
            raise e

    async def retrieve_filings(self, filing_ids: List, query_embedding, top_k=5):

        query_embedding = np.array(query_embedding, dtype=np.float32)
        
        retrieval_sql = (
            "SELECT text_content, chunk_table_id, chunk_index\n"
            "FROM filings_embeddings\n"
            "WHERE filing_id = ANY(%s)\n"
            "ORDER BY embedding <=> %s\n"
            "LIMIT %s;"
        )
        retrieve_table_sql = (
            "SELECT text_content\n"
            "FROM filings_embeddings\n"
            "WHERE chunk_table_id = %s\n"
            "ORDER BY chunk_index ASC"
        )

        try:
            async with self.pool.connection() as conn:
                async with conn.cursor() as cur:

                    await cur.execute(retrieval_sql, (filing_ids, query_embedding, top_k))
                    results = await cur.fetchall()

                    final_context = []
                    processed_tables = set()

                    for row in results:
                        text_content, chunk_table_id, _ = row

                        if chunk_table_id is None:
                            final_context.append(text_content)
                            continue

                        if chunk_table_id not in processed_tables:
                            async with conn.cursor() as table_cur:
                                await table_cur.execute(retrieve_table_sql, (chunk_table_id,))
                                table_rows = await table_cur.fetchall()

                                combined_table_text = "\n".join([r[0] for r in table_rows])
                                final_context.append(f"<<<TABLE_START>>>\n{combined_table_text}\n<<<TABLE_END>>>")
                                processed_tables.add(chunk_table_id)

                    return final_context

        except Exception as e:
            print(f"Error retrieving filing data: {e}")
            raise e