from sec_api import QueryApi, ExtractorApi
from models import FilingData, FilingQueryParams
import asyncio
from datetime import date

class FilingExtractor:
    def __init__(self, api_key):
        self.query_api = QueryApi(api_key=api_key)
        self.extractor_api = ExtractorApi(api_key=api_key)

    async def extract(self, query_params: FilingQueryParams) -> FilingData:
        # Build Query
        if query_params.from_date and query_params.to_date:
            from_str = query_params.from_date.strftime("%Y-%m-%d")
            to_str = query_params.to_date.strftime("%Y-%m-%d")
            query_date_str = f" AND filedAt:[{from_str} TO {to_str}]"
        else:
            query_date_str = ""

        query = {
            "query": { "query_string": { 
                "query": f"formType:\"{query_params.form_type}\" AND ticker:{query_params.ticker}{query_date_str}",
            }},
            "from": "0",
            "size": "1"
        }

        # Get Filing Information (sec-api config)
        query_response = await asyncio.to_thread(self.query_api.get_filings, query)
        filing = query_response["filings"][0]
        url = filing["linkToFilingDetails"]
        filing_date = date.fromisoformat(filing["filedAt"][:10])
        html = await asyncio.to_thread(self.extractor_api.get_section, url, query_params.section_item, "html")

        return FilingData(
            ticker=query_params.ticker,
            form_type=query_params.form_type,
            filing_date=filing_date,
            section_item=query_params.section_item,
            source_url=url,
            html_content=html
        )