from mcp.server.fastmcp import FastMCP
from asyncddgs import aDDGS

# Create the MCP server
mcp = FastMCP(name="WebSearch_mcp_server", host="0.0.0.0", port=8051)

@mcp.tool()
async def news_search(query: str, max_results: int = 5) -> str:
    """
    Searches the web specifically for recent financial-related news articles, press releases, and current events.

    Use this tool when you need timely, data-sensitive event information that may impact financial markets, 
    such as earnings reports, product launches, M&A or CEO announcements, regulatory changes, or macroeconomic news. 

    Args:
        query (str): The topic or event to search for (e.g., "Apple's iPhone 17 launch news", "Latest earnings report on TSLA", "Recent M&A activities in the tech industry").
        max_results (int): The maximum number of results to return (default is 5, do not exceed 10).

    Returns:
        A formatted string containing the search results, including article titles, dates, snippets, and sources.
    """
    try:
        async with aDDGS() as ddgs:
            results = await ddgs.news(query, max_results=max_results)
            formatted_news = [f"Results for: {query}\n" + "="*20]
            
            for i, article in enumerate(results, 1):
                title = article.get("title", "No title")
                date = article.get("date", "No date")
                body = article.get("body", "No body")
                url = article.get("url", "No url")
                
                formatted_news.append(
                    f"{i}. {title}\nDate: {date}\nSnippet: {body}\nSource: {url}\n"
                )
                
            return "--- NEWS Context ---" + "\n".join(formatted_news)

    except Exception as e:
        return f"Error performing news search: {e}"

@mcp.tool()
async def text_search(keywords: str, max_results: int = 5) -> str:
    """
    Performs a general web search to find standard websites, Wikipedia articles, and reference data.
    
    Use this tool for general knowledge gathering, historical facts, company background information, 
    or definitions.

    Use this tool only when the other data gathering tools:
    1. SEC filings search tool
    2. News search tool
    or your knowledge base cannot provide the necessary information to answer the user query. This tool is best for answering questions generally, providing background information, or when you need to gather a broad range of perspectives on a topic.
   
    Args:
        keywords: The search terms to look up (e.g., "Discounted Cash Flow formula definition"). You should breakdown the user query and extract the most relevant keywords to search, do not use the entire user query as keywords for web search.
        max_results: The maximum number of web results to return (default is 5, do not exceed 10).
        
    Returns:
        A formatted string containing the webpage titles, text snippets, and source URLs.
    """
    try:
        async with aDDGS() as ddgs:
            results = await ddgs.text(keywords, max_results=max_results)
            formatted_texts = [f"Results for: {keywords}\n" + "="*20]
            
            for i, article in enumerate(results, 1):
                title = article.get("title", "No title")
                body = article.get("body", "No body")
                href = article.get("href", "No href")
                
                formatted_texts.append(
                    f"{i}. {title}\Body: {body}\nSource: {href}\n"
                )
                
            return "--- OTHER Context ---" + "\n".join(formatted_texts)

    except Exception as e:
        return f"Error performing text search: {e}"


if __name__ == "__main__":
    mcp.run(transport="streamable-http")