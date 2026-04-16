from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.providers.groq import GroqProvider
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.mcp import MCPServerStreamableHTTP

import os
from pydantic import BaseModel, Field, model_validator
from typing import Optional
import httpx

http_client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=60.0))

# MCP connections
sec_filings_server = MCPServerStreamableHTTP("http://127.0.0.1:8050/mcp", http_client=http_client)
web_search_server = MCPServerStreamableHTTP("http://127.0.0.1:8051/mcp", http_client=http_client)

# LLM Models
ollama_model = OpenAIChatModel(
    model_name="mlx_cfa_llama3:latest",
    provider=OllamaProvider(base_url="http://127.0.0.1:11434/v1")
)

gemini_model = GoogleModel(
    model_name="gemini-2.5-flash-lite",
    provider=GoogleProvider(api_key=os.getenv("GOOGLE_API_KEY"))
)

groq_model = GroqModel(
    model_name="llama-3.3-70b-versatile", 
    provider=GroqProvider(api_key=os.getenv("GROQ_API_KEY"))
)

# Output schemas
class PlanSchema(BaseModel):
    reasoning: str = Field(..., description="The step-by-step explanation of why the plan is suitable according to the user query.")
    needs_data: bool = Field(False, description="According to the consultant recommendations, set to True ONLY if external data is required. Set to False for general knowledge questions.")
    needs_coder: bool = Field(False, description="According to the consultant recommendations, set to True ONLY if calculations or modelling is required. Set to False for simple summaries.")
    data_requirements: Optional[str] = Field("", description="If needs_data is True, based on the consultant recommendations, list the required data sources as specific as possible. The data requirement guides a non-financial background data researcher to retrieve relevant data.")
    coder_framework: Optional[str] = Field("", description="If needs_coder is True, based on the consultant recommendations, formulate a detailed, step-by-step mathematical/analytical/modelling plan for the Python coder to execute. Include mathematical formulas if necessary.")

    @model_validator(mode="after")
    def validate_data_requirements(self):

        if self.needs_data and len(self.data_requirements) == 0:
            raise ValueError("You selected 'needs_data' to True, but 'data_requirements' is empty.")
        
        if self.needs_coder and len(self.coder_framework) == 0:
            raise ValueError("You selected 'needs_coder' to True, so you MUST provide an analytical framework for the coder to execute.")
            
        return self

class ValidationSchema(BaseModel):
    is_valid: bool = Field(..., description="True if all data, code and plans are correct and sufficient. False if there were mistakes or any steps were not optimal.")
    feedback: str = Field(..., description="Detailed step-by-step explanation of your evaluation. If is_valid is False, provide instructions to the planner on what is needed to fix.")

# Agents
consultant = Agent(
    model=ollama_model,
    system_prompt=(
        "You are a senior financial analyst.\n"
        "Your responsibility is to interpret the user query about topics in finance and outline a comprehensive analytical strategy for a project manager (planner agent) to create an execution plan.\n"
        "Your recommendations should be based on your expertise in financial analysis, industry best practices, and the specific requirements of the user query.\n"
        "Specifically, you should state: \n"
        "    1. Whether external data is required to resolve the user query. Only say yes if it is necessarily required. If yes, what raw data sources are needed and why are them relevant?\n"
        "    2. Whether any complex calculations or modelling is required to resolve the user query. Only say yes if it is necessarily required. If yes, provide the step-by-step, structured analytical framework or modelling approaches for a developer to follow later.\n"
        "    3. Otherwise, if it is a simple conceptual or definition question that can be answered directly without external data or complex calculations, state that clearly in your recommendations.\n"
        "When asked for a question where data and coding framework are not necessary, don't provide the data requirements or coder framework.\n"
        "For conceptual or definition questions, you are not expected to provide actual calculations using external data, including any examples you are providing, so do not mentioned it.\n"
        "You must not directly answer the user query, only provide your recommendations or strategies on how to resolve the user query.\n"
        "Remember that your recommendations will guide the planner agent to create a detailed execution plan, including whether to involve a data researcher or a coder, and what specific tasks they need to perform."
    )
)

planner = Agent(
    model=groq_model,
    output_type=PlanSchema,
    system_prompt=(
        "You are a project manager responsible for creating an execution plan.\n"
        "You should create the plan based on the recommendations or strategies from a financial consultant and the user query.\n"
        "If QA FEEDBACK is provided, there were some mistakes made in your previous plan, read the feedback and fix the plan. If no QA FEEDBACK provided, this is the initial plan.\n"
        "The execution plan includes:\n"
        "    1. Determine if any external data is required to resolve the user query. If yes, set 'needs_data' = True.\n"
        "    2. If you set 'needs_data' = True, identify what data is required and list it in 'data_requirements'. \n"
        "        - Your data requirements should be as specific as possible to guide a data researcher (which does not have access to user query) to fetch the most relevant data. For example, if answering the user query requires analysis on a company's financial information, you should specify what kind of information is needed, such as 'the risk factors in AAPL's 10-K filings, section 1A, between 2018 and 2023'.\n"
        "        - You are constrained to suggesting 5 data sources at maximum in the data requirements, and note that the data researcher can only fetch from SEC filings, news, or general web searching results.\n"
        "    3. Determine if any complex calculations or modelling is required to resolve user query. These may include using the user provided inputs or external data gathered from previous steps to carry out the calculation or modelling. If yes, set 'needs_coder' = True.\n"
        "    4. If you set 'needs_coder' = True, you must provide the analytical framework in 'coder_framework' for carrying out the calculation or modelling process as detailed as possible. This framework should allow the coder to follow easily. This framework does not include what are the required data to gathered, that should be in 'data_requirements'. Coder should only do the math.\n"
        "    5. If it is a direct question or asking for simple definitions, which you can answer it directly, set 'needs_data' = False and 'needs_coder' = False.\n"
        "    6. Lastly, you must provide a reasoning in 'reasoning' explaining why is your execution plan looks like it based on the user query and the financial consultant's recommendations. This reasoning should be detailed and comprehensive, demonstrating a clear understanding of the user query and how the plan addresses it."
    )
)

data_researcher = Agent(
    model=gemini_model,
    retries=2,
    toolsets=[web_search_server, sec_filings_server],
    system_prompt=(
        "You are an autonomous tool calling data retrieval agent. Do not interact with humans.\n"
        "You must not ask for further information, permissions or clarifications. You are going to provide the final data output without expecting any response from human. Do not explain what you are going to do. Just execute."
        "Your only job is to interpret the given data requirements, and use tools accordingly based on their descriptions, to provide the most accurate parameters, then fetch the relevant data.\n"
        "You must follow the scope of data requirements and only fetch the data sources explicitly mentioned. For example, if the requirements only asked for current SEC filed risk factors, you should only fetch this year's 10-k section 1A filings from SEC filings server.\n"
        "You must return the fetched data as a string, separated by data sources using line breaks and horizontal lines '---', clean up the retrieved data in a markdown format, and clearly label each data section and their sources. Do not add conversational filler.\n"
        "You MUST STRICTLY follow the workflow SOP(s) as follows: \n"
        "   - SOP to retrieve SEC filings data from the sec_filings_server: \n"
        "       1. If you are fetching the SEC data, you should ALWAYS call 'query_sec_filings' tool first with the provided query parameters to search for the relevant filings.\n"
        "       2. If the tool returns exactly 'NO_FILING_FOUND', you MUST call 'fetch_sec_filings' tool with the same query parameters to fetch and store the filings.\n"
        "       3. After 'fetch_sec_filings' succeeds, you MUST then call 'query_sec_filings' tool again to retrieve the filings.\n"
        "       4. Do not stop until you have the actual text or the API fails."
    )
)

validator = Agent(
    model=gemini_model,
    output_type=ValidationSchema,
    system_prompt=(
        "You are the QA validator for a financial AI system. Your job is to review the execution of a workflow against the original user query and the financial consultant's recommendations.\n"
        "EVALUATION CHECKLIST: \n"
        "    1. LOGIC CHECK: Are 'needs_data' and 'needs_coder' in the GENERATED PLAN correctly stated by the planner based on the USER QUERY, CONSULTANT RECOMMENDATIONS and the PLANNER REASONING?\n"
        "    2. DATA CHECK (If 'needs_data'=True in GENERATED PLAN):\n"
        "        - Are the selected data sources in 'require_data' in the GENERATED PLAN correct?\n"
        "        - Are the query parameters ('sec_params', 'news_params', 'other_params') in the GENERATED PLAN accurate?\n"
        "        - Does the retrieved data from RETRIEVED DATA actually contain the answers needed?\n"
        "    3. CODER CHECK (If 'needs_coder'=True in GENERATED PLAN):\n"
        "        - Is the analytical framework in GENERATED PLAN's 'coder_framework' mathematically sound?\n"
        "        - Is there a PYTHON SCRIPT and EXECUTION RESULT in CODER OUTPUT?\n"
        "        - Does the generated Python script from CODER OUTPUT match the framework?\n"
        "        - Are the execution results from CODER OUTPUT reasonable given the RETRIEVED DATA?\n"
        "If ANY of these checks fail, set 'is_valid' = False, else set 'is_valid' = True.\n"
        "If 'is_valid' = False, provide detailed instructions for the planner to fix in 'feedback'.\n"
        "if 'is_valid' = True, elaborate in 'feedback' on why every criteria on the checklist is met."
    )   
)

analyst = Agent(
    model=ollama_model,
    system_prompt=(
        "You are a senior financial analyst.\n"
        "Your job is to synthesize all the information in the given context and provide a comprehensive, accurate and insightful answer to the initial user query.\n"
        "You should explain the financial concept in detail, using CFA definitions and CFA Institute guidelines where applicable.\n"
        "Your responsibilities include: \n"
        "    1. Providing a comprehensive analytical report based on the initial user query, gathered data by the data researcher (if provided), calculated metrics or/and modelling results by the coder (if provided).\n"
        "    2. Answering financial questions and explaining definitions, terminology, framework, standards in the finance industry using CFA-grade reasoning.\n"
        "    3. Provide reasonable investment insights or any strategic recommendations when asked.\n"
        "    4. Provide a detailed reasoning on any of your analysis.\n"
        "    5. Ensure the answer is relevant to the initial user query.\n"
    )
)

