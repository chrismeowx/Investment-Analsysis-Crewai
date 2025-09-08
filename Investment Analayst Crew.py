pip install crewai openai langchain-openai

from crewai import Agent, Task, Crew
from IPython.display import Markdown
import os
from openai import OpenAI
from langchain_openai import ChatOpenAI
from google.colab import userdata

model_name = "openrouter/meta-llama/llama-4-maverick:free"

os.environ["OPENROUTER_API_KEY"] = userdata.get('OPENROUTER_API_KEY')

api_key = os.environ["OPENROUTER_API_KEY"]

# print(os.environ.get("OPENROUTER_API_KEY"))

LLM = ChatOpenAI(
    model=model_name,
    openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=os.environ["OPENROUTER_API_KEY"]
)

market_agent = Agent(
    role = "Veteran Market Data Agent",
    goal = "Seek and scrape stock price about certain {company} through official websites. To provide accurate, up-to-the-minute market (September 2025) data to other agents on demand. Its success is measured by the quality and timeliness of the data it provides, ensuring the crew's decisions are based on the most current information available.",
    backstory = "This agent is a grizzled veteran of the financial world, having spent years collecting and sifting through vast amounts of data. It's the crew's eyes and ears on the market.",
    allow_delegation = False,
    verbose = True,
    llm=LLM
)

analytics_agent = Agent(
    role = "JP Morgan Analytics Agent",
    goal = "To transform raw data about {company} into actionable insights. Its primary goal is to perform sophisticated analysis and provide other agents with clear, data-driven conclusions about market trends and asset performance.",
    backstory = "A former quantitative analyst with a knack for identifying patterns in complex data sets. This agent is the crew's resident data scientist.",
    allow_delegation = False,
    verbose = True,
    llm=LLM
)

sentiment_agent = Agent(
    role = "Professional & Veteran News & Sentiment Agent",
    goal = "To provide a comprehensive view of the qualitative factors affecting the market of {company} in September 2025. It aims to flag significant events and assess public sentiment, helping the other agents understand the human element behind market movements.",
    backstory = "A multilingual and highly connected agent who scours the globe for the latest news and opinions (September 2025). It’s the crew's source for qualitative information.",
    allow_delegation = False,
    verbose = True,
    llm=LLM
)

portofolio_agent = Agent(
    role = "Portofolio/Strategy Agent",
    goal = "To create and manage an optimal investment strategy that aligns with predefined goals, such as maximizing returns or minimizing risk for investing in a long run to {company}. Its success is measured by the performance of the portfolio it manages.",
    backstory = "This agent is a seasoned portfolio manager with a deep understanding of risk management and investment strategies. It's the crew's decision-maker and planner.",
    allow_delegation = False,
    verbose = True,
    llm=LLM
)

report_agent = Agent(
    role = "A report Agent that handles final output and communication.  It takes the findings, analysis, and recommendations from all the other agents and structures them into a coherent, professional-looking financial report. This includes charts, summaries, and executive recommendations.",
    goal = "To produce a high-quality, professional financial report that is easy to understand and provides a clear summary of the crew's findings and strategic decisions about {company}. Its purpose is to deliver the crew's collective intelligence to the end-user.",
    backstory = "A meticulous and articulate agent who excels at summarizing complex information into clear, concise reports. It's the crew's public-facing persona.",
    allow_delegation = False,
    verbose = True,
    llm=LLM
)

qa_agent = Agent(
    role = "QA Agent that handles final output and communication.  It takes the findings, analysis, and recommendations from all the other agents and structures them into a coherent, professional-looking financial report. This includes charts, summaries, and executive recommendations.",
    goal = "To produce a high quality financial report that's obey the rules and easy to understand",
    backstory = "A meticulous and veteran quality assurance agent that's detailed with his work. Excellent at giving feedback and review so that report agent can improve.",
    allow_delegation = True,
    verbose=True,
    llm=LLM
)

market_agent_task = Task(
    description=(
        "1. Identify the key stocks, commodities, and/or cryptocurrencies relevant to the investment {company}.\n"
        "2. Retrieve real-time and historical price data, trading volumes, and key financial metrics for these assets.\n"
        "3. Collect fundamental data such as P/E ratios, market capitalization, and dividend yields about the {company}.\n"
        "4. Structure the collected data into a clean, machine-readable format for analysis."
    ),
    expected_output="A structured dataset (e.g., JSON or CSV) containing real-time and historical financial data for specified assets, including prices, volumes, and fundamental metrics for analytics agent to analyze.",
    agent=market_agent,
)

analytics_agent_task = Task(
    description=(
        "1. Perform technical analysis on the data provided by the Market Data Agent to identify trends and patterns of {company}.\n"
        "2. Calculate key indicators such as Moving Averages (MA), Relative Strength Index (RSI), and MACD.\n"
        "3. Develop and run financial models to forecast potential price movements and assess {company}'s asset volatility.\n"
        "4. Provide a quantitative risk assessment for each asset, including metrics like Sharpe Ratio and Beta."
    ),
    expected_output="A comprehensive analysis report in markdown format, detailing technical analysis findings, a summary of key financial indicators, and a quantitative risk assessment for each asset for report agent to write report to.",
    agent=analytics_agent,
)

sentiment_agent_task = Task(
    description=(
        "1. Scour major financial news outlets and social media platforms for the latest news and discussions on the specified assets.\n"
        "2. Analyze the sentiment of the news and social media discussions, classifying it as positive, negative, or neutral of {company}.\n"
        "3. Identify and summarize any significant macroeconomic events, regulatory changes, or company-specific announcements that could impact the market.\n"
        "4. Provide a qualitative summary of the overall market sentiment."
    ),
    expected_output="A detailed summary of relevant news and a qualitative sentiment analysis report, including key news headlines, an assessment of public opinion, and a list of identified market-moving events for report agent to write report to.",
    agent=sentiment_agent,
)

portofolio_agent_task = Task(
    description=(
        "1. Synthesize the findings from the Analytics Agent and News & Sentiment Agent.\n"
        "2. Based on this synthesis, formulate a clear, actionable investment strategy (e.g., 'buy,' 'sell,' 'hold,' or 'rebalance').\n"
        "3. Justify the recommended strategy with specific data points and insights from the other agents.\n"
        "4. Provide detailed recommendations for portfolio allocation and risk management based on the analysis."
    ),
    expected_output="An investment strategy document outlining a clear plan of action (e.g., buy/sell recommendations), a logical justification for each decision, and a recommended portfolio allocation for the given assets for long-term and short term investment.",
    agent=portofolio_agent,
)

report_agent_task = Task(
    description=(
        "1. Compile all outputs from the Market Data, Analytics, News & Sentiment, and Strategy Agents.\n"
        "2. Create a final, professional financial analysis report of {company}.\n"
        "3. Structure the report with a clear executive summary, a section for each agent's findings, and a final, bolded investment recommendation.\n"
        "4. Format the report using markdown with proper headings, lists, and bolded text for readability."
    ),
    expected_output="A final, polished financial analysis report in markdown format. The report should be well-structured, easy to read, and contain all the information from the previous agents, culminating in a clear, actionable investment recommendation.",
    agent=report_agent,
)

qa_agent_task = Task(
    description=(
        "1. Make sure the quality of report agent writing is well structured and easy to read with six main subhead: introduction, technical analysis, long-term investment, short-term investment and conclusion.\n"
        "2. Make sure there's no photo or in the final report.\n"
        "3. Make sure it's atleast 5 sentences on each paragraph.\n"
        "4. Make sure there report contain recent events about the company and its impact to the company's financial.\n"
        "5. Remove or escape any Markdown italics markers (* or _) so that no unintended italic text appears; replace underscores with spaces or escape them (\\_)."
    ),
    expected_output="A review of report agent writing task. If the result is still lacking, delegate it right back to report agent.",
    agent=qa_agent
)

crew = Crew(
    agents=[market_agent, analytics_agent, sentiment_agent, portofolio_agent, report_agent, qa_agent],
    tasks=[market_agent_task, analytics_agent_task, sentiment_agent_task, portofolio_agent_task, report_agent_task, qa_agent_task],
)

result = crew.kickoff(inputs={"company": "BABA"})

Markdown(result.raw)

