import os
import json
from datetime import datetime, timedelta

import pandas as pd

from agent import build_financial_agent
from metrics import fetch_aapl_history, compute_kpis, dataframe_to_markdown


def load_config():
    model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    years = int(os.getenv("AAPL_YEARS", "5"))
    return {"model": model, "years": years}


def main():
    cfg = load_config()
    print(f"Using model: {cfg['model']}")

    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=365 * cfg["years"])

    print("Downloading AAPL data with yfinance ...")
    df = fetch_aapl_history(start=start_date, end=end_date)
    if df.empty:
        raise RuntimeError("No data returned from yfinance for AAPL.")

    print("Computing KPIs ...")
    kpis = compute_kpis(df)
    kpi_table = dataframe_to_markdown(pd.DataFrame([kpis]))

    sample_table = dataframe_to_markdown(df.tail(10).reset_index())

    agent = build_financial_agent(model=cfg["model"])

    system_directives = (
        "You are a financial analysis agent tasked to produce a concise report "
        "for Apple Inc. (ticker: AAPL). You will be given historical market data "
        "and computed KPIs. Provide a clear, structured analysis including: "
        "1) Market performance and trends, 2) Risk and macro context, 3) Outlook. "
        "Finally, provide 5 actionable sales growth tips for the upcoming years. "
        "Keep the report under 500 words. Use bullet points where helpful."
    )

    user_content = (
        f"Time horizon: last {cfg['years']} years (approx).\n\n"
        f"Computed KPIs (single-row table):\n{kpi_table}\n\n"
        f"Recent sample data (last 10 rows):\n{sample_table}\n\n"
        "Please generate the report now."
    )

    print("Generating report with Llama via Ollama ...")
    report = agent.generate_report(system_directives=system_directives, user_content=user_content)

    print("\n===== Apple Inc. Financial Report =====\n")
    print(report)
    print("\n===== End Report =====\n")


if __name__ == "__main__":
    main()


