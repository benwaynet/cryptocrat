"""Agent modules for cryptocrat.

Crypto:
  - crypto_scanner: Discovers investment opportunities across crypto markets
  - sentiment: Single-asset sentiment classifier (legacy, uses simulated sources)
  - debate: Multi-agent debate panel for crypto (legacy)
  - context: Simulated source retriever (legacy)

Stock:
  - stock_screener: Discovers investment opportunities across the stock market
  - stock_review: Single-stock fundamental analysis (watchlist mode)
  - stock_debate: Multi-agent debate panel for equities
  - stock_context: Real yfinance data retriever

Shared:
  - llm: Ollama Cloud API client (chat + JSON mode)
  - schemas: Pydantic models for structured LLM outputs
  - golden_cases: Fixtures for agent evaluation
  - loss_analysis: Batch LLM analysis of losing trades
"""