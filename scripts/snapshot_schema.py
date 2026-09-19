"""数据快照的表结构（docs/architecture.md §6.1）。

单独成文件、不依赖 akshare：fetch_snapshot 建库时使用，测试校验字段字典时也要读取它，
而测试环境不安装 data 依赖组。
"""

DDL = """
CREATE TABLE stocks (
    code VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, exchange VARCHAR NOT NULL,
    industry VARCHAR NOT NULL, sw_l2 VARCHAR, sw_l3 VARCHAR
);
CREATE TABLE financials (
    code VARCHAR NOT NULL, report_date DATE NOT NULL,
    revenue DOUBLE, net_profit_parent DOUBLE, gross_margin DOUBLE, net_margin DOUBLE,
    roe_weighted DOUBLE, roe_diluted DOUBLE, debt_to_asset DOUBLE, operating_cash_flow DOUBLE,
    eps_basic DOUBLE,
    PRIMARY KEY (code, report_date)
);
CREATE TABLE daily_prices (
    code VARCHAR NOT NULL, trade_date DATE NOT NULL,
    close_hfq DOUBLE, volume DOUBLE, amount DOUBLE,
    PRIMARY KEY (code, trade_date)
);
CREATE TABLE valuations (
    code VARCHAR NOT NULL, trade_date DATE NOT NULL,
    close DOUBLE, pe_ttm DOUBLE, pb DOUBLE, total_mv DOUBLE,
    PRIMARY KEY (code, trade_date)
);
COMMENT ON TABLE financials IS '年度财务，来源新浪 stock_financial_abstract。银行的 gross_margin
为数据源按营业总收入与营业成本机械计算的值，查询层按 data/fields.yaml 返回不适用';
COMMENT ON TABLE daily_prices IS '后复权日行情，来源新浪 stock_zh_a_daily；
复权口径与其他来源不同，不混用';
COMMENT ON TABLE valuations IS '估值与不复权收盘价，来源东方财富 stock_value_em';
"""
PRIMARY_KEYS = {
    "stocks": ["code"],
    "financials": ["code", "report_date"],
    "daily_prices": ["code", "trade_date"],
    "valuations": ["code", "trade_date"],
}
DATE_COLUMNS = {"report_date", "trade_date"}
