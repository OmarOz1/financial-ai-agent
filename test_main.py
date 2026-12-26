import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from docx import Document

import main

SAMPLE = Path(__file__).with_name("transactions.csv")


class FakeClient:
    """Stands in for Groq: returns prepared messages in order."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )

    def create(self, **kwargs):
        # Copy the list, because ask_agent keeps appending to it
        self.requests.append(
            {**kwargs, "messages": list(kwargs["messages"])}
        )
        message = self.replies.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)]
        )


def text_reply(content):
    return SimpleNamespace(content=content, tool_calls=None)


def tool_reply(name, arguments):
    call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name=name, arguments=arguments)
    )
    return SimpleNamespace(content=None, tool_calls=[call])


@pytest.fixture
def df():
    return main.load_transactions(SAMPLE)


def test_totals(df):
    assert main.calculate_total_income(df) == 25000
    assert main.calculate_total_expenses(df) == 11000
    assert main.calculate_balance(df) == 14000
    assert main.calculate_savings_rate(df) == pytest.approx(56)


def test_savings_rate_without_income():
    df = pd.DataFrame({"type": ["expense"], "amount": [10]})
    assert main.calculate_savings_rate(df) is None


def test_spending_by_category(df):
    spending = main.calculate_spending_by_category(df)
    assert spending.index[0] == "Housing"
    assert spending["Food"] == 3400


@pytest.mark.parametrize("row", [
    {"type": "refund", "amount": 5},
    {"type": "income", "amount": -5},
    {"type": "income", "amount": None},
    {"type": "income", "amount": "abc"},
])
def test_bad_rows_are_rejected(row):
    with pytest.raises(ValueError):
        main.clean_transactions(pd.DataFrame([row]))


def test_category_tool_ignores_case(df):
    result = main.get_category_spending(df, " food ")
    assert result["total_spending"] == 3400


def test_category_tool_reports_unknown_category(df):
    result = main.get_category_spending(df, "Travel")
    assert "error" in result
    assert "Food" in result["available_categories"]


def test_bad_tool_calls_return_errors(df):
    assert "error" in main.run_tool(df, "delete_all", "{}")
    assert "error" in main.run_tool(
        df, "get_category_spending", "not json"
    )


def test_agent_runs_tool_and_sends_result_back(df):
    client = FakeClient(
        tool_reply("get_category_spending", '{"category": "Food"}'),
        text_reply("You spent 3,400 on food.")
    )

    answer = main.ask_agent(client, "doc", "Food total?", df)

    assert answer == "You spent 3,400 on food."
    tool_message = client.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert json.loads(tool_message["content"])["total_spending"] == 3400


def test_agent_offers_no_tools_without_transactions():
    client = FakeClient(text_reply("ok"))
    main.ask_agent(client, "doc", "Summarize")
    assert "tools" not in client.requests[0]


def test_agent_stops_after_too_many_tool_calls(df):
    reply = tool_reply("get_category_spending", '{"category": "Food"}')
    client = FakeClient(*[reply] * main.MAX_TOOL_ROUNDS)
    with pytest.raises(RuntimeError, match="too many tool calls"):
        main.ask_agent(client, "doc", "Food?", df)


def test_read_docx_with_table(tmp_path):
    doc = Document()
    doc.add_paragraph("Quarterly results")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Revenue"
    table.cell(0, 1).text = "900"
    path = tmp_path / "report.docx"
    doc.save(path)

    text = main.read_document(path)

    assert "Quarterly results" in text
    assert "Revenue | 900" in text


def test_read_pdf(tmp_path):
    path = tmp_path / "report.pdf"
    pdf = main.pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Net income 500")
    pdf.save(path)

    assert "Net income 500" in main.read_document(path)


def test_unsupported_file_is_rejected(tmp_path):
    path = tmp_path / "data.xlsx"
    path.write_text("x")
    with pytest.raises(ValueError, match="supported"):
        main.read_document(path)


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        main.create_client()
