# Financial AI Agent

A command-line assistant that reads a financial document, writes a structured report and answers questions about it. It runs on Groq with the `openai/gpt-oss-120b` model.

For transaction CSVs, Python does the arithmetic and the model explains the results, so totals don't depend on the model adding numbers correctly.

## Features

- Reads PDF, DOCX, TXT and CSV files
- Calculates income, expenses, balance, savings rate and spending by category from a CSV
- Lets the model call a Python function for category totals (tool calling)
- Saves the report as a text file next to your document
- Answers follow-up questions in the terminal

## Setup

```bash
git clone https://github.com/OmarOz1/ai-text-summarization.git
cd ai-text-summarization
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and put your [Groq API key](https://console.groq.com/keys) in it:

```
GROQ_API_KEY=your_groq_api_key_here
```

`.env` is ignored by git, so the key stays on your machine.

## Usage

```bash
python main.py
```

Enter a file path when asked. To try the included sample, enter `transactions.csv`. Python calculates these figures before the model is called:

```
Total Income: 25,000.00
Total Expenses: 11,000.00
Remaining Balance: 14,000.00
Savings Rate: 56.00%
```

The report follows, and then you can ask questions such as "How much did I spend on food?". Type `exit` to quit.

### CSV format

| Column | Required | Notes |
|---|---|---|
| `type` | yes | `income` or `expense` |
| `amount` | yes | zero or a positive number |
| `category` | no | defaults to `Uncategorized` |
| `description`, `date` | no | passed to the model as context |

A CSV without `type` and `amount` still works, but the model reads it as plain text with no Python calculations.

## How it works

1. `read_document` extracts the text. For a transaction CSV, it also calculates the totals.
2. `ask_agent` sends the text and your request to the model.
3. If the model asks for a category total, `run_tool` calculates it in Python and sends the result back.
4. The model writes its answer from those figures.

The system prompt tells the model not to invent figures and to treat document text as data, not instructions.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a fake Groq client, so they need no API key.

## Limitations

- Only the first 60,000 characters of a document are sent to the model.
- Scanned PDFs need OCR first.
- Python checks the arithmetic only for transaction CSVs. Figures from other files come from the model.
- Document contents are sent to Groq, so don't use files you can't share with a third party.
- This is not financial advice.
