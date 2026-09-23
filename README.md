# chess-laya

Play chess against a hybrid AI engine: **Minimax + Laya + Gemini** running in parallel consensus.

## How it works

- **Minimax** (depth 2, alpha-beta pruning + piece-square tables) — responds instantly ~20ms
- **Laya** — 2-stage tactical router: classifies position, filters blunders, picks best move
- **Gemini 2.5 Flash** — grandmaster-level reasoning with full board context
- All three vote on every move. Laya + Gemini update the panel in the background after Minimax plays instantly.

## Setup

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Gemini API key:

```
GEMINI_API_KEY=your_key_here
```

## Run

```bash
python chess_server.py
```

Open **http://localhost:5050**

## Stack

- [Laya](https://github.com/NandhaKishorM/laya) — non-autoregressive decision engine
- [Gemini](https://ai.google.dev/) — LLM reasoning
- [python-chess](https://python-chess.readthedocs.io/) — move generation
- [chess.js](https://github.com/jhlywa/chess.js) — browser move validation
- [Lichess CBurnett pieces](https://lichess.org/) — piece SVGs
