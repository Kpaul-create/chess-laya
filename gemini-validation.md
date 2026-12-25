# Chess-Laya: validating Gemini recommendations

**Scope.** One output-validation defect in `run_gemini` (Python Flask backend). Gemini is advisory: Minimax still chooses the actual move while background analysis displays suggestions.

**Reproduction (deterministic response replay, not a live Gemini observation).** After `1.e4`, The test supplied `--` to the actual Gemini response handler using an injected model client. The existing code fell back to `board.parse_san(raw)`, which accepts chess null moves (`--`, `0000`, `Z0`). The returned move was `0000` even though it was not in `board.legal_moves`; the `/analysis` endpoint displayed `--`. This is a real acceptance bug, not evidence that the hosted Gemini model emitted that response. The normal Minimax move remained legal.

**Fix.** Build a SAN-to-move dictionary from the current board's legal moves. Accept only a recommendation that maps to an actual legal move; canonicalize a single backtick-wrapped move or harmless annotation. Invalid recommendations, empty responses and provider errors show controlled statuses rather than an invalid move or exception detail. The board state is unchanged and Minimax remains independent.

**Evidence.** On the same `1.e4` board, the replay changed `/analysis.gemini` from `--` to `Rejected: invalid recommendation`. Valid `Nc6` still maps to `b8c6`. Seven regression tests passed, covering three null-move spellings, illegal and multi-token output, empty and missing replies, ordinary and formatted SAN, castling/promotion/en-passant positions, provider failure, and the real `/move` and `/analysis` endpoints. The external models were substituted for deterministic tests; no live Gemini API request was made in this run.

## Reproduce

Install the project dependencies (the focused tests only need Flask, Flask-CORS, python-chess and python-dotenv), then run:

```bash
python -m unittest discover -s tests -v
```

AI-assisted debugging and testing; review the diff and test cases before presenting the result.
