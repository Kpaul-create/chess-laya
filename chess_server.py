"""Chess vs Hybrid AI — Laya + Gemini + Minimax running concurrently."""
import os, random
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
from flask import Flask, request, jsonify
from flask_cors import CORS
import chess
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

_laya_router = None
_gemini_client = None
_executor = ThreadPoolExecutor(max_workers=3)


def get_laya():
    global _laya_router
    if _laya_router is None:
        from laya import Router
        _laya_router = Router(preload=False)
    return _laya_router


def get_gemini():
    global _gemini_client
    if _gemini_client is None and GEMINI_API_KEY:
        from google import genai
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


# ── Minimax (pure Python, depth 2 — fast, ~50ms) ─────────────────────────
# Minimax is a classical tree-search algorithm built here from scratch.
# It searches all legal moves up to `depth` plies, using alpha-beta pruning
# to skip branches that can't affect the result, and piece-square tables (PST)
# to score positions without searching deeper.

PIECE_VAL = {
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000
}

PST = {
    chess.PAWN: [
         0,  0,  0,  0,  0,  0,  0,  0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
         5,  5, 10, 25, 25, 10,  5,  5,
         0,  0,  0, 20, 20,  0,  0,  0,
         5, -5,-10,  0,  0,-10, -5,  5,
         5, 10, 10,-20,-20, 10, 10,  5,
         0,  0,  0,  0,  0,  0,  0,  0],
    chess.KNIGHT: [
        -50,-40,-30,-30,-30,-30,-40,-50,
        -40,-20,  0,  0,  0,  0,-20,-40,
        -30,  0, 10, 15, 15, 10,  0,-30,
        -30,  5, 15, 20, 20, 15,  5,-30,
        -30,  0, 15, 20, 20, 15,  0,-30,
        -30,  5, 10, 15, 15, 10,  5,-30,
        -40,-20,  0,  5,  5,  0,-20,-40,
        -50,-40,-30,-30,-30,-30,-40,-50],
    chess.BISHOP: [
        -20,-10,-10,-10,-10,-10,-10,-20,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -10,  0,  5, 10, 10,  5,  0,-10,
        -10,  5,  5, 10, 10,  5,  5,-10,
        -10,  0, 10, 10, 10, 10,  0,-10,
        -10, 10, 10, 10, 10, 10, 10,-10,
        -10,  5,  0,  0,  0,  0,  5,-10,
        -20,-10,-10,-10,-10,-10,-10,-20],
    chess.ROOK: [
         0,  0,  0,  0,  0,  0,  0,  0,
         5, 10, 10, 10, 10, 10, 10,  5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
         0,  0,  0,  5,  5,  0,  0,  0],
    chess.QUEEN: [
        -20,-10,-10, -5, -5,-10,-10,-20,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -10,  0,  5,  5,  5,  5,  0,-10,
         -5,  0,  5,  5,  5,  5,  0, -5,
          0,  0,  5,  5,  5,  5,  0, -5,
        -10,  5,  5,  5,  5,  5,  0,-10,
        -10,  0,  5,  0,  0,  0,  0,-10,
        -20,-10,-10, -5, -5,-10,-10,-20],
    chess.KING: [
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -20,-30,-30,-40,-40,-30,-30,-20,
        -10,-20,-20,-20,-20,-20,-20,-10,
         20, 20,  0,  0,  0,  0, 20, 20,
         20, 30, 10,  0,  0, 10, 30, 20],
}


def evaluate(board):
    if board.is_checkmate():
        return -99999 if board.turn == chess.BLACK else 99999
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    score = 0
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if not p:
            continue
        table = PST.get(p.piece_type, [0] * 64)
        idx = sq if p.color == chess.BLACK else chess.square_mirror(sq)
        val = PIECE_VAL[p.piece_type] + table[idx]
        score += val if p.color == chess.BLACK else -val
    return score


def order_moves(board):
    def key(m):
        s = 0
        if board.is_capture(m):
            v = board.piece_at(m.to_square)
            a = board.piece_at(m.from_square)
            if v and a:
                s += 10 * PIECE_VAL[v.piece_type] - PIECE_VAL[a.piece_type]
        if m.promotion:
            s += 800
        return s
    return sorted(board.legal_moves, key=key, reverse=True)


def minimax(board, depth, alpha, beta, maximizing):
    if depth == 0 or board.is_game_over():
        return evaluate(board), None
    best_move = None
    if maximizing:
        best = -999999
        for m in order_moves(board):
            board.push(m)
            val, _ = minimax(board, depth - 1, alpha, beta, False)
            board.pop()
            if val > best:
                best, best_move = val, m
            alpha = max(alpha, best)
            if beta <= alpha:
                break
        return best, best_move
    else:
        best = 999999
        for m in order_moves(board):
            board.push(m)
            val, _ = minimax(board, depth - 1, alpha, beta, True)
            board.pop()
            if val < best:
                best, best_move = val, m
            beta = min(beta, best)
            if beta <= alpha:
                break
        return best, best_move


def run_minimax(board):
    # depth 2 is ~50ms, depth 3 is ~500ms — use 2 for speed
    maximizing = board.turn == chess.BLACK
    _, move = minimax(board.copy(), 2, -999999, 999999, maximizing)
    return move


# ── Laya — 2 calls: route + pick (collapsed from 4) ──────────────────────
def is_hanging(board, sq):
    p = board.piece_at(sq)
    if not p:
        return False
    atk = board.attackers(not p.color, sq)
    dfn = board.attackers(p.color, sq)
    if not atk:
        return False
    if not dfn:
        return True
    return min(PIECE_VAL.get(board.piece_at(a).piece_type, 0) for a in atk) < PIECE_VAL.get(p.piece_type, 0)


def gives_check(board, move):
    b2 = board.copy()
    b2.push(move)
    return b2.is_check()


def safe_move(board, move):
    """True if move doesn't drop material or leave piece hanging."""
    def mat(b, c):
        return sum(len(b.pieces(pt, c)) * PIECE_VAL[pt]
                   for pt in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN])
    before = mat(board, board.turn) - mat(board, not board.turn)
    b2 = board.copy()
    b2.push(move)
    after = mat(b2, board.turn) - mat(b2, not board.turn)
    if after < before - 50:
        return False
    if is_hanging(b2, move.to_square):
        return False
    return True


def run_laya(board):
    legal = list(board.legal_moves)
    if not legal:
        return None, {}

    checks   = [m for m in legal if gives_check(board, m)]
    captures = [m for m in legal if board.is_capture(m)]
    hanging  = [m for m in captures if is_hanging(board, m.to_square)]

    # Call 1: route — what tactical priority?
    route_state = {
        "fen": board.fen(),
        "checks": len(checks),
        "captures": len(captures),
        "hanging": len(hanging),
        "move_number": board.fullmove_number,
    }
    route_q = {
        "tactic": {
            "type": "choice",
            "instructions": "What is the primary tactical priority for the engine in this chess position?",
            "criteria": {
                "checkmate":    "forced mate or check is available",
                "win_material": "a hanging or free piece can be captured",
                "fork":         "a fork attacking multiple pieces is available",
                "pin_skewer":   "a pin or skewer can be exploited",
                "positional":   "no immediate tactic; focus on positional play",
            }
        },
        "forced": {
            "type": "noul",
            "instructions": "Is there a forced tactical sequence available for the engine right now?"
        }
    }
    tactic, forced = "positional", False
    try:
        res = get_laya().predict(route_state, route_q)
        tactic = res["answers"]["tactic"]["choice"]
        forced = res["answers"]["forced"]["noul"] > 0.45
    except Exception as e:
        print("Laya route error:", e)

    # Build focused candidate set based on routing
    CENTER = {chess.D4, chess.D5, chess.E4, chess.E5,
              chess.C3, chess.C6, chess.F3, chess.F6}
    if tactic == "checkmate" or checks:
        ordered = checks + [m for m in captures if m not in checks]
        cands = (ordered + [m for m in legal if m not in ordered])[:40]
    elif tactic in ("win_material", "fork") and (hanging or captures):
        ordered = hanging + [m for m in captures if m not in hanging]
        cands = (ordered + [m for m in legal if m not in ordered])[:40]
    else:
        cands = sorted(legal, key=lambda m: 2 if m.to_square in CENTER else 0, reverse=True)[:40]

    # Blunder filter
    safe = [m for m in cands if safe_move(board, m)]
    cands = safe if len(safe) >= 3 else cands[:max(3, len(cands))]

    # Call 2: pick best move from filtered candidates
    labels = {m.uci(): board.san(m) for m in cands}
    pick_state = {
        "fen": board.fen(),
        "turn": "Black" if board.turn == chess.BLACK else "White",
        "move_number": board.fullmove_number,
        "tactical_focus": tactic.replace("_", " "),
    }
    pick_q = {
        "best_move": {
            "type": "choice",
            "instructions": (
                f"You are a competitive chess engine. Tactical focus: {tactic.replace('_',' ')}. "
                "Pick the strongest, most punishing move. "
                "Prioritize checkmate threats, material gain, and tactical shots. Never blunder."
            ),
            "criteria": labels,
        }
    }
    try:
        res = get_laya().predict(pick_state, pick_q)
        uci  = res["answers"]["best_move"]["choice"]
        conf = res["answers"]["best_move"].get("confidence", 0.0)
        return chess.Move.from_uci(uci), {
            "tactic": tactic, "forced": forced,
            "candidates": len(cands), "conf": round(float(conf), 3)
        }
    except Exception as e:
        print("Laya pick error:", e)
        return random.choice(cands), {"tactic": tactic, "forced": forced, "candidates": len(cands), "conf": 0.0}


# ── Gemini ────────────────────────────────────────────────────────────────
def run_gemini(board, move_history, laya_san, mm_san, laya_info):
    client = get_gemini()
    if not client:
        return None, "no key"
    # Gemini supplies a recommendation, not an authority on chess legality.
    legal_by_san = {board.san(m): m for m in board.legal_moves}
    legal_sans = list(legal_by_san)
    history_str = " ".join(move_history[-16:]) if move_history else "game start"
    prompt = (
        "You are a grandmaster chess engine playing as Black. Your ONLY goal is to WIN.\n\n"
        f"FEN: {board.fen()}\n"
        f"Move history: {history_str}\n"
        f"Laya suggests: {laya_san} (tactic: {laya_info.get('tactic','?')})\n"
        f"Minimax suggests: {mm_san}\n"
        f"Legal moves: {', '.join(legal_sans)}\n\n"
        "1. Check for checkmate in 1-3 moves first.\n"
        "2. Then look for forks, pins, skewers, free pieces.\n"
        "3. Otherwise maximise positional advantage.\n"
        "4. NEVER lose material without compensation.\n"
        "Reply with ONLY the move in SAN notation. Nothing else."
    )
    try:
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        if not isinstance(resp.text, str) or not resp.text.strip():
            return None, "No recommendation"
        # Unwrap a single Markdown-style move and harmless annotation marks;
        # do not parse arbitrary text or accept python-chess null moves.
        raw = resp.text.strip().strip("`").strip().rstrip("!?")
        move = legal_by_san.get(raw)
        if move is None or move not in board.legal_moves:
            return None, "Rejected: invalid recommendation"
        return move, board.san(move)
    except Exception as e:
        print("Gemini error:", type(e).__name__)
        return None, "Gemini unavailable"


# ── Consensus — all three run in parallel ─────────────────────────────────

# ── Background analysis store ─────────────────────────────────────────────
_pending = {}  # game_id -> Future


def background_analysis(fen, move_history, mm_san):
    board = chess.Board(fen)
    laya_move, laya_info = run_laya(board.copy())
    laya_san = board.san(laya_move) if laya_move else "none"
    gemini_move, gemini_raw = run_gemini(
        board.copy(), move_history, laya_san, mm_san, laya_info
    )
    gemini_san = board.san(gemini_move) if gemini_move else gemini_raw
    return {"laya": laya_san, "gemini": gemini_san, "laya_info": laya_info}


# ── Flask routes ──────────────────────────────────────────────────────────
@app.route("/")
def index():
    return open(__file__.replace("chess_server.py", "chess.html")).read()


@app.route("/move", methods=["POST"])
def move():
    data  = request.json
    board = chess.Board(data["fen"])
    if board.is_game_over():
        return jsonify({"error": "game over"})

    # Minimax answers instantly (~50 ms) — no waiting
    mm_move = run_minimax(board.copy())
    if mm_move is None:
        mm_move = random.choice(list(board.legal_moves))

    mm_san = board.san(mm_move)
    board.push(mm_move)

    # Laya + Gemini run in background; client polls /analysis
    game_id = data.get("game_id", "default")
    _pending[game_id] = _executor.submit(
        background_analysis,
        chess.Board(data["fen"]).fen(),
        data.get("history", []),
        mm_san,
    )

    return jsonify({
        "move":      mm_move.uci(),
        "san":       mm_san,
        "fen":       board.fen(),
        "minimax":   mm_san,
        "game_over": board.is_game_over(),
        "result":    board.result() if board.is_game_over() else None,
    })


@app.route("/analysis", methods=["POST"])
def analysis():
    game_id = (request.json or {}).get("game_id", "default")
    fut = _pending.get(game_id)
    if fut is None:
        return jsonify({"ready": False})
    if not fut.done():
        return jsonify({"ready": False})
    try:
        result = fut.result()
        _pending.pop(game_id, None)
        return jsonify({"ready": True, **result})
    except Exception:
        _pending.pop(game_id, None)
        return jsonify({"ready": True, "laya": "error", "gemini": "error", "laya_info": {}})


if __name__ == "__main__":
    print("\n  Chess vs Hybrid AI  --  http://localhost:5050")
    print(f"  Gemini: {'ready' if GEMINI_API_KEY else 'no key in .env'}\n")
    app.run(host="0.0.0.0", port=5050, debug=False)

