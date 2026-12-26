"""Regression tests for Chess-Laya's Gemini output boundary; no network or API key."""
import unittest
import time
from types import SimpleNamespace
from unittest.mock import patch
import chess
import chess_server as server


def model_response(text):
    return SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_: SimpleNamespace(text=text)))


class GeminiValidationTests(unittest.TestCase):
    def setUp(self):
        self.board = chess.Board()
        self.board.push_san('e4')

    def run_response(self, text, board=None):
        if board is None:
            board = self.board
        original = board.fen()
        with patch.object(server, 'get_gemini', return_value=model_response(text)):
            result = server.run_gemini(board, [], 'none', 'Nc6', {})
        self.assertEqual(board.fen(), original)
        return result

    def test_null_moves_rejected(self):
        for text in ('--', '0000', 'Z0'):
            with self.subTest(text=text):
                self.assertEqual(self.run_response(text), (None, 'Rejected: invalid recommendation'))

    def test_illegal_and_extra_text_rejected(self):
        for text in ('Qh4', 'Nc6 followed by d5', '1. Nc6', 'xyz'):
            with self.subTest(text=text):
                self.assertEqual(self.run_response(text), (None, 'Rejected: invalid recommendation'))

    def test_empty_and_missing_response(self):
        for text in ('', '   ', None):
            with self.subTest(text=text):
                self.assertEqual(self.run_response(text), (None, 'No recommendation'))

    def test_valid_and_formatted_san(self):
        for text in ('Nc6', ' Nc6 ', '`Nc6`', 'Nc6!'):
            with self.subTest(text=text):
                move, san = self.run_response(text)
                self.assertEqual(san, 'Nc6')
                self.assertIn(move, self.board.legal_moves)

    def test_special_legal_moves(self):
        for fen in ('r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1', '4k3/8/8/8/8/8/1p6/4K3 b - - 0 1', '4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1'):
            board = chess.Board(fen)
            for expected in board.legal_moves:
                san = board.san(expected)
                with self.subTest(san=san):
                    self.assertEqual(self.run_response(san, board), (expected, san))

    def test_provider_error_does_not_leak_details(self):
        client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_: (_ for _ in ()).throw(RuntimeError('sensitive provider detail'))))
        with patch.object(server, 'get_gemini', return_value=client):
            self.assertEqual(server.run_gemini(self.board, [], 'none', 'Nc6', {}), (None, 'Gemini unavailable'))

    def test_actual_flask_move_and_analysis_routes(self):
        # Laya and Gemini are external providers. Substitute a known bad model response,
        # but run actual Minimax, executor, Flask endpoints, and analysis serialization.
        with patch.object(server, 'run_laya', return_value=(chess.Move.from_uci('b8c6'), {})), patch.object(server, 'get_gemini', return_value=model_response('--')):
            api = server.app.test_client()
            move = api.post('/move', json={'fen': self.board.fen(), 'history':['e4'], 'game_id':'gemini-regression'})
            self.assertEqual(move.status_code, 200)
            self.assertIn(chess.Move.from_uci(move.json['move']), self.board.legal_moves)
            for _ in range(100):
                result = api.post('/analysis', json={'game_id':'gemini-regression'}).json
                if result['ready']:
                    break
                time.sleep(.01)
            self.assertTrue(result['ready'])
            self.assertEqual(result['gemini'], 'Rejected: invalid recommendation')
            self.assertEqual(result['laya'], 'Nc6')


if __name__ == '__main__':
    unittest.main()
