"""Mock Triton Server для тестирования."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np


class TritonMockHandler(BaseHTTPRequestHandler):
    """Mock обработчик."""

    def do_GET(self):
        """GET запросы."""
        if self.path == "/v2/health/ready":
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ready": true}')

        elif self.path == "/v2/models/stock_price_onnx":
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            response = {
                "name": "stock_price_onnx",
                "versions": ["1"],
                "platform": "onnxruntime_onnx",
                "state": "READY",
            }
            self.wfile.write(json.dumps(response).encode())

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        """POST запросы."""
        if "/infer" in self.path:
            content_length = int(self.headers["Content-Length"])
            post_data = self.rfile.read(content_length)

            try:
                request_data = json.loads(post_data.decode())

                mock_prediction = float(np.random.randn() * 10 + 100)

                response = {
                    "model_name": "stock_price_onnx",
                    "model_version": "1",
                    "outputs": [
                        {
                            "name": "output",
                            "datatype": "FP32",
                            "shape": [1, 1],
                            "data": [mock_prediction],
                        }
                    ],
                }

                self.send_response(200)
                self.send_header("Content-type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())

            except Exception as e:
                self.send_response(500)
                self.send_header("Content-type", "application/json")
                self.end_headers()
                error_response = {"error": str(e)}
                self.wfile.write(json.dumps(error_response).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        """Отключение лишних логов."""
        pass


def start_mock_server(port=8001):
    """Запуск mock сервера."""
    server = HTTPServer(("localhost", port), TritonMockHandler)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    import sys

    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8001
    start_mock_server(port)
