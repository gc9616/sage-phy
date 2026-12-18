"""Serve results/web/ on :8777 with caching disabled, so re-rendered GIFs/pages always show fresh
(the stock `python -m http.server` lets the browser cache same-named gifs, which looks like stale
results during a demo).

    python results/web/serve_nocache.py
"""
import http.server
import socketserver

PORT = 8777


class NoCache(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), NoCache) as httpd:
        print(f"serving results/web/ (no-cache) on http://localhost:{PORT}")
        httpd.serve_forever()
