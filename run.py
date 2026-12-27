"""Launcher satu klik untuk aplikasi web MotoRec (IndoBERT + Hybrid CBF)."""

from __future__ import annotations

import argparse
import os

from app.config import settings

# Batasi thread BLAS/OpenMP sebelum memuat numpy/torch agar stabil di RAM 8 GB
os.environ.setdefault("OPENBLAS_NUM_THREADS", settings.openblas_num_threads)
os.environ.setdefault("OMP_NUM_THREADS", settings.omp_num_threads)
os.environ.setdefault("MKL_NUM_THREADS", settings.mkl_num_threads)
os.environ.setdefault("NUMEXPR_NUM_THREADS", settings.numexpr_num_threads)
os.environ.setdefault("TOKENIZERS_PARALLELISM", settings.tokenizers_parallelism)

import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn


def is_port_free(host: str, port: int) -> bool:
    """Return True if TCP port on host is available to bind."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) != 0


def find_available_port(host: str, start_port: int, span: int = 10) -> int:
    """Find the first free port in [start_port, start_port + span]."""
    for port in range(start_port, start_port + span + 1):
        if is_port_free(host, port):
            return port
    return start_port


def wait_and_open_browser(url: str, health_url: str, timeout_s: float = 45.0) -> None:
    """Poll /api/health until the server responds, then open the browser once."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.5)


def get_local_lan_ip() -> str:
    """Detect local Wi-Fi / LAN IPv4 address for mobile UAT access."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Jalankan server MotoRec dengan deteksi port otomatis.")
    parser.add_argument("--port", type=int, default=settings.port, help="Port awal yang dicoba (default dari .env/8000)")
    parser.add_argument("--no-browser", action="store_true", help="Jangan membuka browser otomatis")
    parser.add_argument("--lan", action="store_true", help="Buka akses Wi-Fi/Hotspot LAN (0.0.0.0) agar bisa diakses dari HP responden UAT")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    os.chdir(base_dir)
    if str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))

    bind_host = "0.0.0.0" if args.lan else "127.0.0.1"
    port = find_available_port("127.0.0.1", args.port, span=10)
    base_url = f"http://127.0.0.1:{port}"
    lan_ip = get_local_lan_ip() if args.lan else None

    print("=" * 60)
    print("  MotoRec - Chatbot Rekomendasi Motor (IndoBERT + CBF)")
    print("=" * 60)
    if port != args.port:
        print(f"[INFO] Port {args.port} sedang dipakai, memakai port {port}.")
    print(f"  Beranda      : {base_url}/")
    print(f"  Aplikasi     : {base_url}/app")
    print(f"  Video Demo   : {base_url}/demo")
    print(f"  Health Check : {base_url}/api/health")
    if lan_ip:
        print("-" * 60)
        print("  [MODE LAN / UAT HP AKTIF] Buka dari HP di Wi-Fi / Hotspot yang sama:")
        print(f"  Akses HP     : http://{lan_ip}:{port}/app")
    print("=" * 60)
    print("Tekan Ctrl+C di jendela ini untuk menghentikan server.")

    if not args.no_browser:
        threading.Thread(
            target=wait_and_open_browser,
            args=(f"{base_url}/", f"{base_url}/api/health", 45.0),
            daemon=True,
        ).start()

    uvicorn.run("app.main:app", host=bind_host, port=port, log_level="info")


if __name__ == "__main__":
    main()
