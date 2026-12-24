"""Start the local application directly with Python; never starts training."""
import argparse
import os
from pathlib import Path
import socket
import sys


def main():
    parser = argparse.ArgumentParser(description='Start the local CV visualization server.')
    parser.add_argument('port', nargs='?', type=int, default=8000)
    parser.add_argument('--check', action='store_true', help='Check application imports without starting a server.')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('port must be between 1 and 65535')

    root = Path(__file__).resolve().parent
    os.chdir(root)
    sys.path.insert(0, str(root))
    import uvicorn

    if args.check:
        from backend.app import app
        print(f'Application ready: {app.title}; Python {sys.version.split()[0]}')
        return 0

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(('127.0.0.1', args.port))
    except OSError:
        print(f'Port {args.port} is unavailable. Try: .\\start.cmd {args.port + 1 if args.port < 65535 else 8000}', file=sys.stderr)
        return 1

    print(f'CV Experiment Platform: http://127.0.0.1:{args.port}', flush=True)
    print('Press Ctrl+C to stop. This launcher does not start training.', flush=True)
    uvicorn.run('backend.app:app', host='127.0.0.1', port=args.port)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
