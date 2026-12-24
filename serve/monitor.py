"""Read-only uptime probe: no photos, scan identifiers, credentials or response bodies logged."""
import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request


def check(base_url, timeout=10):
    parsed = urllib.parse.urlsplit(base_url)
    if (parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment or parsed.path not in ('', '/')):
        raise ValueError('Use a bare HTTP(S) origin without credentials, path, query or fragment.')
    results = {}
    for name, path in [('website', '/'), ('process', '/live'), ('inference', '/health')]:
        started = time.monotonic()
        try:
            # Only an operator-supplied HTTP(S) origin is accepted above.
            with urllib.request.urlopen(base_url.rstrip('/') + path, timeout=timeout) as response:  # nosec B310
                code = response.status
                healthy = code == 200
                if name != 'website':
                    healthy = healthy and json.loads(response.read(4096)).get('status') == 'ok'
        except urllib.error.HTTPError as error:
            code, healthy = error.code, False
        except (OSError, ValueError):
            code, healthy = 0, False
        results[name] = {'ok': healthy, 'http_status': code,
                         'milliseconds': round((time.monotonic() - started) * 1000)}
    return {'ok': all(item['ok'] for item in results.values()), 'checks': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--timeout', type=float, default=10)
    args = parser.parse_args()
    if not 0 < args.timeout <= 60:
        parser.error('timeout must be between 0 and 60 seconds')
    try:
        report = check(args.base_url, args.timeout)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report))
    raise SystemExit(0 if report['ok'] else 1)


if __name__ == '__main__':
    main()
