"""Check access to both KRX daily endpoints without publishing credentials or rows."""
import os
import sys
import tempfile
from pathlib import Path
import collect


def check(key):
    if not key:
        print("KRX_TOKEN: MISSING")
        return 2
    if not key.isascii() or not key.isprintable() or ' ' in key:
        print("KRX_TOKEN: INVALID_FORMAT")
        return 2
    day = "20250102"  # Known session, independent of posting time and weekends.
    failed = False
    with tempfile.TemporaryDirectory() as temp:
        db = collect.init(Path(temp))
        try:
            for market in collect.MARKETS:
                try:
                    rows = collect.fetch(db, key, day, market)
                    status = collect.save(db, day, market, rows, day)
                    if status != 'OK':
                        status = 'EMPTY'
                except collect.Auth:
                    status = 'AUTH_OR_PERMISSION_DENIED'
                except collect.Stop as exc:
                    status = 'REQUEST_FAILED' if 'HTTP' in str(exc) else 'SERVICE_OR_NETWORK_ERROR'
                except (KeyError, ValueError, TypeError):
                    status = 'INVALID_DATA'
                except Exception:
                    status = 'UNEXPECTED_ERROR'
                print(f"{market}: {status}", flush=True)
                failed |= status != 'OK'
        finally:
            db.close()
    return int(failed)


if __name__ == '__main__':
    sys.exit(check(os.environ.get('KRX_TOKEN', '').strip()))
