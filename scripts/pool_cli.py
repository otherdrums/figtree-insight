#!/usr/bin/env python3
"""Pool CLI: exchange insight/failure bundles between harness sites.

export  --store <dir> --out <mailbox/bundle> --site <name>
import  --store <dir> --bundle <dir>
sync    --store <dir> --mailbox <dir> --site <name> [--push]
status  --store <dir>
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rudder.core.pool import export_bundle, import_bundle, pool_status, sync_mailbox
from rudder.core.store import InsightStore


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("export")
    ex.add_argument("--store", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--site", required=True)
    ex.add_argument("--label", default="")

    im = sub.add_parser("import")
    im.add_argument("--store", required=True)
    im.add_argument("--bundle", required=True)

    sy = sub.add_parser("sync")
    sy.add_argument("--store", required=True)
    sy.add_argument("--mailbox", required=True)
    sy.add_argument("--site", required=True)
    sy.add_argument("--push", action="store_true")

    st = sub.add_parser("status")
    st.add_argument("--store", required=True)

    args = ap.parse_args()
    store = InsightStore(args.store)

    if args.cmd == "export":
        out, h = export_bundle(store, args.out, site_id=args.site, label=args.label)
        print(f"exported {out} hash={h}")
    elif args.cmd == "import":
        print(import_bundle(store, args.bundle))
    elif args.cmd == "sync":
        print(sync_mailbox(store, args.mailbox, site_id=args.site, push=args.push))
    elif args.cmd == "status":
        print(pool_status(store))


if __name__ == "__main__":
    main()
