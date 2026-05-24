"""List the models currently loaded by an LM Studio Server.

Usage:
    LLM_BASE_URL=http://<LM_STUDIO_HOST>:<PORT>/v1 python scripts/list_lmstudio_models.py
or:
    python scripts/list_lmstudio_models.py --base_url http://<LM_STUDIO_HOST>:<PORT>/v1
"""
import os
import sys
import json
import argparse
import urllib.request
import urllib.error


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default=os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL", ""))
    ap.add_argument("--api_key", default=os.environ.get("LLM_API_KEY", "lm-studio"))
    args = ap.parse_args()

    if not args.base_url:
        print(
            "ERROR: please pass --base_url or set LLM_BASE_URL, "
            "e.g. http://<LM_STUDIO_HOST>:<PORT>/v1",
            file=sys.stderr,
        )
        sys.exit(2)

    base = args.base_url.rstrip("/")
    if not base.endswith("/v1"):
        base = base + "/v1"
    url = base + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {args.api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        print(f"ERROR: cannot reach {url} -> {e}", file=sys.stderr)
        sys.exit(3)
    except Exception as e:
        print(f"ERROR: request failed -> {e}", file=sys.stderr)
        sys.exit(3)

    models = payload.get("data") or payload.get("models") or []
    if not models:
        print("(LM Studio has no model loaded) Raw response:")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        sys.exit(1)

    print(f"LM Studio @ {base} -- {len(models)} model(s) available:")
    for i, m in enumerate(models):
        mid = m.get("id") or m.get("model") or str(m)
        owned = m.get("owned_by", "")
        print(f"  [{i}] {mid}" + (f"   ({owned})" if owned else ""))


if __name__ == "__main__":
    main()
