#!/usr/bin/env python3
"""Upload a signed Android App Bundle (.aab) to Google Play via Service Account JSON (pure stdlib + openssl)."""
import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request


def get_access_token(sa_path: str) -> str:
    sa = json.load(open(sa_path))
    b64u = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode()
    now = int(time.time())
    hdr = b64u(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
    clm = b64u(json.dumps({
        "iss": sa["client_email"],
        "scope": "https://www.googleapis.com/auth/androidpublisher",
        "aud": sa["token_uri"],
        "iat": now,
        "exp": now + 3600,
    }).encode())
    msg = f"{hdr}.{clm}".encode()
    with tempfile.NamedTemporaryFile("w", delete=False) as kf:
        kf.write(sa["private_key"])
        kpath = kf.name
    try:
        sig = subprocess.check_output(["openssl", "dgst", "-sha256", "-sign", kpath], input=msg)
    finally:
        os.unlink(kpath)
    req = urllib.request.Request(
        sa["token_uri"],
        data=urllib.parse.urlencode({
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion": f"{hdr}.{clm}.{b64u(sig)}",
        }).encode(),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=30).read())["access_token"]


def api_json(url: str, token: str, method: str = "GET", payload=None):
    data = json.dumps(payload).encode() if payload is not None else (b"{}" if method == "POST" else None)
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Google Play service account JSON path")
    ap.add_argument("--aab", required=True, help="Signed release .aab path")
    ap.add_argument("--package", default="com.scsonic.ideogram")
    ap.add_argument("--track", default="internal", choices=["internal", "alpha", "beta", "production"])
    ap.add_argument("--notes", default="Initial arm64-v8a release: Ideogram 4.6 DMD2 2-Step on-device with Hybrid NPU+GPU+CPU, OpenCL, Vulkan 1.3 W4A8, TAEF2 Tiny VAE & live runtime estimator.")
    args = ap.parse_args()

    token = get_access_token(args.json)
    base = f"https://androidpublisher.googleapis.com/androidpublisher/v3/applications/{args.package}"

    edit = api_json(f"{base}/edits", token, method="POST", payload={})
    edit_id = edit["id"]
    print(f"[Play] Created edit {edit_id} for {args.package}", flush=True)

    aab_bytes = open(args.aab, "rb").read()
    up_url = f"https://androidpublisher.googleapis.com/upload/androidpublisher/v3/applications/{args.package}/edits/{edit_id}/bundles?uploadType=media"
    up_req = urllib.request.Request(
        up_url,
        data=aab_bytes,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/octet-stream",
            "Content-Length": str(len(aab_bytes)),
        },
    )
    try:
        bundle = json.loads(urllib.request.urlopen(up_req, timeout=180).read())
    except urllib.error.HTTPError as e:
        print(f"[Play] Bundle upload failed HTTP {e.code}: {e.read().decode('utf-8', 'ignore')}", file=sys.stderr)
        sys.exit(1)

    vcode = bundle["versionCode"]
    print(f"[Play] Uploaded bundle! versionCode={vcode}, sha256={bundle.get('sha256')}", flush=True)

    def set_track(status: str):
        body = {
            "track": args.track,
            "releases": [{
                "name": f"v{vcode} (arm64-v8a)",
                "versionCodes": [str(vcode)],
                "status": status,
                "releaseNotes": [{"language": "en-US", "text": args.notes}],
            }],
        }
        return api_json(f"{base}/edits/{edit_id}/tracks/{args.track}", token, method="PUT", payload=body)

    final_status = "completed"
    try:
        set_track("completed")
        api_json(f"{base}/edits/{edit_id}:commit", token, method="POST", payload={})
    except urllib.error.HTTPError as e:
        err_text = e.read().decode("utf-8", "ignore")
        if "draft" in err_text.lower():
            print("[Play] App is still in draft state on Play Console; switching release status to 'draft'...", flush=True)
            final_status = "draft"
            set_track("draft")
            api_json(f"{base}/edits/{edit_id}:commit", token, method="POST", payload={})
        else:
            print(f"[Play] Track/commit failed HTTP {e.code}: {err_text}", file=sys.stderr)
            sys.exit(2)

    print(f"[Play] SUCCESS! Committed versionCode={vcode} to track='{args.track}' (status='{final_status}')!")


if __name__ == "__main__":
    main()
