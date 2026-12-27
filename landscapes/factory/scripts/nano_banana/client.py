"""Small standard-library Gemini client. Only the image operation is billable."""
import base64
import binascii
import getpass
import http.client
import json
import os
import re
import subprocess
import sys

MODEL = "gemini-nano-banana-3"
REVISION = "2026-05-20"
HOST = "generativelanguage.googleapis.com"
SERVICE = "asset-library.gemini"
SECURITY = "/usr/bin/security"
PNG = b"\x89PNG\r\n\x1a\n"


class SetupError(RuntimeError):
    pass


class KeyRejected(SetupError):
    pass


def rejection(response):
    # Google error messages and metadata can contain request data. Only print
    # reasons from this local list, never the raw response or any key fragment.
    reasons = {
        "API_KEY_INVALID": "Copy the complete active key from Google AI Studio.",
        "API_KEY_EXPIRED": "Select an active key in Google AI Studio.",
        "API_KEY_NOT_FOUND": "Check which key you copied in Google AI Studio.",
        "ACCESS_TOKEN_TYPE_UNSUPPORTED": "Check for an incomplete key or a credential for another service.",
        "CREDENTIALS_MISSING": "Google did not recognize the credential. Check the key and project.",
        "API_KEY_SERVICE_BLOCKED": "Check that this key permits the Gemini API.",
        "API_KEY_HTTP_REFERRER_BLOCKED": "This project needs a key usable by a local script.",
        "API_KEY_IP_ADDRESS_BLOCKED": "Check the network restrictions on this key.",
        "SERVICE_DISABLED": "Check whether the Gemini API is enabled for this project.",
        "BILLING_DISABLED": "Check billing for this project."
    }
    hint = {400:"Check the key or request format.",
            401:"Authentication failed. Copy the full Gemini API key from Google AI Studio.",
            402:"Check the key's project at https://aistudio.google.com/billing. Prepay requires a positive balance even with eligible developer credits.",
            403:"Check API restrictions and project access.",
            404:"Check model availability for the project.",
            429:"Check quota and billing."}.get(response.status,"Check provider status.")
    reason = None
    try:
        details = json.loads(response.read(65536))["error"].get("details", [])
        reason = next((d["reason"] for d in details if isinstance(d, dict)
                       and isinstance(d.get("reason"), str) and d["reason"] in reasons), None)
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    if reason:
        hint = f"{reason}. {reasons[reason]}"
    exc = KeyRejected if response.status == 401 or reason in (
        "API_KEY_INVALID", "API_KEY_EXPIRED", "API_KEY_NOT_FOUND") else SetupError
    return exc(f"Gemini returned HTTP {response.status}. {hint}")


def validate(key):
    if not re.fullmatch(r"[a-zA-Z0-9._~-]{20,512}", key):
        raise KeyRejected("Invalid key format. Paste just the Gemini API key.")
    return key


def keychain():
    if sys.platform != "darwin":
        return ""
    result = subprocess.run([SECURITY, "find-generic-password", "-s", SERVICE,
                             "-a", getpass.getuser(), "-w"], capture_output=True)
    if result.returncode == 44:
        return ""
    if result.returncode:
        raise SetupError("Cannot read the asset library key from macOS Keychain.")
    return validate(result.stdout.decode().strip())


def credential():
    key = os.getenv("GEMINI_API_KEY") or keychain() or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise SetupError("No Gemini key configured. Run Set Up Nano Banana.command or set GEMINI_API_KEY.")
    return validate(key)


def save(key):
    # The key never appears in the process argument list or a file. Constrain
    # every interpolated token before sending one command to security's stdin.
    user = getpass.getuser()
    if sys.platform != "darwin" or not re.fullmatch(r"[a-zA-Z0-9._-]+", user):
        raise SetupError("Use GEMINI_API_KEY on this system.")
    command = f"add-generic-password -U -a {user} -s {SERVICE} -w {validate(key)}\n"
    result = subprocess.run([SECURITY, "-i"], input=command.encode(), capture_output=True)
    if result.returncode or keychain() != key:
        raise SetupError("Keychain did not confirm the save. Check access and try again.")


def request(key, body=None):
    # Fixed TLS host, no redirects and no retry of a potentially billable job.
    conn = http.client.HTTPSConnection(HOST, timeout=300 if body else 20)
    headers = {"x-goog-api-key": validate(key)}
    try:
        if body is None:
            conn.request("GET", "/v1beta/models/" + MODEL, headers=headers)
        else:
            headers.update({"Api-Revision": REVISION, "Content-Type": "application/json"})
            conn.request("POST", "/v1beta/interactions", json.dumps(body).encode(), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise rejection(response)
        return json.loads(response.read())
    except (OSError, http.client.HTTPException, ValueError):
        raise SetupError("Gemini connection failed or returned invalid data. No automatic retry.") from None
    finally:
        conn.close()


def check(key):
    data = request(key)
    if data.get("name") != "models/" + MODEL:
        raise SetupError("Google did not confirm the requested model.")


def image(key, prompt, source=None, *, transparent=False, size=None):
    parts = []
    if source is not None:
        parts.append({"type":"image", "mime_type":"image/png",
                      "data":base64.b64encode(source).decode()})
    parts.append({"type":"text", "text":prompt})
    fmt = {"type":"image", "mime_type":"image/png"}
    if transparent:
        fmt["background"] = "transparent"
    if size:
        fmt.update(image_size=size, aspect_ratio="1:1")
    reply = request(key, {"model":MODEL, "input":parts, "store":False, "response_format":fmt})
    outputs = [c for step in reply.get("steps", []) if step.get("type") == "model_output"
               for c in step.get("content", []) if c.get("type") == "image"]
    if len(outputs) != 1 or reply.get("status", "completed") != "completed":
        raise SetupError("Expected one completed image. Review the request before resubmitting.")
    try:
        raw = base64.b64decode(outputs[0]["data"], validate=True)
    except (KeyError, binascii.Error, TypeError, ValueError):
        raise SetupError("Invalid Gemini image payload.") from None
    if not raw.startswith(PNG) or raw[12:16] != b"IHDR" or raw[-8:-4] != b"IEND":
        raise SetupError("Expected a complete PNG.")
    if transparent and raw[25] != 6:
        raise SetupError("Expected an RGBA PNG.")
    return raw, reply.get("id")


def main():
    if sys.argv[1:] == ["setup"]:
        if not sys.stdin.isatty():
            raise SetupError("Open the setup shortcut directly in Terminal.")
        print("Nano Banana 3 · Asset library\nGet a Gemini key at https://aistudio.google.com/apikey")
        print("This verifies model access with Google before saving to macOS Keychain.")
        print("Use Copy key in AI Studio. Paste the key alone, without quotes or a variable name.")
        while True:
            key = getpass.getpass("Paste key (hidden). Press Return with no key to cancel: ").strip()
            if not key:
                raise SystemExit("Cancelled. Keychain unchanged.")
            try:
                check(key)
                break
            except KeyRejected as exc:
                print(exc)
                print("Nothing saved. You can try another key here.")
        save(key)
        print("Saved in Keychain as " + SERVICE + ".")
        if os.getenv("GEMINI_API_KEY"):
            print("GEMINI_API_KEY overrides Keychain in this shell.")
    elif sys.argv[1:] == ["check"]:
        check(credential())
    else:
        raise SetupError("Choose setup or check.")
    print("Google confirmed Nano Banana 3 model metadata. No image requested. Generation remains untested.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        sys.exit("Cancelled.")
    except SetupError as exc:
        sys.exit(str(exc))
