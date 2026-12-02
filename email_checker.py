"""
Email reading and classification helpers
----------------------------------------
Connects to a mailbox over IMAP (read-only), reads the latest emails,
extracts sender / subject / text, checks whether the sender is verified
(DMARC / DKIM results added by the mail provider) and prepares the text
for the email LSTM model.

Nothing is moved, deleted or marked as read.
"""
import email
import imaplib
import os
import re
import subprocess
import sys
from email.header import decode_header, make_header
from email.utils import parseaddr, parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser

PROVIDERS = {
    "Gmail": "imap.gmail.com",
    "Yahoo Mail": "imap.mail.yahoo.com",
    "Zoho Mail": "imap.zoho.in",
    "Other (type server)": "",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRUSTED_PATH = os.path.join(BASE_DIR, "trusted_senders.txt")
SAMPLE_DIR = os.path.join(BASE_DIR, "data", "sample_emails")

SPAM_THRESHOLD = 0.5


# ---------------- text helpers ----------------
class _TextExtractor(HTMLParser):
    """Turns HTML into plain text, skipping <script> and <style>."""

    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "head"):
            self._skip += 1
        elif tag in ("br", "p", "div", "tr", "li"):
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "head") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html):
    parser = _TextExtractor()
    try:
        parser.feed(html)
        return unescape(" ".join(parser.parts))
    except Exception:
        return re.sub(r"<[^>]+>", " ", html)


def _decode(value):
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return str(value)


def get_body(msg):
    """Return the plain-text body (falls back to HTML converted to text)."""
    plain, html = [], []
    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.get_content_maintype() == "multipart":
            continue
        if "attachment" in str(part.get("Content-Disposition", "")).lower():
            continue
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        try:
            payload = part.get_payload(decode=True) or b""
            text = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        except Exception:
            continue
        (plain if ctype == "text/plain" else html).append(text)
    if plain:
        return "\n".join(plain)
    return html_to_text("\n".join(html))


def clean_for_model(subject, body):
    """Prepare text the same way as the training data: subject + start of body,
    punctuation replaced by spaces (so links become words), lower case."""
    text = f"{subject} . {body[:1500]}"
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


# ---------------- sender verification ----------------
def check_sender(msg, from_domain):
    """Read the Authentication-Results header added by the mail provider.
    Returns (verified: bool, detail: str)."""
    results = " ".join(str(h) for h in (msg.get_all("Authentication-Results") or []))
    low = results.lower()
    dmarc = re.search(r"dmarc=(\w+)", low)
    dkim_domains = re.findall(r"dkim=pass[^;]*?header\.(?:i|d)=@?([\w.-]+)", low)
    if dmarc and dmarc.group(1) == "pass":
        return True, f"verified ({from_domain})"
    for d in dkim_domains:
        if from_domain and (from_domain == d or from_domain.endswith("." + d) or d.endswith("." + from_domain)):
            return True, f"verified ({from_domain})"
    if not results:
        return False, "no verification info"
    return False, "not verified"


# ---------------- parsing ----------------
def parse_message(raw_bytes, uid=""):
    msg = email.message_from_bytes(raw_bytes)
    name, addr = parseaddr(_decode(msg.get("From")))
    addr = addr.lower()
    domain = addr.split("@")[-1] if "@" in addr else ""
    subject = _decode(msg.get("Subject")) or "(no subject)"
    try:
        date = parsedate_to_datetime(msg.get("Date"))
    except Exception:
        date = None
    body = re.sub(r"\s+", " ", get_body(msg)).strip()
    verified, verify_detail = check_sender(msg, domain)
    return {
        "uid": str(uid), "from_name": name or addr, "from_addr": addr, "from_domain": domain,
        "subject": subject, "date": date, "body": body,
        "verified": verified, "verify_detail": verify_detail,
        "model_text": clean_for_model(subject, body),
    }


def fetch_emails(address, app_password, host, count=20, folder="INBOX"):
    """Log in, read the latest `count` emails (read-only) and log out."""
    conn = imaplib.IMAP4_SSL(host, 993, timeout=30)
    try:
        conn.login(address, app_password)
        status, _ = conn.select(folder, readonly=True)
        if status != "OK":
            raise RuntimeError(f"Could not open folder {folder}")
        status, data = conn.uid("search", None, "ALL")
        uids = data[0].split()[-count:] if data and data[0] else []
        emails = []
        for uid in reversed(uids):  # newest first
            status, msg_data = conn.uid("fetch", uid, "(BODY.PEEK[])")  # PEEK = don't mark as read
            if status != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
                continue
            emails.append(parse_message(msg_data[0][1], uid.decode()))
        return emails
    finally:
        try:
            conn.logout()
        except Exception:
            pass


def load_sample_emails():
    """Offline demo: read .eml files from data/sample_emails."""
    emails = []
    if not os.path.isdir(SAMPLE_DIR):
        return emails
    for i, name in enumerate(sorted(os.listdir(SAMPLE_DIR))):
        if name.endswith(".eml"):
            with open(os.path.join(SAMPLE_DIR, name), "rb") as f:
                emails.append(parse_message(f.read(), f"sample-{i}"))
    return emails


def friendly_error(exc):
    text = str(exc)
    if isinstance(exc, imaplib.IMAP4.error) or "AUTHENTICATIONFAILED" in text.upper() or "invalid credentials" in text.lower():
        return ("Login failed. Check the email address and use an **App Password** "
                "(not your normal password). See 'How to get a Gmail App Password' above.")
    if "getaddrinfo" in text or "Name or service not known" in text or "nodename" in text:
        return "Could not reach the mail server. Check the server name and your internet connection."
    if "timed out" in text.lower():
        return "The mail server did not respond in time. Check your internet connection and try again."
    return f"Something went wrong while reading email: {text}"


# ---------------- decisions ----------------
def load_trusted():
    if not os.path.exists(TRUSTED_PATH):
        return set()
    with open(TRUSTED_PATH) as f:
        return {line.strip().lower() for line in f if line.strip()}


def save_trusted(trusted):
    with open(TRUSTED_PATH, "w") as f:
        f.write("\n".join(sorted(trusted)))


def decide(prob, mail, trusted):
    """Combine the model's spam probability with sender information."""
    if mail["from_addr"] in trusted or (mail["from_domain"] and mail["from_domain"] in trusted):
        return "SAFE", "trusted sender"
    if prob <= SPAM_THRESHOLD:
        return "SAFE", "model"
    if mail["verified"]:
        return "CHECK", "spam-like text, but sender is verified"
    return "SPAM", "model + sender not verified"


def notify(title, message):
    """Show a desktop notification (macOS). Does nothing on other systems."""
    if sys.platform != "darwin":
        return
    safe = lambda s: s.replace("\\", "").replace('"', "'")[:180]
    try:
        subprocess.run(["osascript", "-e",
                        f'display notification "{safe(message)}" with title "{safe(title)}"'],
                       timeout=5, check=False)
    except Exception:
        pass
