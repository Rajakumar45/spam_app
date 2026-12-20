"""
"Check My Email" tab of the Streamlit app.
Reads the latest emails (read-only), classifies them with the email LSTM model,
and can keep checking every minute and notify about new emails.
"""
import json
import os
import re
import time

import pandas as pd
import streamlit as st

import email_checker as ec

ICON = {"SAFE": "✅", "CHECK": "⚠️", "SPAM": "🚫"}
LABEL = {"SAFE": "SAFE", "CHECK": "CHECK", "SPAM": "SPAM"}
POLL_SECONDS = 60

# On Streamlit Community Cloud the app runs from /mount/src. A public website must not
# ask visitors for their email passwords, so the live version only shows the sample emails.
PUBLIC_DEMO = (os.path.dirname(os.path.abspath(__file__)).startswith("/mount/src")
               or os.environ.get("PUBLIC_DEMO", "").lower() in ("1", "true", "yes"))


def _get_trusted():
    if PUBLIC_DEMO:  # keep each visitor's list separate on the public website
        return set(st.session_state.setdefault("mail_trusted", set()))
    return ec.load_trusted()


def _set_trusted(trusted):
    if PUBLIC_DEMO:
        st.session_state["mail_trusted"] = set(trusted)
    else:
        ec.save_trusted(trusted)


def _md_escape(text):
    """Stop email text from being treated as markdown in labels."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|~$])", r"\\\1", text)


def _secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


def _classify(model, predict, mails):
    if not mails:
        return mails
    probs = predict(model, [m["model_text"] for m in mails])
    trusted = _get_trusted()
    for m, p in zip(mails, probs):
        m["prob"] = float(p)
        m["result"], m["reason"] = ec.decide(float(p), m, trusted)
    return mails


def _redecide(mails):
    trusted = _get_trusted()
    for m in mails:
        m["result"], m["reason"] = ec.decide(m["prob"], m, trusted)


def _gmail_help():
    with st.expander("🔑 How to get a Gmail App Password (one-time setup)"):
        st.markdown("""
Gmail does not allow apps to use your normal password. You need a 16-character **App Password**:

1. Open **myaccount.google.com → Security** and turn on **2-Step Verification** (if it is not already on).
2. Open **myaccount.google.com/apppasswords**.
3. Type a name such as `Spam Detector` and click **Create**.
4. Copy the 16-letter password shown (spaces don't matter) and paste it in the **App password** box here.

The password is only kept while this page is open. It is never saved or sent anywhere except to Gmail.
You can delete the App Password at any time from the same page.

**Yahoo Mail:** Account Info → Account Security → Generate app password.
""")


def render_email_tab(load_email_model, predict, model_path, metrics_path):
    ss = st.session_state
    ss.setdefault("mail_results", [])
    ss.setdefault("mail_seen", set())
    ss.setdefault("mail_last_poll", 0.0)
    ss.setdefault("mail_source", None)

    st.write("Reads your latest emails **(read-only: nothing is moved, deleted or marked as read)** "
             "and tells you which ones look like spam.")

    if PUBLIC_DEMO:
        st.info("**Online demo:** this public version uses 8 built-in sample emails. To check your own "
                "inbox, run the app on your own computer (see the GitHub README). Your email password "
                "then stays on your computer.")
        source = "Sample emails (offline demo)"
    else:
        source = st.radio("Emails to check", ["My email account", "Sample emails (offline demo)"],
                          horizontal=True, key="mail_source_choice")

    creds = None
    if source == "My email account":
        c1, c2 = st.columns(2)
        provider = c1.selectbox("Email provider", list(ec.PROVIDERS), key="mail_provider")
        host = ec.PROVIDERS[provider]
        if not host:
            host = c2.text_input("IMAP server", placeholder="imap.example.com", key="mail_host")
        address = c1.text_input("Email address", value=_secret("EMAIL_ADDRESS"), key="mail_address",
                                placeholder="yourname@gmail.com")
        password = c2.text_input("App password", value=_secret("EMAIL_APP_PASSWORD"), type="password",
                                 key="mail_password", help="A 16-character App Password, not your normal password.")
        count = st.slider("How many recent emails to check", 5, 50, 20, key="mail_count")
        _gmail_help()
        if address and password and host:
            creds = (address.strip(), password.replace(" ", ""), host.strip(), count)

    b1, b2 = st.columns([1, 2])
    check = b1.button("Check emails", type="primary", width="stretch", key="mail_check")
    auto = False
    if source == "My email account":
        auto = b2.toggle(f"🔔 Keep checking for new emails every minute", key="mail_auto",
                         help="Leave this page open. New emails pop up here and, on a Mac, as a desktop notification.")

    # ----- load the email model (trains on first use) -----
    if check or auto or ss.mail_results:
        if not os.path.exists(model_path):
            with st.spinner("First time only: training the email model on 30,422 emails (about 3-5 minutes)..."):
                model = load_email_model()
        else:
            model = load_email_model()
    else:
        model = None

    if check:
        if source == "My email account" and not creds:
            st.warning("Please enter your email address and App password first.")
        else:
            try:
                with st.spinner("Reading your emails..."):
                    mails = ec.load_sample_emails() if source != "My email account" else ec.fetch_emails(*creds)
                    ss.mail_results = _classify(model, predict, mails)
                    ss.mail_seen = {m["uid"] for m in mails}
                    ss.mail_last_poll = time.time()
                    ss.mail_source = source
            except Exception as e:
                st.error(ec.friendly_error(e))

    if auto and not creds:
        st.warning("Enter your email address and App password to turn on automatic checking.")

    def results_area():
        # automatic checking for new emails
        if auto and creds and model is not None and time.time() - ss.mail_last_poll >= POLL_SECONDS - 5:
            try:
                latest = ec.fetch_emails(creds[0], creds[1], creds[2], count=10)
                new = [m for m in latest if m["uid"] not in ss.mail_seen]
                first_poll = not ss.mail_seen
                ss.mail_last_poll = time.time()
                if new:
                    new = _classify(model, predict, new)
                    ss.mail_seen |= {m["uid"] for m in new}
                    ss.mail_results = new + [m for m in ss.mail_results if m["uid"] not in {n["uid"] for n in new}]
                    ss.mail_source = "My email account"
                    if not first_poll:
                        for m in new:
                            msg = f"{ICON[m['result']]} {m['result']}: {m['subject'][:60]}"
                            st.toast(f"New email: {msg}")
                            ec.notify(f"New email – {m['result']}", f"{m['from_name']}: {m['subject']}")
            except Exception as e:
                st.error(ec.friendly_error(e))
            st.caption(f"Last checked at {time.strftime('%H:%M:%S')}. Checking again in about a minute.")

        mails = ss.mail_results
        if not mails:
            st.info("Click **Check emails** to see results.")
            return
        _redecide(mails)

        if ss.mail_source != "My email account":
            st.caption("Showing the 8 built-in sample emails (offline demo).")
        counts = {k: sum(m["result"] == k for m in mails) for k in ICON}
        c = st.columns(4)
        c[0].metric("Emails checked", len(mails))
        c[1].metric("✅ Safe", counts["SAFE"])
        c[2].metric("⚠️ Check", counts["CHECK"])
        c[3].metric("🚫 Spam", counts["SPAM"])

        table = pd.DataFrame([{
            "Result": f"{ICON[m['result']]} {m['result']}",
            "Spam %": round(m["prob"] * 100, 1),
            "From": m["from_name"],
            "Subject": m["subject"],
            "Received": m["date"].strftime("%d %b %H:%M") if m["date"] else "",
            "Sender": m["verify_detail"],
        } for m in mails])
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"Spam %": st.column_config.ProgressColumn(
                         "Spam %", min_value=0, max_value=100, format="%.1f%%")})

        st.markdown("**Details** (spam and check emails first)")
        order = {"SPAM": 0, "CHECK": 1, "SAFE": 2}
        trusted = _get_trusted()
        for i, m in enumerate(sorted(mails, key=lambda x: order[x["result"]])):
            title = f"{ICON[m['result']]} {m['result']} · {m['subject'][:70]} — {m['from_name'][:40]}"
            with st.expander(_md_escape(title)):
                st.text(f"From:    {m['from_name']} <{m['from_addr']}>")
                st.text(f"Sender:  {m['verify_detail']}")
                st.text(f"Model:   {m['prob'] * 100:.1f}% spam probability  ->  {m['reason']}")
                st.text(m["body"][:500] + ("..." if len(m["body"]) > 500 else ""))
                if m["result"] == "SPAM":
                    st.caption("Do not click links, reply, or share OTPs, passwords or bank details.")
                if m["from_addr"] and m["from_addr"] not in trusted:
                    if st.button(f"Trust this sender ({m['from_addr']})", key=f"trust_{i}_{m['uid']}"):
                        _set_trusted(trusted | {m["from_addr"]})
                        st.rerun()
                elif m["from_addr"] in trusted:
                    if st.button("Remove from trusted senders", key=f"untrust_{i}_{m['uid']}"):
                        _set_trusted(trusted - {m["from_addr"]})
                        st.rerun()

    st.fragment(run_every=POLL_SECONDS if (auto and creds) else None)(results_area)()

    with st.expander("ℹ️ How the email check works"):
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                em = json.load(f)
            st.markdown(
                f"- A second LSTM model trained on the **Enron-Spam** dataset ({em['total']:,} emails: "
                f"{em['spam_count']:,} spam, {em['ham_count']:,} normal). Test accuracy **{em['accuracy'] * 100:.2f}%**, "
                f"precision {em['precision'] * 100:.1f}%, recall {em['recall'] * 100:.1f}%.")
        st.markdown("""
- The model reads the subject and the first part of each email.
- The app also reads the **sender verification** result that your mail provider adds to each email (DMARC / DKIM).
  It shows whether the email really came from the domain it claims, e.g. `amazon.in`.
- **🚫 SPAM:** the model says spam **and** the sender is not verified.
- **⚠️ CHECK:** the text looks spam-like, but the sender is verified. Usually a promotion or automated notification;
  look at the sender domain and decide. Click *Trust this sender* to always mark it safe.
- **✅ SAFE:** the model says it is a normal email, or you trust the sender.
- **Limitation:** the training emails are from 1999–2005, so modern automated emails (OTPs, order updates,
  social media notifications) often look spam-like to the model. That is why sender verification and trusted senders are used.
""")
