# Security Policy

## Reporting a vulnerability

Please **don't open a public issue**. Use
[private vulnerability reporting](https://github.com/bradmontgomery/yaaaalrag/security/advisories/new) instead, and
include steps to reproduce the problem if you can. This is a volunteer project, but you should hear back within a week.

Only the latest release receives security fixes.

## What to expect from yaaaalrag

**Your documents stay on your computer**, except where you configure otherwise. The README lists everything that uses
the network.

**The index contains your documents' text, unencrypted.** Anyone who can read `~/.yaaaalrag/` can read what you've
indexed. The folder is private to your user account, but a database elsewhere is as private as you make it.

**Search results go to whoever asked.** An AI assistant receives the excerpts that match its searches, and passes them
to its model provider. Don't index anything you wouldn't want it to see.

**Indexed documents are untrusted input to your assistant.** A document can contain text written to manipulate an AI
("prompt injection"). yaaaalrag returns text as it is and can't detect this. Be careful about indexing content written
by strangers, such as saved web pages, for an assistant that can also take actions.

**Parsing untrusted files carries some risk.** PDF, Office and other formats are read by third-party libraries.
yaaaalrag limits file sizes and blocks known XML attacks on spreadsheets, but doesn't sandbox the parsers.

**Anyone who can edit `config.ini` controls what's indexed** and where text is sent.
