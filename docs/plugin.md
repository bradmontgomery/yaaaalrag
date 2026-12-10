# Claude Code Plugin

The plugin starts the yaaaalrag MCP server for you, and adds a skill that teaches Claude when and how to search your
notes.

## Install

1. Install yaaaalrag and index your notes, following the [quick start](../README.md#quick-start). The plugin uses this
   installation, including its extras and `~/.yaaaalrag/config.ini`.
2. In Claude Code, run:

   ```
   /plugin marketplace add bradmontgomery/yaaaalrag
   /plugin install yaaaalrag@yaaaalrag
   ```

3. Start a new session and ask about something in your notes.

Run `yaaaalrag ingest` again when your notes change. You don't need to restart Claude Code afterwards.

## What Claude can do

The skill lets Claude use the read-only `search_notes` tool. If the server isn't connected, it may run
`yaaaalrag search` instead. It doesn't grant access to any other command.

Matching excerpts become part of your conversation, so they're sent to Anthropic like anything else you share with
Claude. Only index what you're comfortable with Claude seeing.

## Troubleshooting

**The `search_notes` tool doesn't appear.** Run `/mcp` to see the server's state. If it failed to start, check that
`yaaaalrag status` works in the terminal you start Claude Code from. If that says "command not found", run
`uv tool update-shell` and open a new terminal.

**Searches return an error.** The message says what to do, and is usually a reminder to run `yaaaalrag ingest`. There's
more detail in `~/.yaaaalrag/yaaaalrag.log`.

**Results are poor.** See [choosing an embedder](../README.md#choosing-an-embedder).

## Working on the plugin

From a clone of the repository:

```bash
uv tool install --editable .
claude --plugin-dir .
```
