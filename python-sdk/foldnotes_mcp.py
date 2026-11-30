#!/usr/bin/env python3
# Copyright (c) 2026 Foldsoft Pty Ltd. Released under the MIT Licence — see LICENSE.
"""
FoldNotes MCP Server (Python 3.10+ with official MCP SDK)

A Model Context Protocol server that exposes FoldNotes CLI (`fn`) commands
as tools for AI models. Works with Claude Desktop, Claude Code, or any
MCP-compatible client.

Requires:
    Python 3.10+
    pip install mcp
    `fn` CLI installed (via FoldNotes app or manual symlink)

Usage:
    python3 foldnotes_mcp.py

Configure in Claude Desktop's claude_desktop_config.json:
    {
      "mcpServers": {
        "foldnotes": {
          "command": "/path/to/venv/bin/python3",
          "args": ["/path/to/python-sdk/foldnotes_mcp.py"]
        }
      }
    }
"""

__version__ = "2.7.0"

import json
import os
import subprocess
from typing import Any

from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# fn CLI wrapper
# ---------------------------------------------------------------------------

FN_PATHS = [
    "/usr/local/bin/fn",
    "/opt/homebrew/bin/fn",
]


def _find_fn() -> str:
    for path in FN_PATHS:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return "fn"


FN_BIN = _find_fn()

# Seconds before an `fn` invocation is abandoned. 60, not 30: the FIRST call
# in a session is far slower than the rest — the cold run resolves the iCloud
# container, opens the SwiftData cache and may create that day's daily note.
# Measured 2026-08-09: first call >30 s (timed out), second 12.6 s, then
# 0.06 s warm. 30 s failed only ever on that first call, and the retry always
# worked — which is a confusing way for a tool to behave.
FN_TIMEOUT = 60



def run_fn(args: list[str], collection: str | None = None) -> dict:
    """Run an fn CLI command and return parsed JSON or raw text."""
    cmd = [FN_BIN]
    cmd += args
    cmd += ["--quiet", "--json"]
    if collection:
        cmd += ["--collection", collection]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=FN_TIMEOUT)
    except FileNotFoundError:
        return {"error": f"fn CLI not found. Tried: {FN_BIN}"}
    except subprocess.TimeoutExpired:
        return {"error": f"fn command timed out after {FN_TIMEOUT} seconds"}

    output = result.stdout.strip()
    if result.returncode != 0:
        err = result.stderr.strip() or output or "Unknown error"
        return {"error": err}

    try:
        return json.loads(output)
    except json.JSONDecodeError:
        return {"text": output}


def run_fn_raw(args: list[str], collection: str | None = None) -> str:
    """Run fn without --json, return raw stdout."""
    cmd = [FN_BIN]
    cmd += args
    cmd += ["--quiet"]
    if collection:
        cmd += ["--collection", collection]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=FN_TIMEOUT)
    except FileNotFoundError:
        return f"Error: fn CLI not found at {FN_BIN}"
    except subprocess.TimeoutExpired:
        return "Error: command timed out"

    if result.returncode != 0:
        return result.stderr.strip() or result.stdout.strip() or "Unknown error"
    return result.stdout.strip()


def _task_selector(text: str | None, task_id: str | None) -> list[str] | None:
    """Build the CLI args that identify a single task.

    Prefers the exact paragraph UUID (`--id`, from `list_tasks`), which targets
    one task unambiguously even when several share the same wording. Falls back
    to a case-insensitive substring of the task text. A substring must match
    exactly one task or the CLI refuses the command (use task_id to disambiguate).
    Returns None when neither is supplied so the caller can surface an error.
    """
    if task_id:
        return ["--id", task_id]
    if text:
        return [text]
    return None


def _note_args(note: str | None) -> list[str]:
    """`--note` only when a note was named; `fn` then searches every note."""
    return ["--note", note] if note else []


# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------

mcp = FastMCP("FoldNotes")


# ---- Version ----

@mcp.tool()
def version() -> str:
    """Show the FoldNotes MCP server version and fn CLI version."""
    fn_version = run_fn_raw(["--version"])
    return json.dumps({
        "mcp_server": __version__,
        "fn_cli": fn_version,
        "fn_path": FN_BIN,
    }, indent=2)


# ---- Notes: List ----

@mcp.tool()
def list_notes(
    tag: str | None = None,
    property: str | None = None,
    sort: str | None = None,
    limit: int | None = None,
    favourites: bool = False,
    has_tasks: bool = False,
    has_overdue: bool = False,
    include_trashed: bool = False,
    archived: bool = False,
    include_archived: bool = False,
    include_subtags: bool = False,
    modified_after: str | None = None,
    modified_before: str | None = None,
    reverse: bool = False,
    collection: str | None = None,
) -> str:
    """List notes in the active FoldNotes collection with filtering and sorting.

    Args:
        tag: Filter by tag name (without #).
        property: Filter by property (key=value).
        sort: Sort by: modified, created, title.
        limit: Max notes to return.
        favourites: Only show favourited notes.
        has_tasks: Only show notes with active tasks.
        has_overdue: Only show notes with overdue tasks.
        include_trashed: Include trashed notes in results.
        archived: Show only archived notes.
        include_archived: Include archived notes alongside active ones (distinct from `archived`, which shows only archived).
        include_subtags: When filtering by tag, also match sub-tags (e.g. projects matches projects/marketing).
        modified_after: Only notes modified after this date (YYYY-MM-DD).
        modified_before: Only notes modified before this date (YYYY-MM-DD).
        reverse: Reverse sort order.
        collection: Collection name, UUID, or path (default: active).
    """
    args = ["list"]
    if tag:
        args += ["--tag", tag]
    if property:
        args += ["--property", property]
    if sort:
        args += ["--sort", sort]
    if limit:
        args += ["--limit", str(limit)]
    if favourites:
        args.append("--favourites")
    if has_tasks:
        args.append("--has-tasks")
    if has_overdue:
        args.append("--has-overdue")
    if include_trashed:
        args.append("--include-trashed")
    if archived:
        args.append("--archived")
    if include_archived:
        args.append("--include-archived")
    if include_subtags:
        args.append("--include-subtags")
    if modified_after:
        args += ["--modified-after", modified_after]
    if modified_before:
        args += ["--modified-before", modified_before]
    if reverse:
        args.append("--reverse")
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Notes: Show ----

@mcp.tool()
def show_note(
    note: str | None = None,
    id: str | None = None,
    body: bool = True,
    properties: bool = False,
    tasks: bool = False,
    backlinks: bool = False,
    collection: str | None = None,
) -> str:
    """Read a note's content and metadata. Resolves by title, UUID, or filename.

    Args:
        note: Note title, UUID, or filename.
        id: Note UUID (exact lookup; alternative to the fuzzy note/title).
        body: Include full body text (default: true).
        properties: Show only front matter / properties.
        tasks: Show tasks in the note.
        backlinks: Show notes that link to this one.
        collection: Collection name, UUID, or path.
    """
    args = ["show"]
    if id:
        args += ["--id", id]
    elif note:
        args.append(note)
    if properties:
        args.append("--properties")
    elif tasks:
        args.append("--tasks")
    elif backlinks:
        args.append("--backlinks")
    elif body:
        args.append("--body")
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Notes: Create ----

@mcp.tool()
def create_note(
    title: str,
    content: str | None = None,
    tags: list[str] | None = None,
    properties: list[str] | None = None,
    favourite: bool = False,
    collection: str | None = None,
) -> str:
    """Create a new note with optional content, tags, and properties.

    The title is the note's name and is locked, so the note is never renamed
    to follow its first heading.

    Args:
        title: Note title (becomes the filename).
        content: Note body content (markdown).
        tags: Tags to add (without #).
        properties: User properties as key=value strings.
        favourite: Mark the new note as a favourite.
        collection: Collection name, UUID, or path.
    """
    args = ["create", title]
    if favourite:
        args.append("--favourite")
    if content:
        args += ["--content", content]
    for t in tags or []:
        args += ["--tag", t]
    for p in properties or []:
        args += ["--property", p]
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Notes: Edit ----

@mcp.tool()
def edit_note(
    note: str,
    append: str | None = None,
    prepend_after_heading: str | None = None,
    content: str | None = None,
    set_property: list[str] | None = None,
    remove_property: list[str] | None = None,
    favourite: bool = False,
    unfavourite: bool = False,
    archive: bool = False,
    unarchive: bool = False,
    force: bool = False,
    collection: str | None = None,
) -> str:
    """Modify a note's content or properties. Property values are validated
    against the schema (name casing, type, select options) unless force=True.

    Args:
        note: Note title, UUID, or filename.
        append: Text to append to the end of the note.
        prepend_after_heading: Text to insert after the first heading.
        content: Replace entire body with this content.
        set_property: Properties to set as key=value strings. Validated against schema.
        remove_property: Properties to remove by key name.
        favourite: Mark as favourite.
        unfavourite: Remove favourite.
        archive: Archive the note.
        unarchive: Unarchive the note.
        force: Bypass property schema validation.
        collection: Collection name, UUID, or path.
    """
    args = ["edit", note]
    if append:
        args += ["--append", append]
    if prepend_after_heading:
        args += ["--prepend-after-heading", prepend_after_heading]
    if content:
        args += ["--content", content]
    for p in set_property or []:
        args += ["--set-property", p]
    for p in remove_property or []:
        args += ["--remove-property", p]
    if favourite:
        args.append("--favourite")
    if unfavourite:
        args.append("--unfavourite")
    if archive:
        args.append("--archive")
    if unarchive:
        args.append("--unarchive")
    if force:
        args.append("--force")
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Notes: Delete ----

@mcp.tool()
def delete_note(
    note: str,
    collection: str | None = None,
) -> str:
    """Soft-delete a note: moves it to the .trash/ folder. Always reversible
    with restore_note.

    Deletion via this MCP is intentionally reversible — notes go to the trash,
    never permanently. Emptying the trash / permanent deletion is deliberately
    NOT exposed here; that irreversible step is left to the user in the app.

    Args:
        note: Note title, UUID, or filename.
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["delete", note], collection), indent=2)


@mcp.tool()
def restore_note(
    note: str,
    collection: str | None = None,
) -> str:
    """Restore a note from the trash — the inverse of delete_note.

    Args:
        note: Trashed note title, UUID, or filename.
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["restore", note], collection), indent=2)


# ---- Notes: Rename ----

@mcp.tool()
def rename_note(
    note: str,
    new_name: str,
    collection: str | None = None,
) -> str:
    """Rename a note (changes the filename on disk).

    Args:
        note: Current note title, UUID, or filename.
        new_name: New name for the note.
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["rename", note, new_name], collection), indent=2)


# ---- Notes: Search ----

@mcp.tool()
def search_notes(
    query: str,
    context: int = 2,
    tag: str | None = None,
    limit: int | None = None,
    titles_only: bool = False,
    regex: bool = False,
    collection: str | None = None,
) -> str:
    """Full-text search across all notes in the collection.

    Args:
        query: Search query string.
        context: Lines of context around matches (default: 2).
        tag: Filter results to notes with this tag.
        limit: Maximum number of results.
        titles_only: Search titles only, not body content.
        regex: Treat query as a regular expression.
        collection: Collection name, UUID, or path.
    """
    args = ["search", query, "--context", str(context)]
    if tag:
        args += ["--tag", tag]
    if limit:
        args += ["--limit", str(limit)]
    if titles_only:
        args.append("--titles-only")
    if regex:
        args.append("--regex")
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Tags ----

@mcp.tool()
def list_tags(
    tag: str | None = None,
    prefix: str | None = None,
    collection: str | None = None,
) -> str:
    """List all tags with note counts, or show notes for a specific tag.

    Args:
        tag: Show notes tagged with this tag.
        prefix: Filter tags by prefix.
        collection: Collection name, UUID, or path.
    """
    args = ["tags"]
    if tag:
        args.append(tag)
    if prefix:
        args += ["--prefix", prefix]
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Tags: Rename ----

@mcp.tool()
def rename_tag(
    old_tag: str,
    new_tag: str,
    merge: bool = False,
    collection: str | None = None,
) -> str:
    """Rename a tag, or move it under another parent, in every note that uses it.

    Child tags move with it (renaming `work` also renames `work/clients`), notes
    in the Trash are updated too, and manual-sort order and the tag's icon are
    kept. Renaming onto a tag that already exists merges the two, which is
    refused unless `merge` is true.

    Args:
        old_tag: Existing tag path, e.g. "work/clients" (with or without #).
        new_tag: New tag path, e.g. "clients".
        merge: Allow merging into a tag that already exists.
        collection: Collection name, UUID, or path.
    """
    args = ["tags", "rename", old_tag, new_tag]
    if merge:
        args.append("--merge")
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Tasks: List ----

@mcp.tool()
def list_tasks(
    today: bool = False,
    upcoming: bool = False,
    late: bool = False,
    scheduled: str | None = None,
    due_today: bool = False,
    due_tomorrow: bool = False,
    due_this_week: bool = False,
    days: int | None = None,
    overdue: bool = False,
    status: str | None = None,
    priority: str | None = None,
    note: str | None = None,
    project: str | None = None,
    context: str | None = None,
    no_project: bool = False,
    no_context: bool = False,
    all: bool = False,
    created: str | None = None,
    collection: str | None = None,
) -> str:
    """List tasks across all notes with filtering.

    "Today" in FoldNotes means the Today list, as the app's Tasks view and its
    widgets show it: for "what's on today", "what should I do today" or "my
    day", use today=True, not due_today. Each task in the result says which
    list it is on (`list`: overdue, due_today or today, the Today list's
    headings; done_today; or upcoming) and when, in the app's words (`when`:
    "Due today", "2 days late", "In progress", "Fri · due Mon"). `when` is for
    showing; the days are `due` and `scheduled` (YYYY-MM-DD, the user's own
    local days). Several list and due filters combine as "any of"; the other
    filters narrow them.

    Args:
        today: The Today list: overdue tasks, tasks due today, tasks scheduled
            for today or an earlier day (late to start included), and tasks in
            progress unless scheduled for a later day. A deadline wins: a task
            due today is on it whatever its scheduled day. In the Tasks view's
            order. With all=True, the tasks done today too. Needs an fn newer
            than FoldNotes for Mac 1.3.6.
        upcoming: The Upcoming list: open tasks not on Today, by their
            scheduled day, else their due day, soonest first. Needs an fn newer
            than FoldNotes for Mac 1.3.6.
        late: Tasks late to start: their scheduled day has passed and they
            haven't been started. Never counted as overdue, which goes by the
            due date alone. Needs an fn newer than FoldNotes for Mac 1.3.6.
        scheduled: Tasks scheduled for a day (the day the user plans to do
            them): today, this-week, next-week, none, or a date (tomorrow,
            2026-11-14, next monday). Needs an fn with Tasks 2.0.
        due_today: Tasks due today and not yet overdue, by the due date alone
            (a task due today becomes overdue at 5 PM). Not the Today list: use
            today=True for that.
        due_tomorrow: Show tasks due tomorrow.
        due_this_week: Show tasks due this week (today and the next six days).
        days: Show tasks due in the next N days, counting today.
        overdue: Show only overdue tasks.
        status: Filter by status: not-started, in-progress, done, cancelled.
        priority: Filter by priority: high, medium, low.
        note: Filter by note title.
        project: Filter by project name.
        context: Filter by context (tasks carrying this context).
        no_project: Only tasks with no project assigned (inline or inherited).
        no_context: Only tasks with no context assigned.
        all: Include done and cancelled tasks.
        created: Show tasks created on a day: today, yesterday, or a date
            (2026-11-14, last friday). A task with no created date of its own
            counts as made on its note's day. Needs an fn with Tasks 2.0; each
            task's day is in its `created` field, with `createdFromNote: true`
            when it is the note's day.
        collection: Collection name, UUID, or path.
    """
    args = ["tasks"]
    if today:
        args.append("--today")
    if upcoming:
        args.append("--upcoming")
    if late:
        args.append("--late")
    if scheduled:
        args += ["--scheduled", scheduled]
    if due_today:
        args.append("--due-today")
    if due_tomorrow:
        args.append("--due-tomorrow")
    if due_this_week:
        args.append("--due-this-week")
    if days:
        args += ["--days", str(days)]
    if overdue:
        args.append("--overdue")
    if status:
        args += ["--status", status]
    if priority:
        args += ["--priority", priority]
    if note:
        args += ["--note", note]
    if project:
        args += ["--project", project]
    if context:
        args += ["--context", context]
    if no_project:
        args.append("--no-project")
    if no_context:
        args.append("--no-context")
    if all:
        args.append("--all")
    if created:
        args += ["--created", created]
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Tasks: Add ----

@mcp.tool()
def add_task(
    text: str,
    note: str | None = None,
    due: str | None = None,
    scheduled: str | None = None,
    priority: str | None = None,
    project: str | None = None,
    context: str | None = None,
    collection: str | None = None,
) -> str:
    """Add a new task to a note, or to today's daily note.

    Args:
        text: Task description text.
        note: Target note title. Omit to add the task to the end of today's
            daily note (created if needed) — the same rule as Siri's Add Task.
        due: Due date, the deadline (YYYY-MM-DD, 'today', 'tomorrow',
            'next monday', etc.).
        scheduled: Scheduled day, the day the user plans to do it (the same
            forms as due). It puts the task on the Today list from that day.
            Refused when it is after the due date. Needs an fn with Tasks 2.0.
        priority: Priority level: high, medium, low.
        project: Project name for the task.
        context: Context(s) for the task; comma-separate for several (e.g. "errand,phone").
        collection: Collection name, UUID, or path.
    """
    args = ["tasks", "add", text] + _note_args(note)
    if due:
        args += ["--due", due]
    if scheduled:
        args += ["--scheduled", scheduled]
    if priority:
        args += ["--priority", priority]
    if project:
        args += ["--project", project]
    if context:
        args += ["--context", context]
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Tasks: Complete ----

@mcp.tool()
def complete_task(
    note: str | None = None,
    text: str | None = None,
    task_id: str | None = None,
    collection: str | None = None,
) -> str:
    """Mark a task as done.

    Identify the task by `task_id` (exact, preferred) or `text` (substring).

    Args:
        note: Note title containing the task. Optional — without it the task is
            found across all notes, and a text match in more than one note is
            refused (the error lists the candidates; pass task_id).
        text: Task text to match (case-insensitive substring). Must match exactly
            one task; if several match, the command is refused — pass task_id.
        task_id: Exact task UUID from `list_tasks`. Preferred — it targets the
            precise task even when several share the same wording.
        collection: Collection name, UUID, or path.
    """
    sel = _task_selector(text, task_id)
    if sel is None:
        return json.dumps({"error": "Provide either text or task_id."}, indent=2)
    return json.dumps(run_fn(["tasks", "complete"] + sel + _note_args(note), collection), indent=2)


# ---- Tasks: Cancel ----

@mcp.tool()
def cancel_task(
    note: str | None = None,
    text: str | None = None,
    task_id: str | None = None,
    collection: str | None = None,
) -> str:
    """Cancel a task.

    Identify the task by `task_id` (exact, preferred) or `text` (substring).

    Args:
        note: Note title containing the task. Optional — without it the task is
            found across all notes, and a text match in more than one note is
            refused (the error lists the candidates; pass task_id).
        text: Task text to match (case-insensitive substring). Must match exactly
            one task; if several match, the command is refused — pass task_id.
        task_id: Exact task UUID from `list_tasks`. Preferred — it targets the
            precise task even when several share the same wording.
        collection: Collection name, UUID, or path.
    """
    sel = _task_selector(text, task_id)
    if sel is None:
        return json.dumps({"error": "Provide either text or task_id."}, indent=2)
    return json.dumps(run_fn(["tasks", "cancel"] + sel + _note_args(note), collection), indent=2)


# ---- Tasks: Progress ----

@mcp.tool()
def start_task(
    note: str | None = None,
    text: str | None = None,
    task_id: str | None = None,
    collection: str | None = None,
) -> str:
    """Mark a task as in-progress.

    Identify the task by `task_id` (exact, preferred) or `text` (substring).

    Args:
        note: Note title containing the task. Optional — without it the task is
            found across all notes, and a text match in more than one note is
            refused (the error lists the candidates; pass task_id).
        text: Task text to match (case-insensitive substring). Must match exactly
            one task; if several match, the command is refused — pass task_id.
        task_id: Exact task UUID from `list_tasks`. Preferred — it targets the
            precise task even when several share the same wording.
        collection: Collection name, UUID, or path.
    """
    sel = _task_selector(text, task_id)
    if sel is None:
        return json.dumps({"error": "Provide either text or task_id."}, indent=2)
    return json.dumps(run_fn(["tasks", "progress"] + sel + _note_args(note), collection), indent=2)


# ---- Tasks: Reset ----

@mcp.tool()
def reset_task(
    note: str | None = None,
    text: str | None = None,
    task_id: str | None = None,
    collection: str | None = None,
) -> str:
    """Reset a task to not-started.

    Identify the task by `task_id` (exact, preferred) or `text` (substring).

    Args:
        note: Note title containing the task. Optional — without it the task is
            found across all notes, and a text match in more than one note is
            refused (the error lists the candidates; pass task_id).
        text: Task text to match (case-insensitive substring). Must match exactly
            one task; if several match, the command is refused — pass task_id.
        task_id: Exact task UUID from `list_tasks`. Preferred — it targets the
            precise task even when several share the same wording.
        collection: Collection name, UUID, or path.
    """
    sel = _task_selector(text, task_id)
    if sel is None:
        return json.dumps({"error": "Provide either text or task_id."}, indent=2)
    return json.dumps(run_fn(["tasks", "reset"] + sel + _note_args(note), collection), indent=2)


# ---- Tasks: Set (amend due / priority / project) ----

@mcp.tool()
def set_task(
    note: str | None = None,
    text: str | None = None,
    task_id: str | None = None,
    due: str | None = None,
    clear_due: bool = False,
    scheduled: str | None = None,
    clear_scheduled: bool = False,
    priority: str | None = None,
    clear_priority: bool = False,
    project: str | None = None,
    clear_project: bool = False,
    context: str | None = None,
    clear_context: bool = False,
    collection: str | None = None,
) -> str:
    """Amend an existing task's due date, scheduled day, priority, project, or context.

    Identify the task by `task_id` (exact, preferred) or `text` (substring),
    then pass at least one field to change. Amending metadata preserves the
    task's stable UUID (identity is hashed over the prose, not the metadata).

    Args:
        note: Note title containing the task. Optional — without it the task is
            found across all notes, and a text match in more than one note is
            refused (the error lists the candidates; pass task_id).
        text: Task text to match (case-insensitive substring). Must match exactly
            one task; if several match, the command is refused — pass task_id.
        task_id: Exact task UUID from `list_tasks`. Preferred.
        due: New due date (YYYY-MM-DD, 'today', 'tomorrow', 'next monday', ...).
            A due date before the task's scheduled day moves the scheduled day
            to it.
        clear_due: Remove the due date instead of setting one.
        scheduled: New scheduled day, the day the user plans to do it (the same
            forms as due). Refused when it is after the due date: move the due
            date first. Needs an fn with Tasks 2.0.
        clear_scheduled: Remove the scheduled day (a repeating task stops
            repeating, as it needs one). Needs an fn with Tasks 2.0.
        priority: New priority: high, medium, low.
        clear_priority: Remove the priority.
        project: New project name.
        clear_project: Remove the project.
        context: New context(s), replacing any existing; comma-separate for several.
        clear_context: Remove all contexts.
        collection: Collection name, UUID, or path.
    """
    sel = _task_selector(text, task_id)
    if sel is None:
        return json.dumps({"error": "Provide either text or task_id."}, indent=2)
    args = ["tasks", "set"] + sel + _note_args(note)
    if due:
        args += ["--due", due]
    if clear_due:
        args += ["--clear-due"]
    if scheduled:
        args += ["--scheduled", scheduled]
    if clear_scheduled:
        args += ["--clear-scheduled"]
    if priority:
        args += ["--priority", priority]
    if clear_priority:
        args += ["--clear-priority"]
    if project:
        args += ["--project", project]
    if clear_project:
        args += ["--clear-project"]
    if context:
        args += ["--context", context]
    if clear_context:
        args += ["--clear-context"]
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Tasks: Remove ----

@mcp.tool()
def remove_task(
    note: str | None = None,
    text: str | None = None,
    task_id: str | None = None,
    collection: str | None = None,
) -> str:
    """Delete a task from a note, with its comments and the lines indented under it.

    Identify the task by `task_id` (exact, preferred) or `text` (substring).
    This permanently removes the task from the note body (its line, its `> `
    comments and the lines indented under it) — unlike delete_note it does not
    go to the trash. Prefer `task_id`, and confirm with
    `list_tasks` first when matching by text. Surviving tasks keep their UUIDs.

    Args:
        note: Note title containing the task. Optional — without it the task is
            found across all notes, and a text match in more than one note is
            refused (the error lists the candidates; pass task_id).
        text: Task text to match (case-insensitive substring). Must match exactly
            one task; if several match, the command is refused — pass task_id.
        task_id: Exact task UUID from `list_tasks`. Preferred.
        collection: Collection name, UUID, or path.
    """
    sel = _task_selector(text, task_id)
    if sel is None:
        return json.dumps({"error": "Provide either text or task_id."}, indent=2)
    return json.dumps(run_fn(["tasks", "remove"] + sel + _note_args(note), collection), indent=2)


# ---- Tasks: Move ----

@mcp.tool()
def move_task(
    to: str,
    note: str | None = None,
    text: str | None = None,
    task_id: str | None = None,
    heading: str | None = None,
    collection: str | None = None,
) -> str:
    """Move a task to another note, keeping it the same task.

    The task's line moves with its id, its created date, its comments (the `> `
    lines under it) and the lines indented under it, to the end of the `to`
    note, or to the end of one of its headings' sections. Nothing of it is left
    in the note it came from. Needs an fn with Move to Note (FoldNotes' Tasks
    2.0). Identify the task by `task_id` (exact, preferred) or `text`
    (substring).

    Args:
        to: The note to move the task to: its title, filename or UUID. A daily
            note can be named (its title is its date, e.g. 20261117), so a task
            moved by mistake can be put back on its day.
        note: Note title containing the task now. Optional — without it the
            task is found across all notes, and a text match in more than one
            note is refused (the error lists the candidates; pass task_id).
        text: Task text to match (case-insensitive substring). Must match
            exactly one task; if several match, the command is refused — pass
            task_id.
        task_id: Exact task UUID from `list_tasks`. Preferred.
        heading: A heading in the `to` note, by its words (any level): the task
            goes at the end of its section. Omit for the end of the note. A
            heading the note doesn't have is refused, and the error lists the
            note's headings.
        collection: Collection name, UUID, or path.
    """
    sel = _task_selector(text, task_id)
    if sel is None:
        return json.dumps({"error": "Provide either text or task_id."}, indent=2)
    args = ["tasks", "move"] + sel + _note_args(note) + ["--to", to]
    if heading:
        args += ["--heading", heading]
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Tasks: Projects ----

@mcp.tool()
def list_projects(collection: str | None = None) -> str:
    """List all projects (derived from task metadata).

    Args:
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["tasks", "projects"], collection), indent=2)


@mcp.tool()
def list_contexts(collection: str | None = None) -> str:
    """List all task contexts with task counts (derived from task metadata).

    Args:
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["tasks", "contexts"], collection), indent=2)


# ---- Backlinks ----

@mcp.tool()
def backlinks(
    note: str,
    context: bool = False,
    collection: str | None = None,
) -> str:
    """Show notes that reference (link to) a target note.

    Args:
        note: Target note title, UUID, or filename.
        context: Show the paragraph containing the [[link]].
        collection: Collection name, UUID, or path.
    """
    args = ["backlinks", note]
    if context:
        args.append("--context")
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Daily Notes ----

@mcp.tool()
def daily_note(
    date: str | None = None,
    create: bool = False,
    tasks: bool = False,
    collection: str | None = None,
) -> str:
    """Show or create a daily note.

    Args:
        date: Date (YYYY-MM-DD, 'today', 'yesterday', 'tomorrow'). Default: today.
        create: Create the daily note if it doesn't exist.
        tasks: Show the tasks written in that daily note. Not the Today list:
            for what's on today, use list_tasks with today=True.
        collection: Collection name, UUID, or path.
    """
    args = ["daily"]
    if date:
        args += [date]
    if create:
        args.append("--create")
    if tasks:
        args.append("--tasks")
    return json.dumps(run_fn(args, collection), indent=2)


@mcp.tool()
def daily_append(
    text: str,
    date: str | None = None,
    collection: str | None = None,
) -> str:
    """Append text to a daily note (creates it if needed).

    Args:
        text: Text to append.
        date: Date for the daily note (default: today).
        collection: Collection name, UUID, or path.
    """
    args = ["daily", "append", text]
    if date:
        args += ["--date", date]
    return json.dumps(run_fn(args, collection), indent=2)


@mcp.tool()
def daily_overdue(
    date: str | None = None,
    collection: str | None = None,
) -> str:
    """Insert or refresh the overdue / due-today task block in a daily note.

    The block is a snapshot written into the note: its Overdue and Due Today
    sections go by due dates alone. It is not the Today list, which also holds
    tasks scheduled for today or earlier and tasks in progress: for what's on
    today, use list_tasks with today=True. Rewrites the block in place if it
    is already present, so repeated calls are safe. Creates the daily note if
    it doesn't exist.

    Args:
        date: Date for the daily note (default: today).
        collection: Collection name, UUID, or path.
    """
    args = ["daily", "overdue"]
    if date:
        args += [date]
    return json.dumps(run_fn(args, collection), indent=2)


@mcp.tool()
def daily_summary(
    date: str | None = None,
    collection: str | None = None,
) -> str:
    """Insert or refresh the activity summary block in a daily note.

    Summarises the notes touched on that day: what was done, not what's on.
    For what's on today, use list_tasks with today=True. Rewrites the block in
    place if it is already present, so repeated calls are safe. Creates the
    daily note if it doesn't exist.

    Args:
        date: Date for the daily note (default: today).
        collection: Collection name, UUID, or path.
    """
    args = ["daily", "summary"]
    if date:
        args += [date]
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Collections ----

@mcp.tool()
def collection_info(collection: str | None = None) -> str:
    """Show information about the active collection (path, note/tag counts, cache status).

    Args:
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["collection", "info"], collection), indent=2)


@mcp.tool()
def list_collections() -> str:
    """List all registered collections."""
    return json.dumps(run_fn(["collections"]), indent=2)


@mcp.tool()
def switch_collection(reference: str) -> str:
    """Switch the active collection.

    Args:
        reference: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["collection", "switch", reference]), indent=2)


# ---- Properties: Schema ----

@mcp.tool()
def list_properties(collection: str | None = None) -> str:
    """List all property definitions in the collection schema.
    Shows name, type, options, validation rules, and usage counts.

    Args:
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["properties", "list"], collection), indent=2)


@mcp.tool()
def show_property(
    name: str,
    collection: str | None = None,
) -> str:
    """Show details of a property definition including type, options,
    validation rules, and which notes use it.

    Args:
        name: Property name (case-insensitive).
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["properties", "show", name], collection), indent=2)


@mcp.tool()
def add_property(
    name: str,
    type: str,
    options: str | None = None,
    required: bool = False,
    collection: str | None = None,
) -> str:
    """Create a new property definition in the collection schema.

    Args:
        name: Property name.
        type: Property type: text, number, date, dateTime, checkbox, singleSelect, multiSelect, url, email, phone, rating.
        options: Comma-separated options (required for singleSelect/multiSelect).
        required: Mark this property as required.
        collection: Collection name, UUID, or path.
    """
    args = ["properties", "add", name, "--type", type]
    if options:
        args += ["--property-options", options]
    if required:
        args.append("--required")
    return json.dumps(run_fn(args, collection), indent=2)


@mcp.tool()
def delete_property(
    name: str,
    force: bool = False,
    collection: str | None = None,
) -> str:
    """Delete a property definition from the schema. Values in notes are preserved.

    Deleting a definition that is still in use is guarded: with force=False
    (the default) the CLI does NOT delete — it reports how many notes use the
    property and asks you to re-run with force=True to confirm. Unused
    definitions delete without needing force. Set force=True only when you
    intend to remove a definition you know is still referenced.

    Args:
        name: Property name (case-insensitive).
        force: Skip the "used by N notes" confirmation and delete anyway
            (default: false — respects the CLI safety gate).
        collection: Collection name, UUID, or path.
    """
    args = ["properties", "delete", name]
    if force:
        args.append("--force")
    return json.dumps(run_fn(args, collection), indent=2)


@mcp.tool()
def property_orphans(collection: str | None = None) -> str:
    """Find front matter property keys that have no schema definition.
    Useful for detecting typos, case mismatches, or legacy properties.

    Args:
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["properties", "orphans"], collection), indent=2)


@mcp.tool()
def property_notes(
    name: str,
    value: str | None = None,
    collection: str | None = None,
) -> str:
    """List notes that use a specific property, optionally filtered by value.

    Args:
        name: Property name (case-insensitive).
        value: Filter by value (case-insensitive).
        collection: Collection name, UUID, or path.
    """
    args = ["properties", "notes", name]
    if value:
        args += ["--value", value]
    return json.dumps(run_fn(args, collection), indent=2)


# ---- Open in App ----

@mcp.tool()
def open_note(
    note: str | None = None,
    id: str | None = None,
    daily: bool = False,
    collection: str | None = None,
) -> str:
    """Open a note in the FoldNotes app via URL scheme.

    Args:
        note: Note title, UUID, or filename.
        id: Note UUID (exact lookup; alternative to note).
        daily: Open today's daily note instead.
        collection: Collection name, UUID, or path.
    """
    args = ["open"]
    if daily:
        args.append("--daily")
    elif id:
        args += ["--id", id]
    elif note:
        args.append(note)
    return json.dumps(run_fn(args, collection), indent=2)


# ---------------------------------------------------------------------------
# v2.2.0 additions — extra fn CLI surface wrapped as thin passthroughs:
# saved queries, templates, project refactoring, attachments, archive,
# notifications. (bind, import, collection add/remove deliberately omitted.)
# ---------------------------------------------------------------------------

@mcp.tool()
def notifications(collection: str | None = None) -> str:
    """Show notification settings and upcoming task reminders.

    Args:
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["notifications"], collection), indent=2)


@mcp.tool()
def list_queries(collection: str | None = None) -> str:
    """List saved queries in the collection (.queries/).

    Args:
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["query", "list"], collection), indent=2)


@mcp.tool()
def run_query(name: str, limit: int | None = None, collection: str | None = None) -> str:
    """Run a saved query; returns the matching notes (same shape as list_notes).

    Args:
        name: Saved query name (or unambiguous prefix); see list_queries.
        limit: Maximum number of results.
        collection: Collection name, UUID, or path.
    """
    args = ["query", "run", name]
    if limit is not None:
        args += ["--limit", str(limit)]
    return json.dumps(run_fn(args, collection), indent=2)


@mcp.tool()
def list_templates(collection: str | None = None) -> str:
    """List available note templates.

    Args:
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["templates"], collection), indent=2)


@mcp.tool()
def rename_project(
    old_name: str,
    new_name: str,
    include_subtree: bool = False,
    collection: str | None = None,
) -> str:
    """Rename a project across the whole collection (tags + task keywords).

    Args:
        old_name: Existing project name.
        new_name: New project name.
        include_subtree: Also rename sub-projects (old/sub -> new/sub).
        collection: Collection name, UUID, or path.
    """
    args = ["projects", "rename", old_name, new_name]
    if include_subtree:
        args.append("--include-subtree")
    return json.dumps(run_fn(args, collection), indent=2)


@mcp.tool()
def strip_project(name: str, collection: str | None = None) -> str:
    """Remove a project's tags and task keywords across the collection.

    Args:
        name: Project name to strip.
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["projects", "strip", name], collection), indent=2)


@mcp.tool()
def rename_context(
    old_name: str,
    new_name: str,
    collection: str | None = None,
) -> str:
    """Rename a task context across the whole collection.

    Renames the one entry within each task's context list, deduping if the new
    name is already present, and leaves any other contexts on the line intact.

    Args:
        old_name: Existing context name.
        new_name: New context name.
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["contexts", "rename", old_name, new_name], collection), indent=2)


@mcp.tool()
def strip_context(name: str, collection: str | None = None) -> str:
    """Remove a task context across the whole collection.

    Removes the one entry from each task's context list, dropping the token
    entirely only when it was the last context on the line.

    Args:
        name: Context name to strip.
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["contexts", "strip", name], collection), indent=2)


@mcp.tool()
def list_attachments(collection: str | None = None) -> str:
    """List attachments with size and reference count.

    Covers every file in the collection's attachments folder — images, PDFs,
    Office and iWork documents, and audio — not images alone.

    Args:
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["attachments", "list"], collection), indent=2)


@mcp.tool()
def orphan_attachments(collection: str | None = None) -> str:
    """List attachments that no note references.

    Covers documents and audio as well as images.

    Args:
        collection: Collection name, UUID, or path.
    """
    return json.dumps(run_fn(["attachments", "orphans"], collection), indent=2)


@mcp.tool()
def prune_attachments(force: bool = False, collection: str | None = None) -> str:
    """Delete orphaned attachments. Without force, only reports what would be deleted.

    DESTRUCTIVE with force=True, and it deletes DOCUMENTS AND AUDIO as well as
    images — a PDF, spreadsheet or voice memo no note references is removed just
    the same. Run the dry-run first and read what it lists.

    Args:
        force: Actually delete the orphaned attachments (default: dry-run).
        collection: Collection name, UUID, or path.
    """
    args = ["attachments", "prune"]
    if force:
        args.append("--force")
    return json.dumps(run_fn(args, collection), indent=2)


@mcp.tool()
def archive_note(note: str | None = None, id: str | None = None, collection: str | None = None) -> str:
    """Archive a note (excluded from list_notes by default). Same as edit --archive.

    Args:
        note: Note title.
        id: Note UUID (alternative to note).
        collection: Collection name, UUID, or path.
    """
    args = ["archive"]
    if id:
        args += ["--id", id]
    elif note:
        args.append(note)
    return json.dumps(run_fn(args, collection), indent=2)


@mcp.tool()
def unarchive_note(note: str | None = None, id: str | None = None, collection: str | None = None) -> str:
    """Restore an archived note. Same as edit --unarchive.

    Args:
        note: Note title.
        id: Note UUID (alternative to note).
        collection: Collection name, UUID, or path.
    """
    args = ["unarchive"]
    if id:
        args += ["--id", id]
    elif note:
        args.append(note)
    return json.dumps(run_fn(args, collection), indent=2)


def main() -> None:
    """Console-script entry point for ``foldnotes-mcp`` / ``uvx foldnotes-mcp``.

    Starts the MCP server on stdio — the transport Claude Desktop and Claude
    Code use. Equivalent to running ``python3 foldnotes_mcp.py`` directly.
    """
    mcp.run()


if __name__ == "__main__":
    main()
