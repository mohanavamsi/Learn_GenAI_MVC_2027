"""Session 19 homework - solution: paste this function into notes_server.py (above `if __name__`)."""
SOLUTION = '''
@mcp.tool()
def delete_note(index: int) -> str:
    """Delete a note by its 0-based position in the list (use search_notes first to find it)."""
    notes = _load()
    index = int(index)
    if not 0 <= index < len(notes):
        return f"No note at index {index}. There are {len(notes)} notes."
    removed = notes.pop(index)
    _save(notes)
    return f"Deleted '{removed['title']}'."
'''
print(SOLUTION)
