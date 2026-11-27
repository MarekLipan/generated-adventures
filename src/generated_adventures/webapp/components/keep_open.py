"""A page showing a game keeps it open: the game plays while some page does
(game_flow, "Open and closed games")."""

from nicegui.element import Element

from generated_adventures.webapp.services import game_flow


def keep_open(game_id: str, shown_in: Element) -> None:
    """The page of ``shown_in`` shows ``game_id``, until it leaves or shows
    another. Takes an element of the page, as a background task has no page."""
    client = shown_in.client
    page = client.id
    if game_flow.page_shows(game_id, page):
        client.on_disconnect(lambda: game_flow.page_left(page))
        client.on_connect(lambda: game_flow.page_back(page))
