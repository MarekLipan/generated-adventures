"""The players' story map: the places, people and clues the party has found.

It draws the story graph's party view (core/knowledge/view.py), which holds only
what the party has seen for itself, so the map never gives the plot away. People
and items show their portraits, places the picture of the latest scene there.
The heroes aren't drawn: the place they stand is marked "you are here".
"""

from nicegui import events, ui

from generated_adventures.core.knowledge.view import (
    GraphView,
    Position,
    ViewNode,
    build_view,
    view_layout,
)
from generated_adventures.webapp.services import game_flow

from .story_graph import ACTIVE_STATUSES, GOLD, TEXT, WHITE

# Node type: (what players call it, colour, ECharts symbol when there's no picture).
MAP_STYLES: dict[str, tuple[str, str, str]] = {
    "location": ("Places", "#e3a857", "roundRect"),
    "npc": ("People", "#5aa9e6", "circle"),
    "faction": ("Factions", "#b088f9", "triangle"),
    "item": ("Items", "#4fd1c5", "rect"),
    "clue": ("Clues", "#8fb3ff", "pin"),
    "secret": ("Truths uncovered", "#ff6b8b", "diamond"),
}
SYMBOL_SIZES = {"location": 30, "secret": 26, "faction": 24}
# Pictures: square portraits, and scene pictures in their landscape shape.
PORTRAIT_SIZE = 46
SCENE_PICTURE_SIZE = [72, 42]
EDGE_COLOURS = {
    "connected_to": "#e3a857",
    "reveals": "#ff6b8b",
    "found_via": "#8fb3ff",
    "points_to": "#8fb3ff",
}
# The layout is about square, the chart wide: spread it out sideways to fill it.
X_SCALE, Y_SCALE = 900, 500

# Positions per game, so the map keeps its shape each time it's opened.
_positions: dict[str, dict[str, Position]] = {}


def open_story_map(game_id: str) -> None:
    """The story map in a dialog over the adventure page."""
    with (
        ui.dialog().props("maximized") as dialog,
        ui.card().classes("fantasy-panel w-full h-full"),
    ):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("🗺️ Story map").classes("text-h5 fantasy-text-gold")
            ui.button(icon="close", on_click=dialog.close).props("flat round")
        render_story_map(game_id)
    dialog.on("hide", dialog.delete)
    dialog.open()


def render_story_map(game_id: str) -> None:
    """The map, a scene slider to replay the journey, and a details panel."""
    loaded = game_flow.get_story_graph(game_id)
    if loaded is None:
        ui.label("Game not found.").classes("text-lg")
        return
    graph, scene_count = loaded
    latest = max(graph.latest_scene(), scene_count)
    if graph.is_empty() or latest < 1:
        ui.label("The map fills in as your party explores.").classes(
            "fantasy-text-muted"
        )
        return

    portraits = game_flow.get_story_map_portraits(game_id)
    newest = build_view(graph, latest, "party", latest_scene=scene_count)
    positions = view_layout(newest, _positions.get(game_id))
    _positions[game_id] = positions
    state: dict = {"view": newest}

    with ui.row().classes("w-full items-center gap-6 flex-wrap"):
        with ui.column().classes("gap-0 grow min-w-64"):
            scene_label = ui.label().classes("text-sm fantasy-text-muted")
            slider = ui.slider(min=1, max=latest, value=latest, step=1).props(
                "markers snap label"
            )
        _render_legend()

    with ui.row().classes("w-full no-wrap gap-4 items-stretch grow"):
        chart = (
            ui.echart({}, on_point_click=lambda e: show_details(e))
            .classes("grow")
            .style("height: 75vh; min-width: 0")
        )
        details = ui.column().classes("w-72 shrink-0 gap-2 overflow-auto")

    def redraw() -> None:
        scene = int(slider.value)
        view = build_view(graph, scene, "party", latest_scene=scene_count)
        state["view"] = view
        scene_label.text = f"Your journey after scene {scene} of {latest}"
        chart.options.clear()
        chart.options.update(_chart_options(view, positions, portraits))
        chart.update()
        details.clear()
        with details:
            ui.label("Click a place, person or clue.").classes("fantasy-text-muted")

    def show_details(e: events.EChartPointClickEventArguments) -> None:
        view: GraphView = state["view"]
        if e.data_type != "node" or not isinstance(e.data, dict):
            return
        node = next((n for n in view.nodes if n.id == e.data.get("id")), None)
        if node is None:
            return
        details.clear()
        with details:
            _, colour, _ = MAP_STYLES[node.type]
            ui.label(node.name).classes("text-lg font-semibold").style(
                f"color: {colour}"
            )
            if node.id in portraits:
                ui.image(portraits[node.id]).classes("w-full rounded-lg")
            for line in node.details:
                ui.label(line).classes("text-sm")

    slider.on_value_change(lambda _e: redraw())
    redraw()


def _render_legend() -> None:
    with ui.row().classes("items-center gap-4 flex-wrap"):
        for label, colour, _ in MAP_STYLES.values():
            ui.label(f"● {label}").classes("text-sm").style(f"color: {colour}")


def _chart_options(
    view: GraphView, positions: dict[str, Position], portraits: dict[str, str]
) -> dict:
    nodes = [n for n in view.nodes if n.type != "hero"]
    shown = {n.id for n in nodes}
    return {
        "backgroundColor": "transparent",
        "tooltip": {"formatter": "{b}"},
        "animationDurationUpdate": 300,
        "series": [
            {
                "type": "graph",
                "layout": "none",
                "roam": True,
                "data": [
                    _node_data(n, positions.get(n.id, (0.0, 0.0)), portraits.get(n.id))
                    for n in nodes
                ],
                "links": [
                    {
                        "source": e.source,
                        "target": e.target,
                        "value": e.label,
                        "lineStyle": {
                            "color": EDGE_COLOURS.get(e.relation, "#8a8a8a"),
                            "type": "solid"
                            if e.relation == "connected_to"
                            else "dashed",
                            "width": 2.5 if e.relation == "connected_to" else 1.2,
                            "opacity": 0.8,
                            "curveness": 0.1,
                        },
                    }
                    for e in view.edges
                    if e.source in shown and e.target in shown
                ],
                "label": {
                    "show": True,
                    "position": "bottom",
                    "color": TEXT,
                    "fontSize": 12,
                },
                "edgeLabel": {"show": False, "formatter": "{c}", "color": "#bbbbbb"},
                "emphasis": {"focus": "adjacency", "edgeLabel": {"show": True}},
                "scaleLimit": {"min": 0.4, "max": 4},
            }
        ],
    }


def _node_data(node: ViewNode, position: Position, picture: str | None) -> dict:
    label, colour, symbol = MAP_STYLES[node.type]
    in_play = node.status in ACTIVE_STATUSES
    name = node.name
    if not in_play:
        name = ("✝ " if node.status == "dead" else "✕ ") + name
    if node.party_here:
        name = f"📍 {name} · you are here"

    data: dict = {
        "id": node.id,
        "name": name,
        "value": label,  # NiceGUI's click event needs a value on every point
        "x": position[0] * X_SCALE,
        "y": position[1] * Y_SCALE,
        "label": {"fontWeight": "bold" if node.changed else "normal"},
    }
    if picture:
        data["symbol"] = f"image://{picture}"
        data["symbolSize"] = (
            SCENE_PICTURE_SIZE if node.type == "location" else PORTRAIT_SIZE
        )
        data["itemStyle"] = {"opacity": 1.0 if in_play else 0.45}
        return data
    style: dict = {"color": colour if in_play else "#6b6b6b", "borderColor": colour}
    if node.key:
        style.update(borderColor=GOLD, borderWidth=3)
    if node.changed:
        style.update(borderColor=WHITE, borderWidth=3)
    data.update(
        symbol=symbol,
        symbolSize=SYMBOL_SIZES.get(node.type, 18) + (6 if node.changed else 0),
        itemStyle=style,
    )
    return data
