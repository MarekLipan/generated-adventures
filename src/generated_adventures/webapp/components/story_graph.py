"""Debug viewer for the story knowledge graph, drawn with ECharts.

It shows the hidden plot, so it only exists when settings.STORY_GRAPH_DEBUG is
on: as a side panel on the adventure page, and as the /debug/graph pages.
"""

from collections.abc import Callable

from nicegui import events, ui

from generated_adventures.core.knowledge.graph import WorldGraph
from generated_adventures.core.knowledge.view import (
    GraphView,
    LogLine,
    Position,
    ViewMode,
    ViewNode,
    build_view,
    hero_positions,
    layout,
)
from generated_adventures.webapp.services import game_flow

# Returns the graph and the game's scene count, or None if the game is gone.
GraphSource = Callable[[], tuple[WorldGraph, int] | None]
# Returns what a scene did to the graph, for the turn log.
TurnLogSource = Callable[[int], list[LogLine]]

# Turn log line kind: (icon, colour).
LOG_STYLES: dict[str, tuple[str, str]] = {
    "summary": ("📜", "#e8e2d0"),
    "action": ("🔎", "#8ecae6"),
    "retry": ("↻", "#ffd166"),
    "accepted": ("✓", "#7ccf7a"),
    "rejected": ("✗", "#9a9a9a"),
    "problem": ("⚠", "#ff6b6b"),
    "ending": ("⛔", "#ff6b6b"),
    "context": ("🗺️", "#e8e2d0"),
}

# Node type: (legend label, colour, ECharts symbol).
NODE_STYLES: dict[str, tuple[str, str, str]] = {
    "hero": ("Hero", "#7ccf7a", "circle"),
    "npc": ("NPC", "#5aa9e6", "circle"),
    "faction": ("Faction", "#b088f9", "triangle"),
    "location": ("Location", "#e3a857", "roundRect"),
    "item": ("Item", "#4fd1c5", "rect"),
    "clue": ("Clue", "#8fb3ff", "pin"),
    "secret": ("Secret", "#ff6b8b", "diamond"),
}
NODE_TYPES = list(NODE_STYLES)
NODE_SIZES = {"location": 26, "secret": 24, "hero": 22, "faction": 22}

GOLD = "#ffd166"
WHITE = "#ffffff"
OUT_OF_PLAY = "#6b6b6b"
TEXT = "#e8e2d0"
EDGE_COLOURS = {
    "reveals": "#ff6b8b",
    "depends_on": "#ff6b8b",
    "knows": "#ff9db0",
    "found_via": "#8fb3ff",
    "points_to": "#8fb3ff",
}
ATTITUDE_COLOURS = {"ally": "#7ccf7a", "hostile": "#ff6b6b", "neutral": "#9a9a9a"}
PLOT_RELATIONS = {"reveals", "depends_on", "knows"}
ACTIVE_STATUSES = {None, "alive", "unknown"}
POLL_SECONDS = 2.0


def render_story_graph(
    source: GraphSource,
    *,
    turn_log: TurnLogSource | None = None,
    live: bool = False,
    height: str = "75vh",
):
    """The viewer: controls, the graph, a details panel for the clicked node and,
    for a game, the turn log of the scene on the slider.

    With ``live``, it checks for a new turn every few seconds and redraws.
    """
    loaded = source()
    if loaded is None:
        ui.label("Game not found.").classes("text-lg")
        return
    graph, scene_count = loaded
    if graph.is_empty():
        _render_empty_state()
        return

    state: dict = {
        "graph": graph,
        "scene_count": scene_count,
        "positions": layout(graph),
        "view": None,
        "signature": _signature(graph, scene_count),
    }
    latest = max(graph.latest_scene(), scene_count)

    with ui.row().classes("w-full items-center gap-6 flex-wrap"):
        with ui.column().classes("gap-0 grow min-w-64"):
            scene_label = ui.label().classes("text-sm fantasy-text-muted")
            slider = ui.slider(min=0, max=latest, value=latest, step=1).props(
                "markers snap label"
            )
        mode = ui.toggle({"dm": "DM view", "party": "Party view"}, value="dm")
        ended = ui.switch("Ended facts", value=False)
        labels = ui.switch("Edge labels", value=False)
    status = ui.label().classes("text-sm w-full")

    with ui.row().classes("w-full no-wrap gap-4 items-stretch"):
        chart = (
            ui.echart({}, on_point_click=lambda e: show_details(e))
            .classes("grow")
            .style(f"height: {height}; min-width: 0")
        )
        details = (
            ui.column()
            .classes("w-72 shrink-0 gap-1 overflow-auto")
            .style(f"max-height: {height}")
        )
    log_box = ui.column().classes("w-full gap-1") if turn_log else None

    def redraw() -> None:
        scene = int(slider.value)
        view_mode: ViewMode = "party" if mode.value == "party" else "dm"
        view = build_view(
            state["graph"],
            scene,
            view_mode,
            include_ended=bool(ended.value),
            latest_scene=state["scene_count"],
        )
        state["view"] = view
        scene_label.text = f"Scene {scene} of {view.latest_scene}"
        status.text = _status_line(view)
        chart.options.clear()
        chart.options.update(
            _chart_options(view, state["positions"], bool(labels.value))
        )
        chart.update()
        details.clear()
        with details:
            ui.label("Click a node to see its facts.").classes("fantasy-text-muted")
        if turn_log and log_box is not None:
            _render_turn_log(log_box, scene, turn_log(scene))

    def show_details(e: events.EChartPointClickEventArguments) -> None:
        data = e.data
        view: GraphView | None = state["view"]
        if e.data_type != "node" or not isinstance(data, dict) or view is None:
            return
        node = next((n for n in view.nodes if n.id == data.get("id")), None)
        if node is None:
            return
        details.clear()
        with details:
            _, colour, _ = NODE_STYLES[node.type]
            ui.label(node.name).classes("text-lg font-semibold").style(
                f"color: {colour}"
            )
            for line in node.details:
                ui.label(line).classes("text-sm")

    def poll() -> None:
        loaded = source()
        if loaded is None:
            return
        new_graph, new_count = loaded
        signature = _signature(new_graph, new_count)
        if signature == state["signature"]:
            return
        following = slider.value == slider.props["max"]
        state.update(
            graph=new_graph,
            scene_count=new_count,
            signature=signature,
            positions=layout(new_graph, state["positions"]),
        )
        newest = max(new_graph.latest_scene(), new_count)
        slider.props["max"] = newest
        slider.update()
        if following:
            slider.value = newest  # triggers redraw
        else:
            redraw()

    for control in (slider, mode, ended, labels):
        control.on_value_change(lambda _e: redraw())
    redraw()
    if live:
        ui.timer(POLL_SECONDS, poll)


def open_story_graph_panel(game_id: str) -> None:
    """The viewer in a side panel over the adventure page."""
    with (
        ui.dialog().props("position=right full-height") as dialog,
        ui.card()
        .classes("fantasy-panel")
        .style("width: 80vw; max-width: 80vw; height: 100vh; border-radius: 0"),
    ):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("🕸️ Story graph").classes("text-h5 fantasy-text-gold")
            with ui.row().classes("items-center gap-4"):
                ui.link("Open full screen", f"/debug/graph/{game_id}", new_tab=True)
                ui.button(icon="close", on_click=dialog.close).props("flat round")
        render_story_graph(
            lambda: game_flow.get_story_graph(game_id),
            turn_log=lambda scene: game_flow.get_turn_log(game_id, scene),
        )
    dialog.on("hide", dialog.delete)
    dialog.open()


def render_story_graph_page(
    source: GraphSource, title: str, turn_log: TurnLogSource | None = None
) -> None:
    """A full-screen viewer that follows the game as it's played in another tab."""
    ui.dark_mode().enable()
    ui.add_head_html('<link rel="stylesheet" href="/ui/css/fantasy-theme.css">')
    with ui.column().classes("w-full p-4 gap-2"):
        ui.label(f"🕸️ Story graph · {title}").classes("text-h5 fantasy-text-gold")
        ui.label("Debug view: shows the hidden plot.").classes(
            "text-sm fantasy-text-muted"
        )
        render_story_graph(source, turn_log=turn_log, live=True, height="80vh")


# --- Drawing ------------------------------------------------------------------------


def _chart_options(
    view: GraphView, positions: dict[str, Position], edge_labels: bool
) -> dict:
    positions = positions | hero_positions(view, positions)
    nodes = [_node_data(n, positions.get(n.id, (0.0, 0.0))) for n in view.nodes]
    links = [
        {
            "source": e.source,
            "target": e.target,
            "value": e.label,
            "lineStyle": {
                "color": _edge_colour(e.relation, e.value),
                "type": "dashed"
                if e.ended or e.relation in PLOT_RELATIONS
                else "solid",
                "opacity": 0.2 if e.ended else 0.75,
                "width": 3 if e.changed else 1.2,
                "curveness": 0.12,
            },
        }
        for e in view.edges
    ]
    return {
        "backgroundColor": "transparent",
        "tooltip": {},
        "legend": {
            "data": [label for label, _, _ in NODE_STYLES.values()],
            "textStyle": {"color": TEXT},
            "top": 0,
        },
        "animationDurationUpdate": 300,
        "series": [
            {
                "type": "graph",
                "layout": "none",
                "roam": True,
                "draggable": True,
                "top": 40,
                "categories": [
                    {"name": label, "itemStyle": {"color": colour}}
                    for label, colour, _ in NODE_STYLES.values()
                ],
                "data": nodes,
                "links": links,
                "label": {
                    "show": True,
                    "position": "right",
                    "color": TEXT,
                    "fontSize": 11,
                },
                "edgeSymbol": ["none", "arrow"],
                "edgeSymbolSize": 6,
                "edgeLabel": {
                    "show": edge_labels,
                    "formatter": "{c}",
                    "fontSize": 9,
                    "color": "#bbbbbb",
                },
                "emphasis": {
                    "focus": "adjacency",
                    "edgeLabel": {"show": True},
                    "lineStyle": {"width": 3},
                },
                "scaleLimit": {"min": 0.3, "max": 6},
            }
        ],
    }


def _node_data(node: ViewNode, position: Position) -> dict:
    label, colour, symbol = NODE_STYLES[node.type]
    in_play = node.status in ACTIVE_STATUSES
    style: dict = {
        "color": colour if in_play else OUT_OF_PLAY,
        "borderColor": colour,
        "borderWidth": 1.5,
        "opacity": 1.0,
    }
    # Clues and secrets the party hasn't uncovered yet, and places it hasn't seen.
    if not node.discovered and node.type != "hero":
        style.update(opacity=0.35, borderType="dashed")
    if node.key:
        style.update(borderColor=GOLD, borderWidth=3)
    if node.revealable:
        style.update(shadowBlur=25, shadowColor=GOLD, opacity=1.0)
    if node.changed:
        style.update(borderColor=WHITE, borderWidth=3)

    name = node.name
    if not in_play:
        name = ("✝ " if node.status == "dead" else "✕ ") + name
    if node.party_here:
        name = "📍 " + name
    if node.improvised:
        name += " ✦"
    return {
        "id": node.id,
        "name": name,
        "value": label + (f" · {node.status}" if node.status else ""),
        "x": position[0] * 500,
        "y": position[1] * 500,
        "category": NODE_TYPES.index(node.type),
        "symbol": symbol,
        "symbolSize": NODE_SIZES.get(node.type, 16) + (6 if node.changed else 0),
        "itemStyle": style,
        "label": {"fontWeight": "bold" if node.changed else "normal"},
    }


def _edge_colour(relation: str, value: str | None) -> str:
    if relation == "attitude":
        return ATTITUDE_COLOURS.get(value or "", "#9a9a9a")
    return EDGE_COLOURS.get(relation, "#8a8a8a")


def _status_line(view: GraphView) -> str:
    names = {n.id: n.name for n in view.nodes}
    parts = []
    if view.party_location:
        parts.append(f"Party at {names.get(view.party_location, '?')}")
    revealable = [n.name for n in view.nodes if n.revealable]
    if revealable:
        parts.append("Revealable: " + "; ".join(revealable))
    parts.append("Ending allowed" if view.ending_allowed else "Ending blocked")
    if view.stuck:
        parts.append("Stuck: no clue in 3 scenes")
    return " · ".join(parts)


def _signature(graph: WorldGraph, scene_count: int) -> tuple[int, ...]:
    """Changes whenever a turn changes the graph or adds a scene."""
    return (len(graph.nodes), len(graph.facts), graph.latest_scene(), scene_count)


def _render_turn_log(box, scene: int, lines: list[LogLine]) -> None:
    """The turn log of one scene: its summary, then each decision about the graph."""
    box.clear()
    with box:
        ui.label(f"Turn log · scene {scene}").classes("text-h6 fantasy-text-gold")
        if not lines:
            ui.label("Nothing recorded for this scene.").classes("fantasy-text-muted")
        for line in lines:
            icon, colour = LOG_STYLES[line.kind]
            if line.kind == "context":
                with ui.expansion(f"{icon} WORLD STATE given to the game master"):
                    ui.label(line.text).classes("text-xs font-mono whitespace-pre-wrap")
                continue
            ui.label(f"{icon} {line.text}").classes("text-sm").style(f"color: {colour}")


def _render_empty_state() -> None:
    with ui.column().classes("gap-2 p-4"):
        ui.label("This game has no story graph yet.").classes("text-lg")
        ui.label(
            "The scenario's graph is copied in when the opening scene is generated."
        ).classes("fantasy-text-muted")
        ui.link("Open the sample adventure's graph", "/debug/graph", new_tab=True)
