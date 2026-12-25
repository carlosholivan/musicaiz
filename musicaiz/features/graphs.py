from __future__ import annotations

from musicaiz._optional import LazyModule

plt = LazyModule("matplotlib.pyplot", "plots")
nx = LazyModule("networkx", "plots")


def musa_to_graph(musa_object) -> nx.graph:
    """Converts a Musa object into a Graph where nodes are
    the notes and edges are connections between notes.

    A similar symbolic music graph representation was introduced in:

    Jeong, D., Kwon, T., Kim, Y., & Nam, J. (2019, May).
    Graph neural network for music score data and modeling expressive piano performance.
    In International Conference on Machine Learning (pp. 3060-3070). PMLR.

    Parameters
    ----------
        musa_object

    Returns
    -------
        A graph with an edge between the notes that sound together (violet), which are the ones
        that start and end while another one sounds, and between consecutive notes (red).
        The method ``"gpelt"`` of ``segment`` finds the segments with these edges.
    """
    g = nx.Graph()
    for i, note in enumerate(musa_object.notes):
        g.add_node(i, pitch=note.pitch, velocity=note.velocity, start=note.start_ticks, end=note.end_ticks)
    nodes = list(g.nodes(data=True))

    # Add edges
    for i, node in enumerate(nodes):
        for j, next_node in enumerate(nodes):
            # the notes are sorted by their start, so the next note never starts before
            if i >= j:
                continue
            if next_node[1]["end"] <= node[1]["end"]:
                g.add_edge(i, j, weight=5, color="violet")
            elif j - i == 1:
                g.add_edge(i, j, weight=5, color="red")
    return g


def plot_graph(graph: nx.graph, show: bool = False):
    """Plots a graph with matplotlib.

    Args:
        graph: nx.graph
    """
    plt.figure(figsize=(50, 10), dpi=100)
    "Plots a networkx graph."
    pos = {i: (data["start"], data["pitch"]) for i, data in list(graph.nodes(data=True))}
    if nx.get_edge_attributes(graph, 'color') == {}:
        colors = ["violet" for _ in range(len(graph.edges()))]
    else:
        colors = nx.get_edge_attributes(graph, 'color').values()
    if nx.get_edge_attributes(graph, 'weight') == {}:
        weights = [1 for _ in range(len(graph.edges()))]
    else:
        weights = nx.get_edge_attributes(graph, 'weight').values()
    nx.draw(
        graph,
        pos,
        with_labels=True,
        edge_color=colors,
        width=list(weights),
        node_color='lightblue'
    )
    if show:
        plt.show()
