import matplotlib.pyplot as plt
import networkx as nx

# Konstanta

ALPHA = 1.5  
BETA  = 0.5   
LOBBY_SIZE = 4  # Set ke 10 for buat 5v5 game, 4 untuk demo ini saja

TIER_BOUNDARIES = {
    "Bronze"  : (0,    999),
    "Silver"  : (1000, 1499),
    "Gold"    : (1500, 1999),
    "Platinum": (2000, 2499),
    "Diamond" : (2500, 9999),
}

# Sample Data  (8 players)

PLAYERS = [
    {"id": "P1", "MMR": 1620, "ping": 22,  "wait": 180},
    {"id": "P2", "MMR": 1580, "ping": 18,  "wait": 240},
    {"id": "P3", "MMR": 1700, "ping": 30,  "wait": 120},
    {"id": "P4", "MMR": 1650, "ping": 85,  "wait": 300},
    {"id": "P5", "MMR": 1560, "ping": 25,  "wait": 200},
    {"id": "P6", "MMR":  850, "ping": 20,  "wait":  90},
    {"id": "P7", "MMR": 2100, "ping": 15,  "wait": 150},
    {"id": "P8", "MMR": 1590, "ping": 28,  "wait": 160},
]

# Algorithm 1 — Tier Partition  [O(Q)]

def classify(queue):
    """
    Partition the player queue into equivalence classes by MMR tier.

    Args:
        queue (list[dict]): List of player dictionaries.

    Returns:
        dict: {tier_name: [player, ...]}
    """
    partition = {tier: [] for tier in TIER_BOUNDARIES}
    for player in queue:
        for tier, (lo, hi) in TIER_BOUNDARIES.items():
            if lo <= player["MMR"] <= hi:
                player["tier"] = tier
                partition[tier].append(player)
                break
    return partition


# Algorithm 2 — Build Weighted Graph  [O(|V|²)]


def edge_weight(pi, pj, alpha=ALPHA, beta=BETA):
    """
    Compute the compatibility weight between two players.

    w(i, j) = -alpha * |delta_ping| + beta * min(T_wait)
    """
    delta_ping = abs(pi["ping"] - pj["ping"])
    t_min      = min(pi["wait"], pj["wait"])
    return -alpha * delta_ping + beta * t_min


def build_graph(players):
    """
    Build a weighted compatibility graph for a set of players.

    Args:
        players (list[dict]): Players in the same tier.

    Returns:
        networkx.Graph: Weighted graph with edge attribute 'weight'.
    """
    G = nx.Graph()
    for p in players:
        G.add_node(p["id"], **p)

    for i in range(len(players)):
        for j in range(i + 1, len(players)):
            pi, pj = players[i], players[j]
            w = edge_weight(pi, pj)
            G.add_edge(pi["id"], pj["id"], weight=round(w, 2))

    return G



# Algorithm 3 — Greedy Clique Build  [O(N * |V|)]


def find_lobby(G, lobby_size=LOBBY_SIZE):
    """
    Select the best lobby using a greedy clique-building algorithm.

    Step 1: Compute Weighted Degree (WD) for each player.
    Step 2: Select the player with the highest WD as the seed.
    Step 3: Iteratively add the most compatible remaining player.

    Args:
        G (networkx.Graph): Weighted compatibility graph.
        lobby_size (int): Target number of players in the lobby.

    Returns:
        list[str]: Player IDs selected for the lobby.
        list[dict]: Iteration log for each selection step.
    """
    nodes = list(G.nodes())

    # Step 1: Weighted Degree
    wd = {}
    for v in nodes:
        wd[v] = sum(G[v][u]["weight"] for u in G.neighbors(v))

    # Step 2: Seed selection
    seed = max(nodes, key=lambda v: wd[v])
    lobby = [seed]
    log   = [{"iteration": 0, "added": seed, "reason": "Highest WD = {:.1f}".format(wd[seed]), "lobby": lobby[:]}]

    # Step 3: Greedy expansion
    while len(lobby) < lobby_size:
        candidates = [n for n in nodes if n not in lobby]
        if not candidates:
            break

        scores = {}
        for c in candidates:
            score = sum(
                G[c][m]["weight"] if G.has_edge(c, m) else -9999
                for m in lobby
            )
            scores[c] = round(score, 2)

        best = max(candidates, key=lambda c: scores[c])
        lobby.append(best)
        log.append({
            "iteration": len(lobby) - 1,
            "added"    : best,
            "reason"   : "Compatibility score = {:.1f}".format(scores[best]),
            "scores"   : scores.copy(),
            "lobby"    : lobby[:],
        })

    return lobby, log


# Visualisasi

def visualize(G, lobby, tier_name):
    
    # Draw the weighted graph, highlighting selected lobby players in red.
    
    pos    = nx.spring_layout(G, seed=42)
    colors = ["#E74C3C" if n in lobby else "#3498DB" for n in G.nodes()]
    labels = {n: n for n in G.nodes()}
    weights = nx.get_edge_attributes(G, "weight")

    plt.figure(figsize=(9, 6))
    plt.title(f"EPGC Matchmaking — {tier_name} Tier\n"
              f"Red = selected ({len(lobby)} players), Blue = excluded",
              fontsize=13)

    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=900)
    nx.draw_networkx_labels(G, pos, labels, font_color="white", font_size=11, font_weight="bold")
    nx.draw_networkx_edges(G, pos, width=1.2, alpha=0.5)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=weights, font_size=8)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig("epgc_graph.png", dpi=150)
    plt.show()
    print("\n[Graph saved as epgc_graph.png]")


# Main

def main():
    print("=" * 60)
    print("  EPGC MATCHMAKING SYSTEM")
    print("  Muhammad Rafi Insyan Syiham Abrar — 13525022")
    print("=" * 60)

    #Step 1: Classify
    partition = classify(PLAYERS)
    print("\n[Step 1] Equivalence Class Partition:")
    for tier, players in partition.items():
        if players:
            ids = [p["id"] for p in players]
            print(f"  [{tier}]: {ids}")

    #Step 2: Build graph for Gold tier
    target_tier = "Gold"
    tier_players = partition[target_tier]
    G = build_graph(tier_players)

    print(f"\n[Step 2] Weighted Graph — {target_tier} Tier:")
    print(f"  Nodes : {list(G.nodes())}")
    print(f"  Edges :")
    for u, v, d in sorted(G.edges(data=True), key=lambda x: -x[2]["weight"]):
        print(f"    {u} <-> {v}:  w = {d['weight']:>7.1f}")

    #Step 3: Greedy clique 
    lobby, log = find_lobby(G)

    print(f"\n[Step 3] Greedy Clique — Iteration Log:")
    for entry in log:
        it = entry["iteration"]
        if it == 0:
            print(f"  Iter {it} | Seed : {entry['added']}  ({entry['reason']})")
        else:
            scores_str = "  |  ".join(
                f"{k}={v:.1f}" for k, v in sorted(entry["scores"].items())
            )
            print(f"  Iter {it} | Add  : {entry['added']}  ({entry['reason']})")
            print(f"          | Scores: {scores_str}")

    # Hasil
    excluded = [p["id"] for p in tier_players if p["id"] not in lobby]
    total_w  = sum(
        G[u][v]["weight"]
        for u in lobby for v in lobby
        if u < v and G.has_edge(u, v)
    )

    print(f"\n{'='*60}")
    print(f"  LOBBY SELECTED  : {lobby}")
    print(f"  EXCLUDED        : {excluded}")
    print(f"  TOTAL WEIGHT    : {total_w:.1f}")
    print(f"{'='*60}")

    # visual
    visualize(G, lobby, target_tier)


if __name__ == "__main__":
    main()
