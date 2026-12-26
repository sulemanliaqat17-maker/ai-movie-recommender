

from collections import deque
import heapq


def build_movie_graph(df):
    
    graph = {}
    
    # Group movies by genre
    genre_groups = df.groupby("genre")["movie_id"].apply(list).to_dict()
    
    # For each movie, connect it to all other movies in the same genre
    for movie_id in df["movie_id"].values:
        graph[movie_id] = []
    
    for genre, movie_ids in genre_groups.items():
        for i, mid in enumerate(movie_ids):
            # Connect to other movies in same genre (exclude self)
            neighbors = [m for m in movie_ids if m != mid]
            graph[mid].extend(neighbors)
    
    print(f"[Search] Built movie graph with {len(graph)} nodes")
    return graph


def bfs_search(graph, start_id, goal_ids):
    
    # Track visited nodes and exploration order
    visited = set()
    explored_order = []
    queue = deque([start_id])
    visited.add(start_id)
    
    while queue:
        current = queue.popleft()
        explored_order.append(current)
        
        # Check if we found all goals
        if goal_ids and set(explored_order) >= set(goal_ids):
            break
        
        # Add unvisited neighbors to the queue
        for neighbor in graph.get(current, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    
    print(f"[Search] BFS explored {len(explored_order)} movies starting from movie {start_id}")
    return explored_order


def dfs_search(graph, start_id, goal_ids):
    
    # Track visited nodes and exploration order
    visited = set()
    explored_order = []
    stack = [start_id]
    
    while stack:
        current = stack.pop()
        
        if current in visited:
            continue
        
        visited.add(current)
        explored_order.append(current)
        
        # Check if we found all goals
        if goal_ids and set(explored_order) >= set(goal_ids):
            break
        
        # Add unvisited neighbors to the stack (reversed for consistent order)
        for neighbor in reversed(graph.get(current, [])):
            if neighbor not in visited:
                stack.append(neighbor)
    
    print(f"[Search] DFS explored {len(explored_order)} movies starting from movie {start_id}")
    return explored_order


def astar_search(graph, start_id, heuristic_scores):
    
    visited = set()
    explored_order = []
    
    # Priority queue: (negative_score, movie_id) - negative because heapq is a min-heap
    start_score = heuristic_scores.get(start_id, 0)
    frontier = [(-start_score, start_id)]
    
    while frontier:
        neg_score, current = heapq.heappop(frontier)
        
        if current in visited:
            continue
        
        visited.add(current)
        explored_order.append(current)
        
        # Add unvisited neighbors with their heuristic scores
        for neighbor in graph.get(current, []):
            if neighbor not in visited:
                score = heuristic_scores.get(neighbor, 0)
                heapq.heappush(frontier, (-score, neighbor))
    
    print(f"[Search] A* explored {len(explored_order)} movies starting from movie {start_id}")
    return explored_order


# Allow running this file directly for testing
if __name__ == "__main__":
    # Simple test with a small graph
    test_graph = {
        1: [2, 3],
        2: [1, 4],
        3: [1, 5],
        4: [2],
        5: [3]
    }
    
    print("BFS:", bfs_search(test_graph, 1, {5}))
    print("DFS:", dfs_search(test_graph, 1, {5}))
    print("A*:", astar_search(test_graph, 1, {1: 0.5, 2: 0.8, 3: 0.3, 4: 0.9, 5: 0.7}))
