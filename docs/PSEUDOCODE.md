# Algorithm Pseudocode

## 1. Heap-Based Dijkstra (Adjacency List + Binary Min-Heap)

```text
ALGORITHM Dijkstra_SSSP(AdjList, V, source, target = NONE)
INPUT:
  AdjList[0..V-1]: list of (neighbor v, weight w >= 0) pairs
  source: integer vertex in [0, V-1]
  target: optional destination vertex for early termination
OUTPUT:
  dist[0..V-1]: shortest travel minutes from source
  parent[0..V-1]: predecessor vertex on shortest path

1.  FOR u <- 0 TO V - 1 DO
2.      dist[u] <- INFINITY
3.      parent[u] <- NULL
4.  END FOR
5.  dist[source] <- 0
6.  H <- empty binary min-heap
7.  HEAP_PUSH(H, (0, source))

8.  WHILE H is not empty DO
9.      (d_u, u) <- HEAP_POP(H)
10.     IF d_u > dist[u] THEN
11.         CONTINUE
12.     END IF
13.     IF target != NONE AND u == target THEN
14.         BREAK
15.     END IF
16.     FOR EACH (v, w) IN AdjList[u] DO
17.         candidate <- d_u + w
18.         IF candidate < dist[v] THEN
19.             dist[v] <- candidate
20.             parent[v] <- u
21.             HEAP_PUSH(H, (candidate, v))
22.         END IF
23.     END FOR
24. END WHILE
25. RETURN (dist, parent)
```

### Dijkstra Path Reconstruction

```text
ALGORITHM Reconstruct_Dijkstra_Path(parent, dist, source, target)
1. IF dist[target] == INFINITY THEN
2.     RETURN NULL
3. END IF
4. path <- empty list
5. curr <- target
6. WHILE curr != NULL DO
7.     APPEND curr TO path
8.     IF curr == source THEN BREAK
9.     curr <- parent[curr]
10. END WHILE
11. REVERSE(path)
12. RETURN path
```

## 2. Floyd-Warshall All-Pairs Shortest Paths

```text
ALGORITHM Floyd_Warshall(AdjMatrix, V)
INPUT:
  AdjMatrix[0..V-1][0..V-1]: edge weight w >= 0, 0 on diagonal, INFINITY if no edge
OUTPUT:
  dist[0..V-1][0..V-1]: all-pairs shortest travel minutes
  next_hop[0..V-1][0..V-1]: first hop matrix for O(L) path reconstruction

1.  COPY AdjMatrix INTO dist
2.  ALLOCATE next_hop[0..V-1][0..V-1] filled with NULL
3.  FOR i <- 0 TO V - 1 DO
4.      FOR j <- 0 TO V - 1 DO
5.          IF i == j THEN
6.              dist[i][j] <- 0
7.              next_hop[i][j] <- i
8.          ELSE IF dist[i][j] < INFINITY THEN
9.              next_hop[i][j] <- j
10.         END IF
11.     END FOR
12. END FOR

13. FOR k <- 0 TO V - 1 DO
14.     FOR i <- 0 TO V - 1 DO
15.         IF dist[i][k] == INFINITY THEN
16.             CONTINUE
17.         END IF
18.         FOR j <- 0 TO V - 1 DO
19.             candidate <- dist[i][k] + dist[k][j]
20.             IF candidate < dist[i][j] THEN
21.                 dist[i][j] <- candidate
22.                 next_hop[i][j] <- next_hop[i][k]
23.             END IF
24.         END FOR
25.     END FOR
26. END FOR
27. RETURN (dist, next_hop)
```

### Floyd-Warshall Path Reconstruction

```text
ALGORITHM Reconstruct_Floyd_Path(dist, next_hop, source, target)
1. IF dist[source][target] == INFINITY OR next_hop[source][target] == NULL THEN
2.     RETURN NULL
3. END IF
4. IF source == target THEN
5.     RETURN [source]
6. END IF
7. path <- [source]
8. curr <- source
9. WHILE curr != target DO
10.    curr <- next_hop[curr][target]
11.    APPEND curr TO path
12. END WHILE
13. RETURN path
```

## 3. Emergency Ambulance Two-Leg Dispatch Workflow

```text
ALGORITHM Dispatch_Ambulance(G, Stations, Hospitals, incident, require_hospital)
1.  best_station <- NULL
2.  best_leg1 <- INFINITY
3.  FOR EACH s IN Stations DO
4.      d1 <- Shortest_Distance(G, s, incident)
5.      IF d1 < best_leg1 THEN
6.          best_leg1 <- d1
7.          best_station <- s
8.      END IF
9.  END FOR
10. IF best_leg1 == INFINITY THEN
11.     RETURN (UNREACHABLE_INCIDENT, INFINITY, NULL)
12. END IF
13. IF NOT require_hospital THEN
14.     RETURN (FEASIBLE, best_leg1, Path(best_station, incident))
15. END IF

16. best_hospital <- NULL
17. best_leg2 <- INFINITY
18. FOR EACH h IN Hospitals DO
19.     d2 <- Shortest_Distance(G, incident, h)
20.     IF d2 < best_leg2 THEN
21.         best_leg2 <- d2
22.         best_hospital <- h
23.     END IF
24. END FOR
25. IF best_leg2 == INFINITY THEN
26.     RETURN (UNREACHABLE_HOSPITAL, INFINITY, NULL)
27. END IF
28. combined <- Concatenate(Path(best_station, incident), Path(incident, best_hospital))
29. RETURN (FEASIBLE, best_leg1 + best_leg2, combined)
```
