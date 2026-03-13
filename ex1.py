# ex1.py -- Implementation of the WateringProblem for the assignment
import search
import ex1_check
import utils
import collections

# Student ID for submission
id = ["214453821"]


class WateringProblem(search.Problem):
    """
    Final Admissible & Optimized Implementation of the Watering Problem.

    Key Features:
    1. Static Analysis: Uses Multi-Source BFS to pre-compute true grid distances
       (respecting walls) for both Taps and Plants.
    2. Admissibility: A* heuristic uses a strict lower-bound logic (Max-Min Bottleneck).
    3. Caching: Aggressive caching of action strings, heuristic values, and BFS maps.
    4. Single-Agent Optimization: Strict pruning in 'successor' when only one robot exists.
    """

    def __init__(self, initial):
        """
        Constructor. Initializes the problem and performs static pre-computation.
        """
        # 1. Handle State Packing
        if isinstance(initial, dict):
            packed = self.pack_state_from_dict(initial)
            super(WateringProblem, self).__init__(packed)
        else:
            super(WateringProblem, self).__init__(initial)

        # Unpack initial layout once for static analysis
        size, walls, taps, plants, robots = self.unpack_state_fast(self.initial)
        self.rows, self.cols = size
        self.walls = set(walls)  # Use set for O(1) lookups
        self.tap_locations = [t[0] for t in taps]

        # 2. Pre-compute BFS Maps (True Grid Distances)

        # A. Tap Maps: Distance from EACH tap to any cell
        self.dist_from_tap = {}
        for tap_pos in self.tap_locations:
            self.dist_from_tap[tap_pos] = self._compute_bfs_map([tap_pos])

        # B. Plant Maps: Distance from each plant to any cell
        self.dist_to_plant = {}

        for p in plants:
            p_pos = p[0]
            # Compute full BFS map for this specific plant
            self.dist_to_plant[p_pos] = self._compute_bfs_map([p_pos])

        # 3. Action String Cache
        self.action_cache = {}
        robot_ids = [r[0] for r in robots]
        for rid in robot_ids:
            for move in ["UP", "DOWN", "LEFT", "RIGHT"]:
                self.action_cache[(move, rid)] = f"{move}{{{rid}}}"
            self.action_cache[("LOAD", rid)] = f"LOAD{{{rid}}}"
            self.action_cache[("POUR", rid)] = f"POUR{{{rid}}}"

        # 4. Heuristic Memoization Cache
        self.h_cache = {}

    def _compute_bfs_map(self, start_points):
        """
        Runs Multi-Source BFS from a list of points to find min distance to any cell.
        Returns a dict: {(r,c): distance}
        """
        dist_map = {}
        queue = collections.deque()

        # Initialize sources
        for r, c in start_points:
            dist_map[(r, c)] = 0
            queue.append((r, c, 0))

        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

        while queue:
            r, c, d = queue.popleft()
            nd = d + 1
            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    if (nr, nc) not in self.walls:
                        if (nr, nc) not in dist_map:
                            dist_map[(nr, nc)] = nd
                            queue.append((nr, nc, nd))
        return dist_map

    # ---------------- Packing Helpers ----------------

    @staticmethod
    def pack_state(size, walls, taps, plants, robots):
        """Safe packer: sorts components to ensure unique hash."""
        return (
            tuple(size),
            frozenset(walls),
            tuple(sorted(taps.items())),
            tuple(sorted(plants.items())),
            tuple(sorted(robots.items()))
        )

    @staticmethod
    def pack_state_fast(size, walls, taps, plants, robots_tuple):
        """Fast packer for successor (assumes components are valid)."""
        return (size, walls, taps, plants, robots_tuple)

    @staticmethod
    def pack_state_from_dict(d):
        size = tuple(d["Size"])
        walls = set(d.get("Walls", set()))
        taps = dict(d.get("Taps", {}))
        plants = dict(d.get("Plants", {}))
        robots = dict(d.get("Robots", {}))
        return WateringProblem.pack_state(size, walls, taps, plants, robots)

    @staticmethod
    def unpack_state_fast(state):
        return state[0], state[1], state[2], state[3], state[4]

    @staticmethod
    def unpack_state_to_dicts(state):
        """Unpacks to dicts for easier modification in successor generation."""
        return state[0], state[1], dict(state[2]), dict(state[3]), state[4]

    # ---------------- Successor Function ----------------

    def successor(self, state):
        """
        Generates legal successor states.
        Includes optimization for Single-Robot cases to prune redundant branches.
        """
        size, walls, taps, plants, robots = self.unpack_state_to_dicts(state)
        N, M = size
        successors = []
        raw_robots_tuple = state[4]

        # --- OPTIMIZATION: Single Robot Pruning ---
        # If there is only 1 robot, no blocking can occur.
        # We can force optimal local actions (POUR/LOAD) and skip movement.
        if len(raw_robots_tuple) == 1:
            rid, (ri, rj, rload, rcap) = raw_robots_tuple[0]

            # 1. Strict POUR: If on plant and needs water -> Just POUR.
            if (ri, rj) in plants:
                plant_rem = plants[(ri, rj)]
                if plant_rem > 0 and rload > 0:
                    new_plants = plants.copy()
                    new_plants[(ri, rj)] = plant_rem - 1
                    new_robot_tuple = ((rid, (ri, rj, rload - 1, rcap)),)

                    next_state = self.pack_state_fast(size, walls, state[2],
                                                      tuple(sorted(new_plants.items())),
                                                      new_robot_tuple)
                    act = self.action_cache.get(("POUR", rid), f"POUR{{{rid}}}")
                    return [(act, next_state)]  # Prune everything else

            # 2. Strict LOAD: If on tap, have space, and system needs water -> Just LOAD.
            if (ri, rj) in taps:
                tap_rem = taps[(ri, rj)]
                if tap_rem > 0 and rload < rcap:
                    # Check global deficit to ensure we actually need water
                    total_need = sum(p[1] for p in state[3])
                    if total_need > rload:
                        new_taps = taps.copy()
                        new_taps[(ri, rj)] = tap_rem - 1
                        new_robot_tuple = ((rid, (ri, rj, rload + 1, rcap)),)

                        next_state = self.pack_state_fast(size, walls,
                                                          tuple(sorted(new_taps.items())),
                                                          state[3],
                                                          new_robot_tuple)
                        act = self.action_cache.get(("LOAD", rid), f"LOAD{{{rid}}}")
                        return [(act, next_state)]  # Prune everything else

        # --- General Case (Multi-Robot or Moving Single Robot) ---

        # Pre-calculate occupied positions for collision checks
        occupied = set()
        for r in raw_robots_tuple:
            occupied.add((r[1][0], r[1][1]))

        for i, (rid, (ri, rj, rload, rcap)) in enumerate(raw_robots_tuple):

            # 1. Resource Actions (POUR / LOAD)
            if (ri, rj) in plants:
                plant_rem = plants[(ri, rj)]
                if plant_rem > 0 and rload > 0:
                    new_plants = plants.copy()
                    new_plants[(ri, rj)] = plant_rem - 1
                    new_robots_list = list(raw_robots_tuple)
                    new_robots_list[i] = (rid, (ri, rj, rload - 1, rcap))

                    next_state = self.pack_state_fast(size, walls, state[2],
                                                      tuple(sorted(new_plants.items())),
                                                      tuple(new_robots_list))
                    act = self.action_cache.get(("POUR", rid), f"POUR{{{rid}}}")
                    successors.append((act, next_state))

            if (ri, rj) in taps:
                tap_rem = taps[(ri, rj)]
                if tap_rem > 0 and rload < rcap:
                    new_taps = taps.copy()
                    new_taps[(ri, rj)] = tap_rem - 1
                    new_robots_list = list(raw_robots_tuple)
                    new_robots_list[i] = (rid, (ri, rj, rload + 1, rcap))

                    next_state = self.pack_state_fast(size, walls,
                                                      tuple(sorted(new_taps.items())),
                                                      state[3],
                                                      tuple(new_robots_list))
                    act = self.action_cache.get(("LOAD", rid), f"LOAD{{{rid}}}")
                    successors.append((act, next_state))

            # 2. Movement Actions
            moves = [("UP", -1, 0), ("DOWN", 1, 0), ("LEFT", 0, -1), ("RIGHT", 0, 1)]
            for m_name, dr, dc in moves:
                ni, nj = ri + dr, rj + dc
                if 0 <= ni < N and 0 <= nj < M:
                    if (ni, nj) not in walls:
                        if (ni, nj) not in occupied or (ni, nj) == (ri, rj):
                            new_robots_list = list(raw_robots_tuple)
                            new_robots_list[i] = (rid, (ni, nj, rload, rcap))
                            next_state = self.pack_state_fast(size, walls, state[2], state[3],
                                                              tuple(new_robots_list))
                            act = self.action_cache.get((m_name, rid), f"{m_name}{{{rid}}}")
                            successors.append((act, next_state))
        return successors

    # ---------------- Goal Test ----------------

    def goal_test(self, state):
        for p in state[3]:
            if p[1] > 0: return False
        return True

    # ---------------- Heuristics ----------------

    def h_astar(self, node):
        """
        Admissible Heuristic for A*.

        Calculates a strictly optimistic lower bound:
        h(n) = Base_Cost + Bottleneck_Cost

        1. Base_Cost: Mandatory ticks for POUR/LOAD actions.
        2. Bottleneck_Cost (Max-Min): The problem duration is lower-bounded
           by the time it takes to service the single most difficult plant.

           For each plant, we calculate the MIN cost for ANY robot to reach it:
           - If Robot has water: Uses BFS Grid Distance (Robot -> Plant).
           - If Robot empty: Uses Min(BFS(Robot->Tap) + BFS(Tap->Plant)) over all taps.
             This provides a TIGHT and ADMISSIBLE lower bound.
        """
        plants_tup = node.state[3]
        robots_tup = node.state[4]

        # Memoization check
        key = (plants_tup, robots_tup)
        if key in self.h_cache:
            return self.h_cache[key]

        # 1. Base Cost (Mandatory Actions)
        total_plant_need = 0
        for p in plants_tup:
            total_plant_need += p[1]

        if total_plant_need == 0:
            return 0

        current_robot_inventory = 0
        loaded_robots_pos = []
        empty_robots_pos = []

        for r in robots_tup:
            # r is (rid, (ri, rj, load, cap))
            props = r[1]
            load = props[2]
            current_robot_inventory += load
            if load > 0:
                loaded_robots_pos.append((props[0], props[1]))
            else:
                empty_robots_pos.append((props[0], props[1]))

        water_deficit = max(0, total_plant_need - current_robot_inventory)
        base_cost = total_plant_need + water_deficit

        # 2. Bottleneck Delivery Cost
        max_min_dist = 0.0

        for p in plants_tup:
            if p[1] <= 0: continue

            pr, pc = p[0]

            # Find the best possible robot assignment for this plant
            min_dist_to_this_plant = 100000.0

            # Option A: Loaded Robots (Using TRUE Grid Distance from BFS map)
            plant_bfs_map = self.dist_to_plant.get((pr, pc), {})

            for rr, rc in loaded_robots_pos:
                d = plant_bfs_map.get((rr, rc), float('inf'))
                if d < min_dist_to_this_plant:
                    min_dist_to_this_plant = d

            # Option B: Empty Robots (via Tap), must go: Robot -> Tap -> Plant.
            for rr, rc in empty_robots_pos:
                best_trip = float('inf')
                for t_pos, dist_map in self.dist_from_tap.items():
                    d_r_t = dist_map.get((rr, rc), float('inf'))
                    d_t_p = dist_map.get((pr, pc), float('inf'))
                    total = d_r_t + d_t_p
                    if total < best_trip:
                        best_trip = total

                if best_trip < min_dist_to_this_plant:
                    min_dist_to_this_plant = best_trip

            # Update Global Bottleneck
            if min_dist_to_this_plant != 100000.0:
                if min_dist_to_this_plant > max_min_dist:
                    max_min_dist = min_dist_to_this_plant

        h_val = base_cost + max_min_dist
        self.h_cache[key] = h_val
        return h_val

    def h_gbfs(self, node):
        """
        Fast Greedy Heuristic (Focused).
        """
        _, _, taps, plants, robots = self.unpack_state_fast(node.state)

        active_plants_count = 0
        min_immediate_cost = 100000.0
        has_taps = bool(taps)

        # Separate robots for faster iteration
        loaded_robots = []
        empty_robots = []
        for r in robots:
            if r[1][2] > 0:
                loaded_robots.append((r[1][0], r[1][1]))
            else:
                empty_robots.append((r[1][0], r[1][1]))

        for p in plants:
            if p[1] <= 0: continue

            active_plants_count += 1
            pr, pc = p[0]

            # 1. Check Loaded Robots
            for rr, rc in loaded_robots:
                cost = abs(rr - pr) + abs(rc - pc)
                if cost < min_immediate_cost:
                    min_immediate_cost = cost

            # 2. Check Empty Robots (Robot -> Tap -> Plant)
            if min_immediate_cost > 0 and has_taps:
                for rr, rc in empty_robots:
                    best_trip = float('inf')
                    for t_pos, dist_map in self.dist_from_tap.items():
                        d_r_t = dist_map.get((rr, rc), float('inf'))
                        d_t_p = dist_map.get((pr, pc), float('inf'))
                        total = d_r_t + d_t_p
                        if total < best_trip:
                            best_trip = total

                    if best_trip < min_immediate_cost:
                        min_immediate_cost = best_trip

        if active_plants_count == 0:
            return 0

        # Heuristic = Distance + Penalty
        return float(min_immediate_cost + (active_plants_count * 100.0))


def create_watering_problem(problem):
    """Factory function to create the problem instance."""
    return WateringProblem(problem)


if __name__ == '__main__':
    ex1_check.main()