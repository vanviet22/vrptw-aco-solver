import math
import random

from models.ant import Ant


class ACO:
    def __init__(self, nodes, num_vehicles, num_ants=60, max_iter=300, 
                 alpha=1.0, beta=1.8, rho=0.1, q0=0.75, 
                 capacity=200, taumin=0.01, taumax=10,
                 all_ant_local_search=False, instance_family="C",
                 heuristic_weights=None, candidate_list_size=None,
                 greedy_strategy=None, pheromone_seed_boost=None,
                 stagnation_blend=None, verbose=True):
        self.nodes = nodes
        self.num_vehicles = num_vehicles
        self.num_ants = num_ants
        self.max_iter = max_iter
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q0 = q0          
        self.Q = 1.0
        self.capacity = capacity
        self.taumin = taumin
        self.taumax = taumax
        self.all_ant_local_search = all_ant_local_search
        self.instance_family = instance_family.upper()
        self.verbose = verbose
        self.num_nodes = len(nodes)
        self.distance_matrix = self.build_distance_matrix()
        self.customer_compatibility = self.build_customer_compatibility()
        self.heuristic_weights = self.resolve_heuristic_weights(heuristic_weights)
        self.candidate_list_size = self.resolve_candidate_list_size(candidate_list_size)
        self.greedy_strategy = greedy_strategy or self.default_greedy_strategy()
        self.pheromone_seed_boost = (
            pheromone_seed_boost
            if pheromone_seed_boost is not None
            else self.default_pheromone_seed_boost()
        )
        self.stagnation_blend = (
            stagnation_blend
            if stagnation_blend is not None
            else self.default_stagnation_blend()
        )
        self.pheromone = self.initialize_pheromone_smartly()
        self.best_solution = None
        self.best_distance = float('inf')
        self.best_num_vehicles = float('inf')

    def euclidean_distance(self, node1, node2):
        return math.sqrt((node1.x - node2.x)**2 + (node1.y - node2.y)**2)

    def build_distance_matrix(self):
        dist = [[0.0] * self.num_nodes for _ in range(self.num_nodes)]
        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                if i != j:
                    dist[i][j] = self.euclidean_distance(self.nodes[i], self.nodes[j])
        return dist

    def resolve_heuristic_weights(self, heuristic_weights):
        defaults = {
            "C": {
                "distance": 1.0,
                "wait": 1.0,
                "return": 1.0,
                "urgency": 1.0,
                "saving": 1.0,
                "window": 0.20,
                "isolation": 0.10,
            },
            "R": {
                "distance": 0.90,
                "wait": 0.95,
                "return": 0.50,
                "urgency": 1.25,
                "saving": 0.55,
                "window": 0.55,
                "isolation": 0.35,
            },
            "RC": {
                "distance": 0.95,
                "wait": 0.95,
                "return": 0.60,
                "urgency": 1.20,
                "saving": 0.65,
                "window": 0.50,
                "isolation": 0.30,
            },
        }
        weights = defaults.get(self.instance_family, defaults["RC"]).copy()
        if heuristic_weights:
            weights.update(heuristic_weights)
        return weights

    def resolve_candidate_list_size(self, candidate_list_size):
        if candidate_list_size is not None:
            return min(max(1, candidate_list_size), self.num_nodes - 1)

        base_size = max(8, int(math.sqrt(self.num_nodes)) * 2)
        family_caps = {
            "C": 20,
            "R": 32,
            "RC": 28,
        }
        family_cap = family_caps.get(self.instance_family, 24)
        return min(family_cap, max(base_size, family_cap // 2), self.num_nodes - 1)

    def default_greedy_strategy(self):
        if self.instance_family == "C":
            return "finish_time"
        return "heuristic"

    def default_pheromone_seed_boost(self):
        boosts = {
            "C": 2.0,
            "R": 1.35,
            "RC": 1.55,
        }
        return boosts.get(self.instance_family, 1.5)

    def default_stagnation_blend(self):
        blends = {
            "C": 0.50,
            "R": 0.56,
            "RC": 0.54,
        }
        return blends.get(self.instance_family, 0.55)

    def build_customer_compatibility(self):
        compatibility = [0] * self.num_nodes
        depot_due_time = self.nodes[0].due_time

        for i in range(1, self.num_nodes):
            node_i = self.nodes[i]
            earliest_arrival = self.distance_matrix[0][i]
            earliest_start = max(earliest_arrival, node_i.ready_time)
            if earliest_start > node_i.due_time:
                continue

            finish_i = earliest_start + node_i.service_time
            if finish_i + self.distance_matrix[i][0] > depot_due_time + 1e-5:
                continue

            count = 0
            for j in range(1, self.num_nodes):
                if i == j:
                    continue
                node_j = self.nodes[j]
                arrival_j = finish_i + self.distance_matrix[i][j]
                start_j = max(arrival_j, node_j.ready_time)
                if start_j > node_j.due_time:
                    continue
                if start_j + node_j.service_time + self.distance_matrix[j][0] > depot_due_time + 1e-5:
                    continue
                count += 1

            compatibility[i] = count

        return compatibility

    def calculate_heuristic(self, i, j, current_time):
        node_j = self.nodes[j]
        travel_distance = self.distance_matrix[i][j]
        arrival_time = current_time + travel_distance
        start_service = max(arrival_time, node_j.ready_time)

        if start_service > node_j.due_time:
            return 0.0

        wait_time = start_service - arrival_time
        slack_time = max(0.0, node_j.due_time - start_service)
        return_distance = self.distance_matrix[j][0]
        depot_saving = max(0.0, self.distance_matrix[i][0] + self.distance_matrix[0][j] - travel_distance)
        window_width = max(1.0, node_j.due_time - node_j.ready_time)
        compatibility = self.customer_compatibility[j]

        travel_term = 1.0 / (1.0 + travel_distance)
        wait_term = 1.0 / (1.0 + 0.15 * wait_time)
        return_term = 1.0 / (1.0 + 0.05 * return_distance)
        urgency_term = 1.0 + (1.0 / (1.0 + slack_time))
        saving_term = 1.0 + (depot_saving / (1.0 + travel_distance + return_distance))
        window_term = 1.0 + (1.0 / (1.0 + window_width))
        isolation_term = 1.0 + (1.0 / (1.0 + compatibility))

        return (
            (travel_term ** self.heuristic_weights["distance"])
            * (wait_term ** self.heuristic_weights["wait"])
            * (return_term ** self.heuristic_weights["return"])
            * (urgency_term ** self.heuristic_weights["urgency"])
            * (saving_term ** self.heuristic_weights["saving"])
            * (window_term ** self.heuristic_weights["window"])
            * (isolation_term ** self.heuristic_weights["isolation"])
        )

    def get_feasible_nodes(self, ant):
        """Phiên bản sửa: dùng FTS + nới lỏng return_time"""
        feasible = []
        current_idx = ant.current_route[-1]
        current_time = ant.current_time
        current_load = ant.current_load

        for j in range(1, self.num_nodes):
            if j in ant.visited:
                continue
            node_j = self.nodes[j]

            if current_load + node_j.demand > self.capacity:
                continue

            travel_time = self.distance_matrix[current_idx][j]
            arrival_time = current_time + travel_time
            start_service = max(arrival_time, node_j.ready_time)

            if start_service > node_j.due_time:
                continue

            finish_at_j = start_service + node_j.service_time

            # Nới lỏng return về depot
            return_time = finish_at_j + self.distance_matrix[j][0]
            if return_time > self.nodes[0].due_time + 1e-5:
                continue

            # Kiểm tra Forward Time Slack bằng cách tạm insert
            temp_route = ant.current_route + [j]
            _, _, fts = self.calculate_route_details(temp_route)
            if any(f < -1e-6 for f in fts):
                continue

            feasible.append(j)

        return feasible

    def select_next_node(self, ant, feasible_nodes):
        if not feasible_nodes:
            return None

        current_node = ant.current_route[-1]
        probs = []
        total = 0.0

        for node_id in feasible_nodes:
            tau = self.pheromone[current_node][node_id] ** self.alpha
            eta = self.calculate_heuristic(current_node, node_id, ant.current_time) ** self.beta
            value = tau * eta
            probs.append((node_id, value))
            total += value

        if len(probs) > self.candidate_list_size:
            probs.sort(key=lambda item: item[1], reverse=True)
            probs = probs[:self.candidate_list_size]
            total = sum(value for _, value in probs)

        if total == 0 or not probs:
            return random.choice(feasible_nodes) if feasible_nodes else None

        q = random.random()
        if q <= self.q0:
            return max(probs, key=lambda x: x[1])[0]

        # Roulette wheel
        r = random.random() * total
        s = 0.0
        for node_id, value in probs:
            s += value
            if r <= s:
                return node_id
        return probs[-1][0]

    def calculate_total_distance(self, routes):
        total = 0.0
        for route in routes:
            for i in range(len(route) - 1):
                total += self.distance_matrix[route[i]][route[i+1]]
        return total

    def deposit_pheromone(self, routes, distance, weight=1.0):
        if distance <= 0:
            return

        delta = weight * (self.Q / distance)
        for route in routes:
            for i in range(len(route) - 1):
                self.pheromone[route[i]][route[i+1]] += delta

    def update_pheromone(self, best_ant, no_improve_count=0):
        # Bay hơi toàn cục
        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                self.pheromone[i][j] *= (1 - self.rho)

        # Chỉ best ant được bồi đắp (ACS/MMAS style)
        iter_best_dist = self.calculate_total_distance(best_ant.routes)
        self.deposit_pheromone(best_ant.routes, iter_best_dist, weight=1.0)

        if self.best_solution is not None and self.best_distance < float('inf'):
            self.deposit_pheromone(self.best_solution, self.best_distance, weight=2.0)

        # MMAS adaptive: cập nhật taumax/taumin theo best solution hiện tại
        if self.best_distance > 1e-6:
            self.taumax = self.Q / (self.rho * self.best_distance)
            self.taumin = self.taumax / 50.0
        else:
            # fallback an toàn
            self.taumax = 1.0
            self.taumin = 0.01

        stagnation_threshold = max(4, min(10, self.max_iter // 3))
        if no_improve_count >= stagnation_threshold:
            tau_mid = 0.5 * (self.taumax + self.taumin)
            for i in range(self.num_nodes):
                for j in range(self.num_nodes):
                    self.pheromone[i][j] = (
                        (1.0 - self.stagnation_blend) * self.pheromone[i][j]
                        + self.stagnation_blend * tau_mid
                    )
            if self.best_solution is not None and self.best_distance < float('inf'):
                self.deposit_pheromone(self.best_solution, self.best_distance, weight=1.0)

        # Clip pheromone trong [taumin, taumax]
        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                self.pheromone[i][j] = max(self.taumin, min(self.taumax, self.pheromone[i][j]))

    def greedy_solution(self, strategy=None):
        strategy = strategy or self.greedy_strategy
        visited = set([0])
        routes = []
        current_route = [0]
        current_load = 0
        current_time = 0
        current_pos = 0

        while len(visited) < self.num_nodes:
            best_node = None
            best_time = float('inf')
            best_score = float('-inf')

            for node in self.nodes[1:]:
                if node.id not in visited:
                    if current_load + node.demand > self.capacity:
                        continue
                    travel_time = self.distance_matrix[current_pos][node.id]
                    arrival_time = current_time + travel_time
                    start_time = max(arrival_time, node.ready_time)
                    if start_time > node.due_time:
                        continue
                    finish_time = start_time + node.service_time
                    return_time = finish_time + self.distance_matrix[node.id][0]
                    if return_time > self.nodes[0].due_time:
                        continue

                    score = self.calculate_heuristic(current_pos, node.id, current_time)
                    if strategy == "heuristic":
                        if score > best_score:
                            best_score = score
                            best_time = finish_time
                            best_node = node
                    else:
                        if finish_time < best_time:
                            best_time = finish_time
                            best_node = node

            if best_node:
                current_route.append(best_node.id)
                current_load += best_node.demand
                current_time = best_time
                visited.add(best_node.id)
                current_pos = best_node.id
            else:
                current_route.append(0)
                routes.append(current_route)
                if current_pos == 0:
                    continue
                current_route = [0]
                current_load = 0
                current_time = 0
                current_pos = 0

        if current_route != [0] and current_route[-1] != 0:
            current_route.append(0)
            routes.append(current_route)
        return routes

    def select_greedy_seed_routes(self):
        strategies = [self.greedy_strategy]

        if self.instance_family in {"R", "RC"}:
            for alt_strategy in ("finish_time", "heuristic"):
                if alt_strategy not in strategies:
                    strategies.append(alt_strategy)

        candidates = []
        for strategy in strategies:
            routes = self.greedy_solution(strategy=strategy)
            candidates.append((len(routes), self.calculate_total_distance(routes), routes))

        _, _, best_routes = min(candidates, key=lambda item: (item[0], item[1]))
        return best_routes

    def initialize_pheromone_smartly(self):
        greedy_routes = self.select_greedy_seed_routes()
        greedy_dist = self.calculate_total_distance(greedy_routes)
        if greedy_dist > 0:
            tau0 = self.Q / (self.num_nodes * greedy_dist)
        else:
            tau0 = 1.0
        tau0 = max(self.taumin, min(self.taumax, tau0))
        pheromone = [[tau0] * self.num_nodes for _ in range(self.num_nodes)]
        # Boost các cạnh greedy
        boost = tau0 * self.pheromone_seed_boost
        for route in greedy_routes:
            for i in range(len(route) - 1):
                pheromone[route[i]][route[i+1]] = min(self.taumax, boost)
        return pheromone

    def local_search(self, ant):
        """Local search đầy đủ: dùng cho best ant — chất lượng cao."""
        self.relocate(ant)
        self.two_opt(ant)
        self.swap(ant)
        self.two_opt(ant)

    def refine_elite_ant(self, ant):
        rounds = 2 if self.instance_family in {"R", "RC"} else 1
        best_routes = self.copy_routes(ant.routes)
        best_key = (len(best_routes), self.calculate_total_distance(best_routes))

        for _ in range(rounds):
            ant.routes = self.copy_routes(best_routes)
            self.route_elimination(ant)
            self.local_search(ant)

            if not self.has_complete_customer_coverage(ant.routes):
                ant.routes = self.copy_routes(best_routes)
                continue

            candidate_key = (len(ant.routes), self.calculate_total_distance(ant.routes))
            if candidate_key < best_key:
                best_routes = self.copy_routes(ant.routes)
                best_key = candidate_key

        ant.routes = best_routes
        ant.total_distance = best_key[1]

    def light_local_search(self, ant):
        """
        Local search nhẹ: 1 lượt relocate duy nhất (không while, không swap).
        Dùng cho tất cả ant — cải thiện nhanh trước khi cập nhật pheromone.
        """
        for r1_idx in range(len(ant.routes)):
            route1 = ant.routes[r1_idx]
            if len(route1) <= 3:
                continue
            for i in range(1, len(route1) - 1):
                u_id = route1[i]
                u_node = self.nodes[u_id]
                new_route1 = route1[:i] + route1[i+1:]
                best_gain = 1e-6 
                best_move = None  

                for r2_idx in range(len(ant.routes)):
                    route2 = ant.routes[r2_idx] if r2_idx != r1_idx else new_route1

                    if r1_idx != r2_idx:
                        _, loads2, _ = self.calculate_route_details(route2)
                        if loads2[-1] + u_node.demand > self.capacity:
                            continue

                    for j in range(1, len(route2)):
                        if r1_idx == r2_idx and (j == i or j == i + 1):
                            continue

                        if r1_idx == r2_idx:
                            insert_pos = j if j < i else j - 1
                            temp = new_route1[:insert_pos] + [u_id] + new_route1[insert_pos:]
                            _, _, fts = self.calculate_route_details(temp)
                            if any(f < 0 for f in fts):
                                continue
                            gain = self.evaluate_route_distance(route1) - self.evaluate_route_distance(temp)
                            if gain > best_gain:
                                best_gain = gain
                                best_move = (r2_idx, j, temp, None)
                        else:
                            start2, _, fts2 = self.calculate_route_details(route2)
                            prev_node = self.nodes[route2[j-1]]
                            next_node = self.nodes[route2[j]]
                            t_arr = start2[j-1] + prev_node.service_time + self.distance_matrix[prev_node.id][u_id]
                            start_u = max(t_arr, u_node.ready_time)
                            if start_u > u_node.due_time:
                                continue
                            shift = (start_u + u_node.service_time +
                                     self.distance_matrix[u_id][next_node.id]) - start2[j]
                            if shift > fts2[j]:
                                continue
                            new_route2 = route2[:j] + [u_id] + route2[j:]
                            gain = (self.evaluate_route_distance(route1) +
                                    self.evaluate_route_distance(route2) -
                                    self.evaluate_route_distance(new_route1) -
                                    self.evaluate_route_distance(new_route2))
                            if gain > best_gain:
                                best_gain = gain
                                best_move = (r2_idx, j, new_route1, new_route2)

                if best_move:
                    r2_idx, _, nr1, nr2 = best_move
                    ant.routes[r1_idx] = nr1
                    if nr2 is not None:
                        ant.routes[r2_idx] = nr2
                        ant.routes = [r for r in ant.routes if len(r) > 2]
                    break

        self.two_opt(ant, first_improvement=True)

    def calculate_route_details(self, route):
        n = len(route)
        starts = [0.0] * n
        waits = [0.0] * n
        loads = [0.0] * n
        current_time = 0.0
        current_load = 0.0

        for i in range(1, n):
            prev_node = self.nodes[route[i-1]]
            curr_node = self.nodes[route[i]]
            travel_time = self.distance_matrix[prev_node.id][curr_node.id]
            arrival_time = current_time + travel_time
            starts[i] = max(arrival_time, curr_node.ready_time)
            waits[i] = max(0.0, curr_node.ready_time - arrival_time)
            current_time = starts[i] + curr_node.service_time
            current_load += curr_node.demand
            loads[i] = current_load

        # Forward Time Slack
        fts = [0.0] * n
        fts[-1] = self.nodes[route[-1]].due_time - starts[-1]
        for i in range(n - 2, -1, -1):
            local_slack = self.nodes[route[i]].due_time - starts[i]
            propagated_slack = fts[i+1] + waits[i+1]
            fts[i] = min(local_slack, propagated_slack)

        return starts, loads, fts

    def evaluate_route_distance(self, route):
        total = 0.0
        for i in range(len(route) - 1):
            total += self.distance_matrix[route[i]][route[i+1]]
        return total

    def is_route_feasible(self, route):
        if len(route) < 2 or route[0] != 0 or route[-1] != 0:
            return False

        _, loads, fts = self.calculate_route_details(route)
        if loads[-1] > self.capacity + 1e-6:
            return False

        return all(f >= -1e-6 for f in fts)

    def copy_routes(self, routes):
        return [route.copy() for route in routes]

    def has_complete_customer_coverage(self, routes):
        expected_customers = set(range(1, self.num_nodes))
        served_customers = []

        for route in routes:
            for node_id in route:
                if node_id != 0:
                    served_customers.append(node_id)

        return set(served_customers) == expected_customers and len(served_customers) == len(expected_customers)

    def two_opt_route(self, route, first_improvement=False):
        if len(route) <= 4:
            return route, False

        working_route = route.copy()
        improved = False
        searching = True

        while searching:
            searching = False
            base_distance = self.evaluate_route_distance(working_route)
            found_move = False

            for i in range(1, len(working_route) - 2):
                for k in range(i + 1, len(working_route) - 1):
                    candidate = (
                        working_route[:i]
                        + list(reversed(working_route[i:k + 1]))
                        + working_route[k + 1:]
                    )

                    if not self.is_route_feasible(candidate):
                        continue

                    candidate_distance = self.evaluate_route_distance(candidate)
                    if candidate_distance < base_distance - 1e-6:
                        working_route = candidate
                        improved = True
                        found_move = True
                        if not first_improvement:
                            searching = True
                        break

                if found_move:
                    break

        return working_route, improved

    def two_opt(self, ant, first_improvement=False):
        improved = False

        for route_idx, route in enumerate(ant.routes):
            new_route, route_improved = self.two_opt_route(route, first_improvement=first_improvement)
            if route_improved:
                ant.routes[route_idx] = new_route
                improved = True

        return improved

    def relocate(self, ant):
        improved = True
        while improved:
            improved = False
            for r1_idx in range(len(ant.routes)):
                route1 = ant.routes[r1_idx]
                if len(route1) <= 3:
                    continue
                for i in range(1, len(route1) - 1):
                    u_id = route1[i]
                    u_node = self.nodes[u_id]
                    new_route1 = route1[:i] + route1[i+1:]

                    for r2_idx in range(len(ant.routes)):
                        route2 = ant.routes[r2_idx] if r2_idx != r1_idx else new_route1

                        if r1_idx != r2_idx:
                            _, loads2, _ = self.calculate_route_details(route2)
                            if loads2[-1] + u_node.demand > self.capacity:
                                continue

                        for j in range(1, len(route2)):
                            if r1_idx == r2_idx and (j == i or j == i + 1):
                                continue

                            if r1_idx == r2_idx:
                                insert_pos = j if j < i else j - 1
                                temp = new_route1[:insert_pos] + [u_id] + new_route1[insert_pos:]
                                _, _, try_fts = self.calculate_route_details(temp)
                                if any(f < 0 for f in try_fts):
                                    continue
                                old_dist = self.evaluate_route_distance(route1)
                                new_dist = self.evaluate_route_distance(temp)
                                if new_dist < old_dist - 1e-6:
                                    ant.routes[r1_idx] = temp
                                    improved = True
                                    break
                            else:
                                start2, _, fts2 = self.calculate_route_details(route2)
                                prev_node = self.nodes[route2[j-1]]
                                next_node = self.nodes[route2[j]]
                                t_arr_u = start2[j-1] + prev_node.service_time + self.distance_matrix[prev_node.id][u_id]
                                start_u = max(t_arr_u, u_node.ready_time)
                                if start_u > u_node.due_time:
                                    continue
                                t_arr_next = start_u + u_node.service_time + self.distance_matrix[u_id][next_node.id]
                                shift = t_arr_next - start2[j]
                                if shift <= fts2[j]:
                                    new_route2 = route2[:j] + [u_id] + route2[j:]
                                    old_dist = self.evaluate_route_distance(route1) + self.evaluate_route_distance(route2)
                                    new_dist = self.evaluate_route_distance(new_route1) + self.evaluate_route_distance(new_route2)
                                    if new_dist < old_dist - 1e-6:
                                        ant.routes[r1_idx] = new_route1
                                        ant.routes[r2_idx] = new_route2
                                        ant.routes = [r for r in ant.routes if len(r) > 2]
                                        improved = True
                                        break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break

    def swap(self, ant):
        improved = True
        while improved:
            improved = False
            for r1_idx in range(len(ant.routes)):
                for r2_idx in range(r1_idx, len(ant.routes)):
                    route1 = ant.routes[r1_idx]
                    route2 = ant.routes[r2_idx]
                    for i in range(1, len(route1) - 1):
                        for j in range(1, len(route2) - 1):
                            if r1_idx == r2_idx and i >= j:
                                continue
                            u_id = route1[i]
                            v_id = route2[j]
                            u_node = self.nodes[u_id]
                            v_node = self.nodes[v_id]

                            if r1_idx != r2_idx:
                                _, loads1, _ = self.calculate_route_details(route1)
                                _, loads2, _ = self.calculate_route_details(route2)
                                if (loads1[-1] - u_node.demand + v_node.demand > self.capacity or
                                        loads2[-1] - v_node.demand + u_node.demand > self.capacity):
                                    continue

                            if r1_idx == r2_idx:
                                new_route1 = route1.copy()
                                new_route1[i], new_route1[j] = new_route1[j], new_route1[i]
                                _, _, fts1 = self.calculate_route_details(new_route1)
                                if any(f < 0 for f in fts1):
                                    continue
                                old_dist = self.evaluate_route_distance(route1)
                                new_dist = self.evaluate_route_distance(new_route1)
                            else:
                                new_route1 = route1.copy()
                                new_route2 = route2.copy()
                                new_route1[i] = v_id
                                new_route2[j] = u_id

                                _, _, fts1 = self.calculate_route_details(new_route1)
                                if any(f < 0 for f in fts1):
                                    continue
                                _, _, fts2 = self.calculate_route_details(new_route2)
                                if any(f < 0 for f in fts2):
                                    continue
                                old_dist = self.evaluate_route_distance(route1) + self.evaluate_route_distance(route2)
                                new_dist = self.evaluate_route_distance(new_route1) + self.evaluate_route_distance(new_route2)

                            if new_dist < old_dist - 1e-6:
                                ant.routes[r1_idx] = new_route1
                                if r1_idx != r2_idx:
                                    ant.routes[r2_idx] = new_route2
                                improved = True
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
    def route_elimination(self, ant):
        """
        Tiêu diệt tuyến ngắn: Ép khách sang tuyến khác nhưng chọn vị trí tối ưu
        để không làm đứt gãy cấu trúc cụm (clusters).
        """
        improved = True
        while improved:
            improved = False
            route_indices = list(range(len(ant.routes)))
            route_indices.sort(key=lambda i: len(ant.routes[i]))
            
            for r1_idx in route_indices:
                route1 = ant.routes[r1_idx]
                if len(route1) <= 2: 
                    continue
                
                customers_to_move = route1[1:-1]
                temp_routes = [r.copy() for r in ant.routes]
                success_all = True
                
                for u_id in customers_to_move:
                    u_node = self.nodes[u_id]
                    inserted = False
                    
                    best_cost = float('inf')
                    best_r2_idx = -1
                    best_temp_route = None
                    
                    for r2_idx in range(len(temp_routes)):
                        if r1_idx == r2_idx:
                            continue
                        
                        route2 = temp_routes[r2_idx]
                        if len(route2) <= 2: 
                            continue
                        
                        _, loads2, _ = self.calculate_route_details(route2)
                        if loads2[-1] + u_node.demand > self.capacity:
                            continue
                            
                        # Tìm vị trí chèn ít tốn kém khoảng cách nhất
                        for j in range(1, len(route2)):
                            temp = route2[:j] + [u_id] + route2[j:]
                            _, _, fts = self.calculate_route_details(temp)
                            
                            if not any(f < 0 for f in fts):
                                prev_n = route2[j-1]
                                next_n = route2[j]
                                # Tính độ dài tăng thêm (Insertion cost)
                                cost = self.distance_matrix[prev_n][u_id] + \
                                       self.distance_matrix[u_id][next_n] - \
                                       self.distance_matrix[prev_n][next_n]
                                
                                if cost < best_cost:
                                    best_cost = cost
                                    best_r2_idx = r2_idx
                                    best_temp_route = temp
                    
                    # Nếu tìm được chỗ chèn tốt nhất thì cập nhật
                    if best_r2_idx != -1:
                        temp_routes[best_r2_idx] = best_temp_route
                        inserted = True
                    else:
                        # NẾU KHÔNG CHÈN ĐƯỢC -> BÁO LỖI VÀ HỦY CHIẾN DỊCH XÓA TUYẾN
                        success_all = False
                        break 
                
                if success_all:
                    temp_routes[r1_idx] = [0, 0] 
                    ant.routes = [r for r in temp_routes if len(r) > 2]
                    improved = True
                    break          
    #  SOLVE
    def solve(self, max_no_improve=25):
        no_improve_count = 0

        for iteration in range(self.max_iter):
            prev_best_distance = self.best_distance
            ants = [Ant(self.capacity) for _ in range(self.num_ants)]

            for ant_idx, ant in enumerate(ants):
                unvisited = set(range(1, self.num_nodes))

                while unvisited:
                    feasible_nodes = self.get_feasible_nodes(ant)

                    if not feasible_nodes:
                        # Đóng route hiện tại
                        if ant.current_route and ant.current_route[-1] != 0:
                            ant.current_route.append(0)
                            ant.routes.append(ant.current_route.copy())

                        # Mở xe mới
                        ant.current_route = [0]
                        ant.current_load = 0.0
                        ant.current_time = 0.0

                        # Kiểm tra còn phục vụ được không
                        can_serve_any = any(
                            self.nodes[uid].demand <= self.capacity and
                            max(self.distance_matrix[0][uid], self.nodes[uid].ready_time) <= self.nodes[uid].due_time and
                            max(self.distance_matrix[0][uid], self.nodes[uid].ready_time) + self.nodes[uid].service_time +
                            self.distance_matrix[uid][0] <= self.nodes[0].due_time + 1e-5
                            for uid in unvisited
                        )

                        if not can_serve_any and unvisited:
                            ant.total_distance = float('inf')
                            break
                        continue

                    next_node = self.select_next_node(ant, feasible_nodes)
                    if next_node is None:
                        break

                    travel_time = self.distance_matrix[ant.current_route[-1]][next_node]
                    arrival_time = ant.current_time + travel_time
                    node_obj = self.nodes[next_node]

                    ant.current_time = max(arrival_time, node_obj.ready_time) + node_obj.service_time
                    ant.current_load += node_obj.demand
                    ant.current_route.append(next_node)
                    ant.visited.add(next_node)
                    unvisited.discard(next_node)

                # Đóng route cuối
                if ant.current_route and ant.current_route[-1] != 0:
                    ant.current_route.append(0)
                    ant.routes.append(ant.current_route.copy())

                if not unvisited:
                    ant.total_distance = self.calculate_total_distance(ant.routes)
                else:
                    ant.total_distance = float('inf')

            # Lọc ant hợp lệ
            valid_ants = [a for a in ants if a.total_distance < float('inf')]
            if not valid_ants:
                if self.verbose:
                    print(f"Iter {iteration+1}: No valid ants!")
                continue

            # Local search
            for ant in valid_ants:
                original_routes = self.copy_routes(ant.routes)
                self.route_elimination(ant)
                if self.all_ant_local_search:
                    self.local_search(ant)
                else:
                    self.light_local_search(ant)
                if not self.has_complete_customer_coverage(ant.routes):
                    ant.routes = original_routes
                ant.total_distance = self.calculate_total_distance(ant.routes)

            iter_best_ant = min(valid_ants, key=lambda a: (len(a.routes), a.total_distance))
            if not self.all_ant_local_search:
                self.refine_elite_ant(iter_best_ant)

            # Chọn best iteration
            iter_best_ant = min(valid_ants, key=lambda a: (len(a.routes), a.total_distance))
            num_v = len(iter_best_ant.routes)

            if (num_v < self.best_num_vehicles or 
                (num_v == self.best_num_vehicles and iter_best_ant.total_distance < self.best_distance)):
                self.best_distance = iter_best_ant.total_distance
                self.best_num_vehicles = num_v
                self.best_solution = [route.copy() for route in iter_best_ant.routes]

            if self.best_distance < prev_best_distance - 1e-4:
                no_improve_count = 0
            else:
                no_improve_count += 1

            self.update_pheromone(iter_best_ant, no_improve_count)

            valid_count = len(valid_ants)
            if self.verbose:
                print(f"Iter {iteration+1}/{self.max_iter} | "
                      f"Valid ants: {valid_count}/{self.num_ants} | "
                      f"Vehicles: {self.best_num_vehicles} | "
                      f"Distance: {self.best_distance:.2f} | "
                      f"No improve: {no_improve_count}/{max_no_improve}")

            if no_improve_count >= max_no_improve:
                if self.verbose:
                    print(f"[Early stop] Hoi tu tai vong {iteration+1}.")
                break

        return self.best_solution, self.best_distance
