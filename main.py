import os
import json
import csv
import time
import random
import matplotlib.pyplot as plt
from utils.data_loader import load_solomon_data
from core.aco_solver import ACO

def plot_routes(nodes, best_solution, save_path):
    plt.figure(figsize=(10, 8))
    depot = nodes[0]
    plt.plot(depot.x, depot.y, 'rs', markersize=10, label='Depot', zorder=5)
    x_coords = [node.x for node in nodes[1:]]
    y_coords = [node.y for node in nodes[1:]]
    plt.plot(x_coords, y_coords, 'bo', markersize=4, label='Customers')
    colors = plt.cm.tab20.colors
    for i, route in enumerate(best_solution):
        route_x = [nodes[node_id].x for node_id in route]
        route_y = [nodes[node_id].y for node_id in route]
        plt.plot(route_x, route_y, '-', color=colors[i % len(colors)],
                 linewidth=1.5, alpha=0.7)
    plt.title(f'VRP Routes (Vehicles: {len(best_solution)})')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()



# ACO config profiles
# quick: nhanh hon, nhung quality thap hon quality
# balanced: can bang giua thoi gian va quality
# quality: tot nhat trong benchmark hien tai tren c102
ACO_PROFILES = {
    "quick": {
        "num_ants": 20,
        "max_iter": 10,
        "alpha": 1.0,
        "beta": 3.0,
        "rho": 0.2,
        "q0": 0.90,
        "taumin": 0.01,
        "taumax": 10.0,
        "max_no_improve": 10,
        "all_ant_local_search": False,
        "seed": 0,
    },
    "balanced": {
        "num_ants": 30,
        "max_iter": 12,
        "alpha": 1.0,
        "beta": 2.5,
        "rho": 0.10,
        "q0": 0.85,
        "taumin": 0.01,
        "taumax": 10.0,
        "max_no_improve": 10,
        "all_ant_local_search": False,
        "seed": 0,
    },
    "quality": {
        "num_ants": 40,
        "max_iter": 50,
        "alpha": 1.0,
        "beta": 2.5,
        "rho": 0.10,
        "q0": 0.85,
        "taumin": 0.01,
        "taumax": 10.0,
        "max_no_improve": 20,
        "all_ant_local_search": False,
        "seed": 0,
    },
}

ACTIVE_ACO_PROFILE = "quality"
ACO_PARAMS = ACO_PROFILES[ACTIVE_ACO_PROFILE].copy()
RESULT_CSV_FIELDS = [
    "Instance",
    "ACO_Vehicles",
    "BKS_Vehicles",
    "Gap_Vehicles",
    "ACO_Distance",
    "BKS_Distance",
    "Gap_Distance_%",
    "Time_s",
]
ACO_FAMILY_OVERRIDES = {
    "C": {
        "instance_family": "C",
        "beta": 2.5,
        "rho": 0.10,
        "q0": 0.85,
        "candidate_list_size": 20,
        "greedy_strategy": "finish_time",
        "pheromone_seed_boost": 2.0,
        "stagnation_blend": 0.50,
        "heuristic_weights": {
            "distance": 1.0,
            "wait": 1.0,
            "return": 1.0,
            "urgency": 1.0,
            "saving": 1.0,
            "window": 0.20,
            "isolation": 0.10,
        },
    },
    "R": {
        "instance_family": "R",
        "beta": 2.15,
        "rho": 0.11,
        "q0": 0.72,
        "max_no_improve": 22,
        "candidate_list_size": 32,
        "greedy_strategy": "heuristic",
        "pheromone_seed_boost": 1.35,
        "stagnation_blend": 0.56,
        "heuristic_weights": {
            "distance": 0.90,
            "wait": 0.95,
            "return": 0.50,
            "urgency": 1.25,
            "saving": 0.55,
            "window": 0.55,
            "isolation": 0.35,
        },
    },
    "RC": {
        "instance_family": "RC",
        "beta": 2.20,
        "rho": 0.11,
        "q0": 0.75,
        "max_no_improve": 22,
        "candidate_list_size": 28,
        "greedy_strategy": "heuristic",
        "pheromone_seed_boost": 1.55,
        "stagnation_blend": 0.54,
        "heuristic_weights": {
            "distance": 0.95,
            "wait": 0.95,
            "return": 0.60,
            "urgency": 1.20,
            "saving": 0.65,
            "window": 0.50,
            "isolation": 0.30,
        },
    },
}


def get_instance_family(instance_name):
    name = instance_name.upper()
    if name.startswith("RC"):
        return "RC"
    if name.startswith("R"):
        return "R"
    return "C"


def build_aco_params(instance_name):
    family = get_instance_family(instance_name)
    params = ACO_PARAMS.copy()
    params.update(ACO_FAMILY_OVERRIDES[family])
    return params


def create_aco_solver(nodes, num_vehicles, capacity, instance_name, verbose=True):
    params = build_aco_params(instance_name)
    random.seed(params["seed"])
    aco = ACO(
        nodes,
        num_vehicles,
        params["num_ants"],
        params["max_iter"],
        params["alpha"],
        params["beta"],
        params["rho"],
        params["q0"],
        capacity,
        params["taumin"],
        params["taumax"],
        params["all_ant_local_search"],
        instance_family=params["instance_family"],
        heuristic_weights=params["heuristic_weights"],
        candidate_list_size=params["candidate_list_size"],
        greedy_strategy=params["greedy_strategy"],
        pheromone_seed_boost=params["pheromone_seed_boost"],
        stagnation_blend=params["stagnation_blend"],
        verbose=verbose,
    )
    return aco, params


def ensure_result_csv_schema(csv_path):
    if not os.path.exists(csv_path):
        return

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    if not rows:
        return

    if rows[0] == RESULT_CSV_FIELDS:
        return

    normalized_rows = []
    for row in rows[1:]:
        if not row or not any(cell.strip() for cell in row):
            continue
        normalized_rows.append(
            {
                field: row[idx].strip() if idx < len(row) else ""
                for idx, field in enumerate(RESULT_CSV_FIELDS)
            }
        )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(normalized_rows)

def run_single_instance(filepath):
    print(f"Đang đọc dữ liệu từ: {filepath}...")
    nodes, num_vehicles, capacity = load_solomon_data(filepath)
    print(f"Đã load {len(nodes)-1} khách hàng | Capacity: {capacity} | Max vehicles: {num_vehicles}")
    instance_name = os.path.splitext(os.path.basename(filepath))[0].upper()
    aco, p = create_aco_solver(nodes, num_vehicles, capacity, instance_name)
    print(
        f"ACO profile: {ACTIVE_ACO_PROFILE} | family={p['instance_family']} | "
        f"ants={p['num_ants']} | iter={p['max_iter']} | beta={p['beta']} | "
        f"rho={p['rho']} | q0={p['q0']} | cl={p['candidate_list_size']} | "
        f"seed={p['seed']}"
    )

    print("\n--- BẮT ĐẦU CHẠY ACO ---")
    t0 = time.time()
    best_solution, best_distance = aco.solve(max_no_improve=p["max_no_improve"])
    elapsed = time.time() - t0

    print("\n===== KẾT QUẢ =====")
    if best_solution:
        print(f"Số xe sử dụng : {len(best_solution)}")
        print(f"Tổng quãng đường: {best_distance:.2f}")
        print(f"Thời gian chạy : {elapsed:.1f}s")
        save_path = "single_instance_result.png"
        plot_routes(nodes, best_solution, save_path)
        print(f"Đã lưu ảnh tại : {save_path}")
    else:
        print("Không tìm được nghiệm khả thi")


def load_completed_instances(csv_path):
    completed = set()
    if not os.path.exists(csv_path):
        return completed
    with open(csv_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            instance_name = row.get("Instance")
            if instance_name:
                completed.add(instance_name)
    return completed


def append_result_to_csv(csv_path, result):
    file_exists = os.path.exists(csv_path)
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(result)


def evaluate_all_instances(data_folder, bks_json_path,
                           output_csv_path, image_output_folder):
    try:
        with open(bks_json_path, 'r') as f:
            bks_data = json.load(f)
    except FileNotFoundError:
        print("Không tìm thấy file BKS")
        return

    os.makedirs(image_output_folder, exist_ok=True)
    ensure_result_csv_schema(output_csv_path)
    completed_instances = load_completed_instances(output_csv_path)
    print(f"Đã chạy trước đó: {len(completed_instances)} instance\n")
    print(f"ACO profile base: {ACTIVE_ACO_PROFILE} | family tuning: C/R/RC")

    # Header bảng 
    print(f"{'Instance':<10} | {'ACO_V':<6} | {'BKS_V':<6} | "
          f"{'GapV':<6} | {'ACO_D':<10} | {'BKS_D':<10} | "
          f"{'GapD%':<8} | {'Time(s)':<8}")
    print("-" * 80)

    total_gap_d = 0.0
    total_gap_v = 0
    count = 0

    for filename in sorted(os.listdir(data_folder)):
        if not filename.endswith(".txt"):
            continue

        instance_name = filename.split('.')[0].upper()
        if instance_name not in bks_data:
            continue
        if instance_name in completed_instances:
            print(f"Skip {instance_name}")
            continue

        filepath = os.path.join(data_folder, filename)
        nodes, num_vehicles, capacity = load_solomon_data(filepath)
        aco, p = create_aco_solver(nodes, num_vehicles, capacity, instance_name)

        t0 = time.time()
        best_solution, best_distance = aco.solve(max_no_improve=p["max_no_improve"])
        elapsed = round(time.time() - t0, 1)

        if best_solution:
            aco_v   = len(best_solution)
            aco_d   = round(best_distance, 2)
            bks_v   = bks_data[instance_name]['vehicles']
            bks_d   = bks_data[instance_name]['distance']
            gap_v   = aco_v - bks_v                            
            gap_d   = round(((aco_d - bks_d) / bks_d) * 100, 2)

            total_gap_d += gap_d
            total_gap_v += gap_v
            count += 1

            # Màu cảnh báo nếu vượt quá nhiều xe
            flag = " !" if gap_v > 2 else "  "
            print(f"{instance_name:<10} | {aco_v:<6} | {bks_v:<6} | "
                  f"{gap_v:+d}{flag:<4} | {aco_d:<10} | {bks_d:<10} | "
                  f"{gap_d:<8} | {elapsed:<8}")

            result = {
                "Instance"     : instance_name,
                "ACO_Vehicles" : aco_v,
                "BKS_Vehicles" : bks_v,
                "Gap_Vehicles" : gap_v,
                "ACO_Distance" : aco_d,
                "BKS_Distance" : bks_d,
                "Gap_Distance_%": gap_d,
                "Time_s"       : elapsed,
            }
            append_result_to_csv(output_csv_path, result)

            image_path = os.path.join(image_output_folder, f"{instance_name}.png")
            plot_routes(nodes, best_solution, image_path)
        else:
            print(f"{instance_name:<10} | Không tìm được nghiệm")

    # Tổng kết
    if count > 0:
        print("-" * 80)
        print(f"Trung bình Gap Distance: {total_gap_d/count:.2f}% | "
              f"Trung bình Gap Vehicles: {total_gap_v/count:.2f} xe | "
              f"Số instance: {count}")
    print("\nHoàn tất chạy batch!")


if __name__ == "__main__":
    evaluate_all_instances(
        data_folder="data/solomon-100/In",
        bks_json_path="data/data_evaluate/sintef_bks_100.json",
        output_csv_path="output_evaluate/bang_danh_gia_ACO.csv",
        image_output_folder="output_evaluate/img"
    )
    # run_single_instance(filepath="data/solomon-100/In/r101.txt")
    # run_single_instance(filepath="data/solomon-100/In/r102.txt")
