# load dữ liệu từ file data và chuyển thành các đối tượng Node
from models.node import Node

def load_solomon_data(filepath):
    """
    Hàm đọc file dữ liệu Solomon và trả về danh sách đối tượng Node
    cùng tải trong xe.
    """
    nodes = []
    capacity = 0
    with open(filepath, 'r') as file:
        lines = file.readlines()
    flag_read_customers = False
    depot_read = False
    for i, line in enumerate(lines):
        parts = line.split()  # tách dòng

        if not parts:
            continue
        # dựa vào format của file dữ liệu solomon để lấy trọng tải xe
        if "VEHICLE" in line:
            data_line = lines[i + 2].split()
            num_vehicles = int(data_line[0])  # đọc số lượng xe
            capacity = int(data_line[1])  # đọc tải trọng xe

        # đánh dấu flag đọc
        elif "CUST" in line and "NO." in line:
            flag_read_customers = True
            continue

        # trích xuất dữ liệu
        if flag_read_customers:
            try:
                id_val = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])
                demand = float(parts[3])
                ready_time = float(parts[4])
                due_time = float(parts[5])
                service_time = float(parts[6])

                if not depot_read:
                    # Depot là id=0
                    depot = Node(0, x, y, 0, ready_time, due_time, service_time)
                    nodes.append(depot)
                    depot_read = True
                else:
                    node = Node(id_val, x, y, demand, ready_time, due_time, service_time)
                    nodes.append(node)
            except (ValueError, IndexError):
                continue
    return nodes, num_vehicles, capacity