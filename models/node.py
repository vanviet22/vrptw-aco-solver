class Node:
    def __init__(self, id, x, y, demand, ready_time, due_time, service_time):
        self.id = id     # Id khách
        self.x = x      # tọa độ x
        self.y = y      # tọa độ y
        self.demand = demand  # nhu cầu của khách
        self.ready_time = ready_time  # thời gian sẵn sàng của khách
        self.due_time = due_time    # thời gian kết thúc của khách
        self.service_time = service_time  # thời gian phục vụ khách
    def __str__(self):
        return f"Node(id={self.id}, x={self.x}, y={self.y}, demand={self.demand}, ready_time={self.ready_time}, due_time={self.due_time}, service_time={self.service_time})"