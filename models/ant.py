class Ant:
    def __init__(self, capacity): 
        self.capacity = capacity # sức chứa của xe
        self.routes = [] # danh sách các tuyến đường đã đi qua
        self.current_route = [0] # tuyến đường hiện tại, bắt đầu từ depot (node 0)
        self.current_load = 0 # tải trọng hiện tại của xe
        self.current_time = 0 # thời gian hiện tại của xe
        self.total_distance = 0 # tổng quãng đường đã đi
        self.visited = set() # tập hợp các node(khách hàng) đã thăm