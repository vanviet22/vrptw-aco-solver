# 🚚 GIẢI BÀI TOÁN VRPTW BẰNG THUẬT TOÁN ACO

## 📖 Giới thiệu

Đề tài tập trung giải bài toán:

👉 **Vehicle Routing Problem with Time Windows (VRPTW)**
bằng thuật toán **Ant Colony Optimization (ACO)**.

Mục tiêu:

* Tối ưu số lượng xe sử dụng
* Giảm tổng quãng đường di chuyển
* Đảm bảo ràng buộc thời gian giao hàng

---

## 🧠 Bài toán VRPTW

VRPTW là bài toán định tuyến xe với các ràng buộc:

* 🚚 Mỗi xe xuất phát từ depot
* 📦 Khách hàng có:

  * Nhu cầu (demand)
  * Thời gian phục vụ (service time)
  * Khoảng thời gian phục vụ (time window)
* ⛔ Không được vi phạm:

  * Sức chứa xe
  * Thời gian giao hàng

---

## 🐜 Thuật toán ACO

Thuật toán mô phỏng hành vi tìm đường của đàn kiến:

* 🧭 Kiến xây dựng lời giải (route)
* 🧪 Sử dụng:

  * **Pheromone (τ)** – kinh nghiệm
  * **Heuristic (η)** – khoảng cách
* 🔁 Cập nhật pheromone qua các vòng lặp

---

---
## Cải tiến đề xuất

1. Khởi tạo Pheromone bằng thuật toán tham lam (Greedy Initialization)
Thay vì khởi tạo pheromone ngẫu nhiên, hệ thống sử dụng thuật toán tham lam để tạo lời giải ban đầu:
  * Xây dựng route ban đầu hợp lệ
  * Ưu tiên khách hàng gần nhất và thỏa mãn ràng buộc
  * Sử dụng lời giải này để:Khởi tạo giá trị pheromone tốt hơn, Định hướng tìm kiếm ngay từ đầu
2. Heuristic cải tiến (Distance + Time-aware): Hàm heuristic không chỉ dựa trên khoảng cách mà còn tích hợp yếu tố thời gian, Xét đồng thời:
  *  Khoảng cách di chuyển :ưu tiên các khách hàng gần nhằm giảm tổng quãng đường.
  *  Thời gian chờ: giảm thiểu việc đến sớm gây lãng phí thời gian.
  *  Khoảng cách quay về depot: ưu tiên các khách hàng có khả năng kết thúc tuyến thuận lợi.
  *  Độ khẩn cấp: ưu tiên các khách hàng có thời gian đóng cửa sổ gần.
  *  Lợi ích ghép tuyến (saving): khuyến khích hình thành các cụm khách hàng hiệu quả.
  *  Độ rộng cửa sổ thời gian (window width): ưu tiên các khách hàng có time window hẹp.
  *  Mức độ cô lập (isolation): ưu tiên phục vụ sớm các khách hàng khó ghép tuyến.
3. Tăng cường Local Search (Cải thiện lời giải), các thuật toán được sử dụng:
   * **Relocate** là phép cải tiến nhằm tối ưu vị trí của một khách hàng trong lời giải. Ý tưởng chính là di chuyển một khách hàng từ vị trí hiện tại sang vị trí khác trong cùng tuyến hoặc sang một tuyến khác
   * **Swap** là phép cải tiến nhằm tối ưu thứ tự phục vụ bằng cách hoán đổi vị trí của hai khách hàng, có thể thuộc cùng tuyến hoặc khách tuyến.
   * **2-opt** là phép cải tiến nhằm rút ngắn quãng đường trong một tuyến bằng cách loại bỏ hai cạnh và nối lại theo cách khác.
   * **Route Elimination** là một phép cải tiến nhằm giảm số lượng tuyến xe trong lời giải.

---
## 🔄 Quy trình thuật toán

1. Khởi tạo pheromone
2. Mỗi kiến xây dựng lời giải:

   * Chọn khách hàng tiếp theo
   * Kiểm tra ràng buộc
3. Áp dụng **Local Search**:

   * Light Local Search (tất cả kiến): sử dụng relocate nhẹ và 2-opt với số lần lặp nhỏ
   * Full Local Search (elite/best): áp dụng đầy đủ toán tử
4. Cập nhật pheromone:

   * Bay hơi
   * Tăng cường lời giải tốt
5. Lặp lại đến khi hội tụ

---
## ⚙️ Cấu hình thuật toán

```python
num_ants = 40
max_iter = 50
alpha = 1.0
beta = 2.5
rho = 0.1
q0 = 0.85
taumin = 0.01
taumax = 10.0
```

## 📊 Đánh giá kết quả với BKS của SINTEF

Các tiêu chí:

* 🚚 Số lượng xe sử dụng
* 📏 Tổng quãng đường
* ⏱️ Thời gian chạy
* 📉 Gap so với nghiệm chuẩn

---

## 📈 Kết quả thực nghiệm
<img width="944" height="640" alt="image" src="https://github.com/user-attachments/assets/62dd7d4d-2a00-4212-8912-b95a29f67899" />
<img width="894" height="689" alt="image" src="https://github.com/user-attachments/assets/cd8da4c1-68fa-498b-a67e-7df901fdda13" />
* Tổng hợp kết quả trung bình theo từng nhóm dữ liệu:
  <img width="717" height="417" alt="image" src="https://github.com/user-attachments/assets/212e7d75-6842-4b66-b65c-a0b0db833aeb" />

* Đạt **Gap thấp** so với benchmark
* Tối ưu tốt số lượng xe
* Cải thiện nhờ Local Search
* Ổn định qua nhiều bộ dữ liệu (Solomon instances)

---

## 🛠️ Công nghệ sử dụng

* Python
* NumPy
* Pandas
* Matplotlib (visualization)
* Dataset Solomon

---

---

## ⚙️ Hướng dẫn chạy

### 1. Clone project

```bash
git clone https://github.com/vanviet22/vrptw-aco-solver.git
cd ACO_SOLVE_VRPTW
```

### 2. Chạy chương trình

```bash
python main.py
```

---

## 📌 Đóng góp chính

* Xây dựng thuật toán ACO cho VRPTW
* Cải tiến đề xuất khởi tạo pheromone, heuristic và kết hợp Local Search để cải thiện nghiệm
* Tối ưu tham số thuật toán
* Đánh giá trên bộ dữ liệu chuẩn

---


## 📚 Ghi chú

Đây là đồ án học phần phục vụ nghiên cứu và học tập.
