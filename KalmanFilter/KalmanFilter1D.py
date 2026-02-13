import numpy as np
import matplotlib.pyplot as plt
class KalmanFilter:
    def __init__(self, F, H, Q, R, P, x):
        """
        Khởi tạo Kalman Filter
        :param F: Ma trận chuyển trạng thái (State Transition Matrix)
        :param H: Ma trận đo lường (Measurement Matrix)
        :param Q: Ma trận hiệp phương sai nhiễu quá trình (Process Noise Covariance)
        :param R: Ma trận hiệp phương sai nhiễu đo lường (Measurement Noise Covariance)
        :param P: Ma trận hiệp phương sai sai số ước lượng ban đầu (Estimate Error Covariance)
        :param x: Trạng thái ban đầu (Initial State)
        """
        self.F = F
        self.H = H
        self.Q = Q
        self.R = R
        self.P = P
        self.x = x

    def predict(self):
        """Bước Dự đoán (Predict)"""
        # 1. Ngoại suy trạng thái
        # x = F * x
        self.x = self.F @ self.x

        # 2. Ngoại suy độ không đảm bảo (covariance)
        # P = F * P * F.T + Q
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z):
        """Bước Cập nhật (Update) với dữ liệu đo mới z"""
        # 1. Tính toán phần dư (Measurement Residual)
        # y = z - H * x
        y = z - self.H @ self.x

        # 2. Tính toán độ không đảm bảo của phép đo
        # S = H * P * H.T + R
        S = self.H @ self.P @ self.H.T + self.R

        # 3. Tính toán Kalman Gain (K)
        # K = P * H.T * S^-1
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # 4. Cập nhật trạng thái ước lượng
        # x = x + K * y
        self.x = self.x + K @ y

        # 5. Cập nhật ma trận hiệp phương sai P
        # P = (I - K * H) * P
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ self.H) @ self.P

        return self.x


# --- CẤU HÌNH VÀ CHẠY THỬ ---

# 1. Định nghĩa các ma trận cho bài toán theo dõi vị trí và vận tốc (1D)
dt = 1.0  # Bước thời gian

# Ma trận chuyển trạng thái (Physics model): x_new = x + v*dt, v_new = v
F = np.array([[1, dt],
              [0, 1]])

# Ma trận đo lường: Chỉ đo được vị trí, không đo được vận tốc
H = np.array([[1, 0]])

# Nhiễu quá trình (Process Noise) - Sai số của mô hình vật lý
Q = np.array([[0.05, 0.05],
              [0.05, 0.05]])

# Nhiễu đo lường (Measurement Noise) - Sai số của cảm biến
R = np.array([[5]])  # Giả sử cảm biến sai số khá lớn

# Trạng thái ban đầu: [Vị trí = 0, Vận tốc = 0]
x = np.array([[0],
              [0]])

# Độ không đảm bảo ban đầu (Initial Covariance)
P = np.array([[100, 0],
              [0, 100]])  # Ban đầu ta rất không chắc chắn về vị trí và vận tốc

# Khởi tạo bộ lọc
kf = KalmanFilter(F=F, H=H, Q=Q, R=R, P=P, x=x)

# --- TẠO DỮ LIỆU GIẢ LẬP ---
true_velocity = 2
num_steps = 50
true_positions = []
measurements = []
kalman_estimates = []

current_pos = 0
for i in range(num_steps):
    # Di chuyển vật thể thật
    current_pos += true_velocity
    true_positions.append(current_pos)

    # Tạo dữ liệu đo đạc (có cộng thêm nhiễu ngẫu nhiên)
    noise = np.random.normal(0, 4)  # Nhiễu chuẩn, sigma=4
    z = np.array([[current_pos + noise]])
    measurements.append(z[0, 0])

    # --- CHẠY KALMAN FILTER ---
    kf.predict()  # Bước 1: Dự đoán vị trí tiếp theo dựa trên vận tốc hiện tại
    est = kf.update(z)  # Bước 2: Sửa lỗi dự đoán bằng dữ liệu đo mới (z)

    kalman_estimates.append(est[0, 0])

# --- VẼ BIỂU ĐỒ ---
plt.figure(figsize=(10, 6))
plt.plot(true_positions, label='Vị trí thực (True Value)', linestyle='--')
plt.scatter(range(num_steps), measurements, color='red', label='Dữ liệu đo (Sensor Noise)', s=15)
plt.plot(kalman_estimates, label='Kalman Filter (Ước lượng)', color='green', linewidth=2)
plt.title('Minh họa Kalman Filter Tracking 1D')
plt.xlabel('Thời gian')
plt.ylabel('Vị trí')
plt.legend()
plt.grid(True)
plt.show()