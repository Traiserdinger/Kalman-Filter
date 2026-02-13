import numpy as np
import matplotlib.pyplot as plt


# --- Dùng lại Class KalmanFilter (Giữ nguyên logic cũ) ---
class KalmanFilter:
    def __init__(self, F, H, Q, R, P, x):
        self.F = F
        self.H = H
        self.Q = Q
        self.R = R
        self.P = P
        self.x = x

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z):
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ self.H) @ self.P
        return self.x


# --- CẤU HÌNH CHO 2D ---
dt = 1.0

# 1. Ma trận chuyển trạng thái (4x4)
# x' = x + vx*dt
# y' = y + vy*dt
# vx' = vx
# vy' = vy
F = np.array([[1, 0, dt, 0],
              [0, 1, 0, dt],
              [0, 0, 1, 0],
              [0, 0, 0, 1]])

# 2. Ma trận đo lường (2x4)
# Chúng ta chỉ đo được vị trí x và y
H = np.array([[1, 0, 0, 0],
              [0, 1, 0, 0]])

# 3. Nhiễu quá trình (4x4)
# Giả sử nhiễu nhỏ cho cả vị trí và vận tốc
Q = np.eye(4) * 0.1

# 4. Nhiễu đo lường (2x2)
# Cảm biến GPS có sai số, ví dụ sai số khoảng 10 đơn vị
R = np.eye(2) * 10

# 5. Trạng thái ban đầu [x=0, y=0, vx=0, vy=0]
x_init = np.array([[0], [0], [0], [0]])

# 6. Độ không đảm bảo ban đầu (4x4)
P = np.eye(4) * 100

kf = KalmanFilter(F, H, Q, R, P, x_init)

# --- GIẢ LẬP DỮ LIỆU CHUYỂN ĐỘNG TRÒN ---
# Tạo một quỹ đạo vòng tròn để test
num_steps = 100
true_x = []
true_y = []
measurements = []
kalman_est_x = []
kalman_est_y = []

for i in range(num_steps):
    # Tạo chuyển động thật (Hình tròn)
    angle = 0.1 * i
    radius = 50
    rx = radius * np.cos(angle)
    ry = radius * np.sin(angle)

    true_x.append(rx)
    true_y.append(ry)

    # Tạo dữ liệu đo (Cộng thêm nhiễu random vào tọa độ x, y)
    noise_x = np.random.normal(0, 5)
    noise_y = np.random.normal(0, 5)
    mx = rx + noise_x
    my = ry + noise_y

    z = np.array([[mx], [my]])  # Vector đo lường (2x1)
    measurements.append((mx, my))

    # --- CHẠY KALMAN ---
    kf.predict()
    est = kf.update(z)

    # Lưu kết quả ước lượng (x và y nằm ở hàng 0 và 1 của state)
    kalman_est_x.append(est[0, 0])
    kalman_est_y.append(est[1, 0])

# --- VẼ ĐỒ THỊ 2D (X vs Y) ---
plt.figure(figsize=(8, 8))
plt.plot(true_x, true_y, linestyle='--', label='Quỹ đạo thật', color='black')

# Tách dữ liệu đo để vẽ
meas_x = [m[0] for m in measurements]
meas_y = [m[1] for m in measurements]
plt.scatter(meas_x, meas_y, color='red', s=10, label='Đo đạc (GPS Nhiễu)')

plt.plot(kalman_est_x, kalman_est_y, color='green', linewidth=3, label='Kalman Filter')

plt.title('Kalman Filter Tracking 2D')
plt.xlabel('Tọa độ X')
plt.ylabel('Tọa độ Y')
plt.legend()
plt.grid(True)
plt.axis('equal')  # Giữ tỉ lệ khung hình vuông
plt.show()