import numpy as np

def f1(x, y):
    return x**2 + x*y - 10

def f2(x, y):
    return y + 3*x*y**2 - 57

def g1B(x, y):
    val = 10 - x*y
    if val < 0:
        return np.nan
    return np.sqrt(val)

def g2B(x, y):
    val = (57 - y) / (3*x)
    if val < 0:
        return np.nan
    return np.sqrt(val)

def fixed_point_jacobi(x0, y0, eps=1e-6, max_iter=100):
    print("\n=== Iterasi Titik Tetap (Jacobi, g1B & g2B) ===")
    for i in range(max_iter):
        x1 = g1B(x0, y0)
        y1 = g2B(x0, y0)
        if np.isnan(x1) or np.isnan(y1):
            print(f"Iterasi {i+1}: Divergen (nilai imajiner muncul)")
            break
        err = np.sqrt((x1 - x0)**2 + (y1 - y0)**2)
        print(f"Iter {i+1:3d}: x={x1:10.6f}, y={y1:10.6f}, error={err:.2e}")
        if err < eps:
            print("Konvergen.")
            break
        x0, y0 = x1, y1
    return x1, y1, i+1

def fixed_point_seidel(x0, y0, eps=1e-6, max_iter=100):
    print("\n=== Iterasi Titik Tetap (Seidel, g1B & g2B) ===")
    for i in range(max_iter):
        x1 = g1B(x0, y0)
        y1 = g2B(x1, y0)  
        if np.isnan(x1) or np.isnan(y1):
            print(f"Iterasi {i+1}: Divergen (nilai imajiner muncul)")
            break
        err = np.sqrt((x1 - x0)**2 + (y1 - y0)**2)
        print(f"Iter {i+1:3d}: x={x1:10.6f}, y={y1:10.6f}, error={err:.2e}")
        if err < eps:
            print("Konvergen.")
            break
        x0, y0 = x1, y1
    return x1, y1, i+1

def newton_raphson(x0, y0, eps=1e-6, max_iter=50):
    print("\n=== Newton-Raphson ===")
    for i in range(max_iter):
        J = np.array([
            [2*x0 + y0, x0],
            [3*y0**2, 1 + 6*x0*y0]
        ])
        F = np.array([f1(x0, y0), f2(x0, y0)])
        try:
            delta = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            print("Jacobian singular!")
            break
        x1, y1 = x0 + delta[0], y0 + delta[1]
        err = np.sqrt(delta[0]**2 + delta[1]**2)
        print(f"Iter {i+1:3d}: x={x1:10.6f}, y={y1:10.6f}, error={err:.2e}")
        if err < eps:
            print("Konvergen.")
            break
        x0, y0 = x1, y1
    return x1, y1, i+1

def broyden_method(x0, y0, eps=1e-6, max_iter=50):
    print("\n=== Secant (Broyden) ===")
    X = np.array([x0, y0])
    B = np.eye(2)
    F = np.array([f1(*X), f2(*X)])

    for i in range(max_iter):
        try:
            s = -np.linalg.solve(B, F)
        except np.linalg.LinAlgError:
            print(f"Matrix singular di iterasi {i}")
            break
        X_new = X + s
        F_new = np.array([f1(*X_new), f2(*X_new)])
        y = F_new - F
        B = B + np.outer((y - B @ s), s) / (s @ s)
        err = np.linalg.norm(s)
        print(f"Iter {i+1:3d}: x={X_new[0]:10.6f}, y={X_new[1]:10.6f}, error={err:.2e}")
        if err < eps:
            print("Konvergen.")
            break
        X, F = X_new, F_new
    return X_new[0], X_new[1], i+1

if __name__ == "__main__":
    x0, y0 = 1.5, 3.5
    eps = 1e-6

    xJ, yJ, nJ = fixed_point_jacobi(x0, y0, eps)
    xS, yS, nS = fixed_point_seidel(x0, y0, eps)
    xN, yN, nN = newton_raphson(x0, y0, eps)
    xB, yB, nB = broyden_method(x0, y0, eps)

    print("\n=== RINGKASAN HASIL ===")
    print(f"Jacobi          : x={xJ:.6f}, y={yJ:.6f}, iter={nJ}")
    print(f"Seidel          : x={xS:.6f}, y={yS:.6f}, iter={nS}")
    print(f"Newton-Raphson  : x={xN:.6f}, y={yN:.6f}, iter={nN}")
    print(f"Broyden (Secant): x={xB:.6f}, y={yB:.6f}, iter={nB}")
