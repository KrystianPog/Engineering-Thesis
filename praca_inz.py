import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
from typing import Callable
sns.set_style('whitegrid')


def forward_euler(u0: Callable[[list], list], c: float, D: float,
                  k: float, h: float, X: list, T: float) -> tuple:
    '''
    Metoda Eulera w przód do rozwiązywania cząstkowych równań różniczkowych.

    Parametry
    ----------
    u0 : Warunek początkowy u(x,0) zadany przez funkcję.
    c  : Dryf zadany przez float.
    D  : Diffusion zadana przez float.
    k  : Krok przestrzenny.
    h  : Krok czasowy.
    X  : Granice przestrzenne symulacji.
    T  : Czas końcowy symulacji.

    Zwraca:
    ----------
    x : Granica przestrzenna (t=0) siatki rozwiązań.
    t : Granica czasowa (x=min) siatki rozwiązań.
    u : Rozwiązanie w każdym punkcie zadanym przez siatkę o granicach x i t.
    '''

    x = np.arange(X[0], X[1] + k, k)
    t = np.arange(0, T + h, h)

    J = np.size(x)
    N = np.size(t)

    u = np.zeros((N, J), dtype=float)
    u[0, :] = u0(x)

    for n in range(N - 1):
        u[n + 1, 1:-1] = u[n, 1:-1] - c * h / k * (u[n, 1:-1] - u[n, :-2]) + \
                        0.5 * D * h / (k**2) * (u[n, 2:] - 2 * u[n, 1:-1] + u[n, :-2])

    return x, t, u


def backward_euler(u0: Callable[[list], list], c: float, D: float,
                   k: float, h: float, X: list, T: float) -> tuple:
    '''
    Metoda Eulera w tył do rozwiązywania cząstkowych równań różniczkowych.

    Parametry
    ----------
    u0 : Warunek początkowy u(x,0) zadany przez funkcję.
    c  : Dryf zadany przez float.
    D  : Diffusion zadana przez float.
    k  : Krok przestrzenny.
    h  : Krok czasowy.
    X  : Granice przestrzenne symulacji.
    T  : Czas końcowy symulacji.

    Zwraca:
    ----------
    x : Granica przestrzenna (t=0) siatki rozwiązań.
    t : Granica czasowa (x=min) siatki rozwiązań.
    u : Rozwiązanie w każdym punkcie zadanym przez siatkę o granicach x i t.
    '''

    x = np.arange(X[0], X[1] + k, k)
    t = np.arange(0, T + h, h)

    J = np.size(x)
    N = np.size(t)

    u = np.zeros((N, J), dtype=float)
    u[0, :] = u0(x)

    lamb = (h * c) / (2 * k)
    mu = (h * D) / (2 * k**2)

    A = np.diag((J - 1) * [-mu - lamb], -1) + np.diag(J * [1 + 2 * mu]) + np.diag((J - 1) * [lamb - mu], 1)
    A_inv = np.linalg.inv(A)

    for n in range(N - 1):
        u[n + 1, :] = np.dot(A_inv, u[n, :])

    return x, t, u


def crank_nicolson(u0: Callable[[list], list], c: float, D: float,
                   k: float, h: float, X: list, T: float) -> tuple:
    '''
    Metoda Cranka-Nicolson do rozwiązywania cząstkowych równań różniczkowych.

    Parametry
    ----------
    u0 : Warunek początkowy u(x,0) zadany przez funkcję.
    c  : Dryf zadany przez float.
    D  : Diffusion zadana przez float.
    k  : Krok przestrzenny.
    h  : Krok czasowy.
    X  : Granice przestrzenne symulacji.
    T  : Czas końcowy symulacji.

    Zwraca:
    ----------
    x : Granica przestrzenna (t=0) siatki rozwiązań.
    t : Granica czasowa (x=min) siatki rozwiązań.
    u : Rozwiązanie w każdym punkcie zadanym przez siatkę o granicach x i t.
    '''

    x = np.arange(X[0], X[1] + k, k)
    t = np.arange(0, T + h, h)

    J = np.size(x)
    N = np.size(t)

    u = np.zeros((N, J), dtype=float)
    u[0, :] = u0(x)

    lamb = (h * c) / (4 * k)
    mu = (h * D) / (4 * k**2)

    A = np.diag((J - 1) * [-mu - lamb], -1) + np.diag(J * [1 + 2 * mu]) + np.diag((J - 1) * [lamb - mu], 1)
    B = np.diag((J - 1) * [lamb + mu], -1) + np.diag(J * [1 - 2 * mu]) + np.diag((J - 1) * [mu - lamb], 1)
    A_inv = np.linalg.inv(A)
    C = np.dot(A_inv, B)

    for n in range(N - 1):
        u[n + 1, :] = np.dot(C, u[n, :])

    return x, t, u


# Warunek początkowy (przybliżenie numeryczne delty Diraca)
@np.vectorize
def u0(x):
    epsilon = k * 2

    if -1 <= x / epsilon and x / epsilon <= 1:
        return 1 / 2 * 1 / epsilon * (1 + np.cos(np.pi * x / epsilon))
    
    else:
        return 0


# Rozwiązanie analityczne
@np.vectorize
def analitical_sol(x, t, c, D):
    return 1 / np.sqrt(2* np.pi * D * t) * np.exp(-(x - c * t)**2 / (2 * D * t))


# Rozwiązanie Monte Carlo
def monte_carlo(p, q, k, steps, size):
    rng = np.random.default_rng()
    walk_vector = np.empty(size)

    for i in range(size):
        walk = rng.choice([k, -k], steps, p = [p, q])
        walk_vector[i] = np.sum(walk)

    return walk_vector


# Porównanie analitycznego, Monte Carlo i różniczek
def plot_comparison(u0, c, D, k, h, x_steps, t_steps, mc_steps, show_step):
    X = [-x_steps * k, x_steps * k]     # Granice przestrzenne symulacji
    T = t_steps * h                     # Czas końcowy symulacji

    new_X = np.linspace(X[0] + c * show_step * h, X[1] + c * show_step * h, 10**4)
    exact_sol = analitical_sol(new_X, h * show_step, c, D)
    left_lim = c * show_step * h - 4 * np.sqrt(D * show_step * h)
    right_lim = c * show_step * h + 4 * np.sqrt(D * show_step * h)

    plt.rcParams["figure.figsize"] = (10,5)

    ## Porównanie różniczek i analitycznego
    # Metoda Eulera w przód
    x1, t1, u1 = forward_euler(u0, c, D, k, h, X, T)

    #plt.suptitle("Porównanie metod z rozwiązaniem analitycznym", fontsize=20, fontweight='bold')

    #plt.subplot(2,2,1)
    plt.plot(new_X, exact_sol, linewidth=2, label = "Rozwiązanie analityczne")
    plt.plot(x1, u1[show_step, :], linewidth=2, linestyle=(0, (5, 8)), color="C1", label="Metoda Eulera w przód")
    plt.fill_between(x1, u1[show_step, :], color="C1", alpha=0.2)

    plt.title("Porównanie metody Eulera w przód z rozwiązaniem analitycznym")
    plt.xlim(left_lim, right_lim)
    bottom_lim, top_lim = plt.ylim()
    plt.xlabel(r"$x$")
    plt.ylabel(r"$u(x,t)$")
    plt.legend()
    plt.show()

    # Metoda Eulera w tył
    x2, t2, u2 = backward_euler(u0, c, D, k, h, X, T)

    #plt.subplot(2,2,2)
    plt.plot(new_X, exact_sol, linewidth=2, label = "Rozwiązanie analityczne")
    plt.plot(x2, u2[show_step, :], linewidth=2, linestyle=(0, (5, 8)), color="C2", label="Metoda Eulera w tył")
    plt.fill_between(x2, u2[show_step, :], color="C2", alpha=0.2)

    plt.title("Porównanie metody Eulera w tył z rozwiązaniem analitycznym")
    plt.xlim(left_lim, right_lim)
    plt.ylim(bottom_lim, top_lim)
    plt.xlabel(r"$x$")
    plt.ylabel(r"$u(x,t)$")
    plt.legend()
    plt.show()

    # Metoda Cranka-Nicolson
    x3, t3, u3 = crank_nicolson(u0, c, D, k, h, X, T)

    #plt.subplot(2,2,3)
    plt.plot(new_X, exact_sol, linewidth=2, label = "Rozwiązanie analityczne")
    plt.plot(x3, u3[show_step, :], linewidth=2, linestyle=(0, (5, 8)), color="C3", label="Metoda Cranka-Nicolson")
    plt.fill_between(x3, u3[show_step, :], color="C3", alpha=0.2)

    plt.title("Porównanie metody Cranka-Nicolson z rozwiązaniem analitycznym")
    plt.xlim(left_lim, right_lim)
    plt.ylim(bottom_lim, top_lim)
    plt.xlabel(r"$x$")
    plt.ylabel(r"$u(x,t)$")
    plt.legend()
    plt.show()

    ## Porównanie Monte Carlo i analitycznego
    MC = monte_carlo(p, q, k, show_step, mc_steps)
    mc_size = np.size(MC)

    plt.suptitle("Porównanie rozwiązania analitycznego i metody Monte Carlo", fontsize=20, fontweight='bold')

    plt.subplot(2,2,1)
    plt.plot(new_X, exact_sol, linewidth=2, label = "Rozwiązanie analityczne")
    sns.kdeplot(MC[:int(mc_size / (10**3) - 1)], linewidth=2, linestyle=(0, (5, 8)), color="C1", label="Metoda Monte Carlo")
    sns.kdeplot(MC[:int(mc_size / (10**3) - 1)], linestyle=(0, (0, 1)), color="C1", fill=True, alpha=0.2)

    plt.title(r"Po $10^{3}$ krokach Monte Carlo")
    plt.xlim(left_lim, right_lim)
    plt.ylim(bottom=bottom_lim)
    plt.ylabel(r"$u(x,t)$")
    plt.legend()

    plt.subplot(2,2,2)
    plt.plot(new_X, exact_sol, linewidth=2, label = "Rozwiązanie analityczne")
    sns.kdeplot(MC[:int(mc_size / (10**2) - 1)], linewidth=2, linestyle=(0, (5, 8)), color="C1", label="Metoda Monte Carlo")
    sns.kdeplot(MC[:int(mc_size / (10**2) - 1)], linestyle=(0, (0, 1)), color="C1", fill=True, alpha=0.2)

    plt.title(r"Po $10^{4}$ krokach Monte Carlo")
    plt.xlim(left_lim, right_lim)
    plt.ylim(bottom=bottom_lim)
    plt.ylabel("")
    plt.legend()

    plt.subplot(2,2,3)
    plt.plot(new_X, exact_sol, linewidth=2, label = "Rozwiązanie analityczne")
    sns.kdeplot(MC[:int(mc_size / 10 - 1)], linewidth=2, linestyle=(0, (5, 8)), color="C1", label="Metoda Monte Carlo")
    sns.kdeplot(MC[:int(mc_size / 10 - 1)], linestyle=(0, (0, 1)), color="C1", fill=True, alpha=0.2)

    plt.title(r"Po $10^{5}$ krokach Monte Carlo")
    plt.xlim(left_lim, right_lim)
    plt.ylim(bottom=bottom_lim)
    plt.xlabel(r"$x$")
    plt.ylabel(r"$u(x,t)$")
    plt.legend()

    plt.subplot(2,2,4)
    plt.plot(new_X, exact_sol, linewidth=2, label = "Rozwiązanie analityczne")
    sns.kdeplot(MC, linewidth=2, linestyle=(0, (5, 8)), color="C1", label="Metoda Monte Carlo")
    sns.kdeplot(MC, linestyle=(0, (0, 1)), color="C1", fill=True, alpha=0.2)

    plt.title(r"Po $10^{6}$ krokach Monte Carlo")
    plt.xlim(left_lim, right_lim)
    plt.ylim(bottom=bottom_lim)
    plt.xlabel(r"$x$")
    plt.ylabel("")
    plt.legend()
    plt.show()


# Błąd średniokwadratowy
def MSE(X, Y):
    n = np.size(X)
    return np.sum((X - Y)**2) / n


# Wykresy błędów średniokwadratowych
def plot_MSE(u0, c, D, k, h, x_steps, t_steps, mc_steps, delay):
    X = [-x_steps * k, x_steps * k]     # Granice przestrzenne symulacji
    T = t_steps * h                     # Czas końcowy symulacji

    plt.rcParams["figure.figsize"] = (10,5)

    ## Porównanie różniczek i analitycznego
    # Metoda Eulera w przód
    x1, t1, u1 = forward_euler(u0, c, D, k, h, X, T)
    n1 = np.size(t1 - 1)
    MSE_forward = np.empty(n1 - 1)
    for i in range(1, n1):
        MSE_forward[i - 1] = MSE(u1[i, :], analitical_sol(x1, t1[i], c, D))

    # Metoda Eulera w tył
    x2, t2, u2 = backward_euler(u0, c, D, k, h, X, T)
    n2 = np.size(t2 - 1)
    MSE_backward = np.empty(n2 - 1)
    for i in range(1, n2):
        MSE_backward[i - 1] = MSE(u2[i, :], analitical_sol(x2, t2[i], c, D))

    # Metoda Cranka-Nicolson
    x3, t3, u3 = crank_nicolson(u0, c, D, k, h, X, T)
    n3 = np.size(t3 - 1)
    MSE_crank_nicolson = np.empty(n3 - 1)
    for i in range(1, n3):
        MSE_crank_nicolson[i - 1] = MSE(u3[i, :], analitical_sol(x3, t3[i], c, D))

    # Porównanie wszystkich
    plt.plot(t1[1 + delay:], MSE_forward[delay:], linewidth=2, color="C1", label="Metoda Eulera w przód")
    plt.plot(t2[1 + delay:], MSE_backward[delay:], linewidth=2, color="C2", label="Metoda Eulera w tył")
    plt.plot(t3[1 + delay:], MSE_crank_nicolson[delay:], linewidth=2, color="C3", label="Metoda Cranka-Nicolson")

    plt.title("Porównanie błędów średniokwadratowych wszystkich metod")
    plt.xlabel(r"$t$")
    plt.ylabel("Błąd średniokwadratowy")
    plt.xscale("log")
    plt.yscale("log")
    plt.legend()
    plt.show()

    ## Porównanie Monte Carlo i analitycznego

    MC = monte_carlo(p, q, k, t_steps, mc_steps)
    n4 = np.size(MC)

    MSE_MC = np.zeros(n4//10)
    for i in range(10, n4 + 1, 10):
        kde = sm.nonparametric.KDEUnivariate(MC[:i])
        kde.fit()

        x4, y4 = kde.support, kde.density
        sol = 1 / np.sqrt(2* np.pi * D * T) * np.exp(-(x4 - c * T)**2 / (2 * D * T))

        MSE_MC[i//10 - 1] = np.sum((y4 - sol)**2) / np.size(y4)

        print(i)

    plt.plot(range(10, mc_steps + 1, 10), MSE_MC, linewidth=2, color="C1")
    
    plt.title("Błąd średniokwadratowy metody Monte Carlo")
    plt.xlabel("liczba kroków Monte Carlo")
    plt.ylabel("Błąd średniokwadratowy")
    plt.xscale("log")
    plt.yscale("log")

    plt.show()


if __name__ == "main":
    # Parametry
    p = 0.3                      # P(x_i = k) = p
    q = 0.7                      # P(x_i = -k) = q
    k = 1e-4                     # Krok przestrzenny
    h = 1e-8                     # Krok czasowy
    c = (p - q) * k / h          # Drift
    D = 4 * p * q * (k**2) / h   # Diffusion

    plot_comparison(u0=u0, c=c, D=D, k=k, h=h, x_steps=2000, t_steps=2000, mc_steps=10**6, show_step=1000)
    plot_MSE(u0=u0, c=c, D=D, k=k, h=h, x_steps=2000, t_steps=1000, mc_steps=10**6, delay=10)
