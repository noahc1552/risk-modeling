import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from numpy import random


def brownian_motion(s_0, mu, sigma, dur, inc, sim):
    total_steps = round(dur * inc)
    arr = np.zeros((total_steps, sim))
    arr[0, :] = s_0

    dt = dur / inc

    for i in range(1, total_steps):
        w_t = random.normal(0, 1, sim)
        arr[i] = arr[i - 1] * np.exp(
            ((mu - 0.5 * sigma**2) * dt) + (sigma * np.sqrt(dt) * w_t)
        )

    return arr


def plot_brownian_2d(s_0, mu, sigma, dur, inc, sim, filename="sim_graph.png"):
    arr = brownian_motion(s_0, mu, sigma, dur, inc, sim)
    total_steps = round(dur * inc)

    for j in range(sim):
        plt.plot(range(total_steps), arr[:, j])

    plt.xlabel("t")
    plt.ylabel("S(t)")
    plt.title("Geometric Brownian Motion Simulations")
    plt.savefig(filename, dpi=200)
    plt.show()


def plot_brownian_3d(
    s_0,
    mu,
    sigma_upper,
    dur_upper,
    inc,
    sim,
    filename="my_graph.png"
):
    sigma_values = np.arange(0, sigma_upper, 0.05)
    duration_values = np.arange(1, dur_upper, 0.1)

    x_grid, y_grid = np.meshgrid(sigma_values, duration_values)
    z_grid = np.zeros((len(duration_values), len(sigma_values)))

    for sigma_index in range(len(sigma_values)):
        for duration_index in range(len(duration_values)):
            sigma = sigma_values[sigma_index]
            duration = duration_values[duration_index]

            response = brownian_motion(
                s_0,
                mu,
                sigma,
                duration,
                inc,
                sim
            )

            z_grid[duration_index][sigma_index] = np.mean(response[-1])

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(projection="3d")

    ax.plot_wireframe(x_grid, y_grid, z_grid, alpha=0.8)

    ax.set_xlabel("σ")
    ax.set_ylabel("t")
    ax.set_zlabel("S(t)")

    plt.savefig(filename, dpi=200)
    plt.show()


def create_brownian_animation(
    s_0,
    mu,
    sigma,
    dur,
    inc,
    filename="html_example_2.html"
):
    total_steps = round(dur * inc)
    t = np.linspace(0, total_steps - 1, total_steps)

    deterministic_growth = s_0 * (1 + (mu / inc)) ** t
    simulated_growth = brownian_motion(s_0, mu, sigma, dur, inc, 1)[:, 0]

    fig, ax = plt.subplots()

    line1 = ax.scatter(
        t[0],
        deterministic_growth[0],
        s=5,
        label="f(t) = P(1 + r/n)^nt"
    )

    line2 = ax.plot(
        t[0],
        simulated_growth[0],
        label="Geometric Brownian Motion"
    )[0]

    ax.set_xlim(0, total_steps)
    ax.set_ylim(
        min(np.min(deterministic_growth), np.min(simulated_growth)) * 0.99,
        max(np.max(deterministic_growth), np.max(simulated_growth)) * 1.01
    )

    ax.set_xlabel("t")
    ax.set_ylabel("S(t)")
    ax.legend(loc="upper left")

    def update(frame):
        scatter_increment = 5

        x = t[:frame:scatter_increment]
        y = deterministic_growth[:frame:scatter_increment]
        data = np.stack([x, y]).T

        line1.set_offsets(data)
        line2.set_xdata(t[:frame])
        line2.set_ydata(simulated_growth[:frame])

        return line1, line2

    ani = animation.FuncAnimation(
        fig=fig,
        func=update,
        frames=total_steps,
        interval=100
    )

    ani.save(filename=filename, writer="html", dpi=200)
    plt.show()


def main():
    np.random.seed(0)

    plot_brownian_2d(
        s_0=100,
        mu=0.05,
        sigma=0.25,
        dur=1,
        inc=252,
        sim=10
    )

    plot_brownian_3d(
        s_0=100,
        mu=0.05,
        sigma_upper=1.0,
        dur_upper=5,
        inc=252,
        sim=10
    )

    create_brownian_animation(
        s_0=100,
        mu=0.05,
        sigma=0.1,
        dur=1,
        inc=252
    )


if __name__ == "__main__":
    main()