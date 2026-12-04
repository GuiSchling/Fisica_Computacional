"""Animação da cadeia próton-próton (pp-I) no núcleo do Sol."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle


FIG_DIR = Path(__file__).resolve().parent / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def simulate_2d_pp_events(
    n_p0: int = 120,
    n_frames: int = 100,
    box_radius: float = 10.0,
    seed: int = 42,
) -> dict:
    """Simula partículas 2D reagindo pelas 3 etapas da cadeia pp-I ao longo de n_frames."""
    rng = np.random.default_rng(seed)

    # Posições iniciais dentro do círculo do núcleo solar
    ang = rng.uniform(0, 2 * np.pi, n_p0)
    rad = box_radius * 0.9 * np.sqrt(rng.random(n_p0))
    pos = np.column_stack((rad * np.cos(ang), rad * np.sin(ang)))
    vel = rng.normal(0, 0.35, size=(n_p0, 2))
    species = np.zeros(n_p0, dtype=int)  # 0=p, 1=D, 2=3He, 3=4He, -1=consumido

    frames_data = []
    flashes = []  # lista de (x, y, ttl, color)
    e_total_mev = 0.0

    for _ in range(n_frames):
        # Atualiza posições com reflexão na borda circular
        alive = species >= 0
        pos[alive] += vel[alive]
        r2 = np.sum(pos ** 2, axis=1)
        out = alive & (r2 > (box_radius * 0.94) ** 2)
        if np.any(out):
            normals = pos[out] / np.sqrt(r2[out])[:, None]
            dot = np.sum(vel[out] * normals, axis=1, keepdims=True)
            vel[out] = vel[out] - 2.0 * dot * normals
            pos[out] = normals * (box_radius * 0.93)

        # Decaimento dos clarões visuais
        flashes = [(fx, fy, ttl - 1, col) for (fx, fy, ttl, col) in flashes if ttl > 1]

        # 1) Etapa 2: D + p -> 3He + gamma (muito rápida)
        idx_d = np.where(species == 1)[0]
        for id_d in idx_d:
            idx_p = np.where(species == 0)[0]
            if len(idx_p) == 0:
                break
            dists = np.sum((pos[idx_p] - pos[id_d]) ** 2, axis=1)
            nearest = idx_p[int(np.argmin(dists))]
            if dists.min() < 9.0:  # captura rápida
                species[id_d] = 2  # vira 3He
                species[nearest] = -1
                e_total_mev += 5.494
                flashes.append((pos[id_d, 0], pos[id_d, 1], 5, "#2dd4bf"))

        # 2) Etapa 3: 3He + 3He -> 4He + 2p (intermediária)
        idx_he3 = np.where(species == 2)[0]
        used_he3 = set()
        for i, id_a in enumerate(idx_he3):
            if id_a in used_he3:
                continue
            for id_b in idx_he3[i + 1 :]:
                if id_b in used_he3:
                    continue
                d2 = np.sum((pos[id_a] - pos[id_b]) ** 2)
                if d2 < 3.2:
                    used_he3.add(id_a)
                    used_he3.add(id_b)
                    mid = 0.5 * (pos[id_a] + pos[id_b])
                    species[id_a] = 3  # 4He
                    species[id_b] = 0  # libera 1 próton
                    pos[id_b] = mid + rng.normal(0, 0.4, 2)
                    vel[id_a] *= 0.6
                    # Libera o segundo próton reativando um slot consumido se houver
                    dead = np.where(species == -1)[0]
                    if len(dead) > 0:
                        id_new_p = dead[0]
                        species[id_new_p] = 0
                        pos[id_new_p] = mid + rng.normal(0, 0.4, 2)
                        vel[id_new_p] = rng.normal(0, 0.4, 2)
                    e_total_mev += 12.860
                    flashes.append((mid[0], mid[1], 7, "#f43f5e"))
                    break

        # 3) Etapa 1: p + p -> D + e+ + nu_e (gargalo controlado por probabilidade)
        idx_p = np.where(species == 0)[0]
        if len(idx_p) >= 2:
            rng.shuffle(idx_p)
            n_pairs = min(len(idx_p) // 2, 18)
            for k in range(n_pairs):
                ia, ib = idx_p[2 * k], idx_p[2 * k + 1]
                d2 = np.sum((pos[ia] - pos[ib]) ** 2)
                if d2 < 2.2 and rng.random() < 0.28:
                    mid = 0.5 * (pos[ia] + pos[ib])
                    species[ia] = 1  # D
                    pos[ia] = mid
                    species[ib] = -1
                    e_total_mev += 1.442
                    flashes.append((mid[0], mid[1], 5, "#fde047"))

        frames_data.append(
            {
                "p": pos[species == 0].copy(),
                "D": pos[species == 1].copy(),
                "He3": pos[species == 2].copy(),
                "He4": pos[species == 3].copy(),
                "flashes": list(flashes),
                "counts": (
                    int(np.sum(species == 0)),
                    int(np.sum(species == 1)),
                    int(np.sum(species == 2)),
                    int(np.sum(species == 3)),
                ),
                "energy_mev": e_total_mev,
            }
        )

    return {"frames": frames_data, "box_radius": box_radius}


def create_pp_animation(output_path: Path | None = None) -> Path:
    """Cria e salva a animação GIF da cadeia próton-próton."""
    if output_path is None:
        output_path = FIG_DIR / "animacao_cadeia_pp.gif"

    sim = simulate_2d_pp_events(n_p0=120, n_frames=100, box_radius=10.0, seed=42)
    frames = sim["frames"]
    box_r = sim["box_radius"]

    fig = plt.figure(figsize=(12.5, 7.8), facecolor="#0f172a")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.7, 1.2], hspace=0.26)

    ax_arena = fig.add_subplot(gs[0])
    ax_plot = fig.add_subplot(gs[1])

    ax_arena.set_facecolor("#111827")
    ax_arena.set_aspect("equal")
    ax_arena.set_xlim(-box_r * 1.12, box_r * 1.12)
    ax_arena.set_ylim(-box_r * 1.12, box_r * 1.12)
    ax_arena.set_xticks([])
    ax_arena.set_yticks([])
    for spine in ax_arena.spines.values():
        spine.set_color("#334155")

    core_circle = Circle((0, 0), box_r, facecolor="#1e1b4b", edgecolor="#fbbf24", lw=2.2, alpha=0.45)
    ax_arena.add_patch(core_circle)
    ax_arena.set_title(
        "Núcleo Solar ($T \\approx 1{,}5 \\times 10^7$ K): $p+p \\to D \\to ^3$He $\\to ^4$He",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )

    sc_p = ax_arena.scatter([], [], s=36, c="#38bdf8", edgecolors="#e0f2fe", linewidths=0.5, label="Próton ($p$)", zorder=3)
    sc_d = ax_arena.scatter([], [], s=65, c="#facc15", edgecolors="#ffffff", linewidths=0.8, label="Deutério ($D$)", zorder=4)
    sc_he3 = ax_arena.scatter([], [], s=95, c="#22c55e", edgecolors="#ffffff", linewidths=0.8, label="Hélio-3 ($^3$He)", zorder=5)
    sc_he4 = ax_arena.scatter([], [], s=155, c="#f43f5e", edgecolors="#fef08a", linewidths=1.1, label="Hélio-4 ($^4$He)", zorder=6)
    sc_flash = ax_arena.scatter([], [], s=280, facecolors="none", edgecolors=[], linewidths=2.0, alpha=0.85, zorder=7)

    ax_arena.legend(
        loc="upper right",
        facecolor="#1e293b",
        edgecolor="#475569",
        labelcolor="#f8fafc",
        fontsize=9,
    )

    hud_txt = ax_arena.text(
        0.02,
        0.93,
        "",
        transform=ax_arena.transAxes,
        color="#e2e8f0",
        fontsize=9.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#1e293b", edgecolor="#475569", alpha=0.9),
    )

    # Painel inferior: evolução das espécies
    ax_plot.set_facecolor("#111827")
    ax_plot.tick_params(colors="#cbd5e1")
    for spine in ("top", "right"):
        ax_plot.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax_plot.spines[spine].set_color("#475569")

    ax_plot.set_xlim(0, len(frames) - 1)
    ax_plot.set_ylim(0, 128)
    ax_plot.set_xlabel("Passo temporal da simulação", color="#cbd5e1")
    ax_plot.set_ylabel("Número de núcleos", color="#cbd5e1")
    ax_plot.set_title("Evolução das Populações na Cadeia pp-I", color="#f8fafc", fontsize=11.5, fontweight="bold")
    ax_plot.grid(True, color="#334155", alpha=0.35)

    line_p, = ax_plot.plot([], [], color="#38bdf8", lw=2.3, label="$p$")
    line_he3, = ax_plot.plot([], [], color="#22c55e", lw=2.2, label="$^3$He")
    line_he4, = ax_plot.plot([], [], color="#f43f5e", lw=2.4, label="$^4$He")
    ax_plot.legend(loc="center right", facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc", fontsize=9)

    fig.suptitle(
        "Simulação Animada da Cadeia Próton-Próton (Fusão Solar)",
        color="#ffffff",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
    )

    t_hist, p_hist, he3_hist, he4_hist = [], [], [], []

    def update(idx: int):
        f = frames[idx]
        if idx == 0:
            t_hist.clear()
            p_hist.clear()
            he3_hist.clear()
            he4_hist.clear()

        sc_p.set_offsets(f["p"] if len(f["p"]) > 0 else np.empty((0, 2)))
        sc_d.set_offsets(f["D"] if len(f["D"]) > 0 else np.empty((0, 2)))
        sc_he3.set_offsets(f["He3"] if len(f["He3"]) > 0 else np.empty((0, 2)))
        sc_he4.set_offsets(f["He4"] if len(f["He4"]) > 0 else np.empty((0, 2)))

        if f["flashes"]:
            fl_pts = np.array([[x, y] for x, y, _, _ in f["flashes"]])
            fl_cols = [col for _, _, _, col in f["flashes"]]
            sc_flash.set_offsets(fl_pts)
            sc_flash.set_edgecolors(fl_cols)
        else:
            sc_flash.set_offsets(np.empty((0, 2)))

        np_c, nd_c, nhe3_c, nhe4_c = f["counts"]
        hud_txt.set_text(
            f"p: {np_c}  |  D: {nd_c}  |  3He: {nhe3_c}  |  4He: {nhe4_c}\n"
            f"Energia liberada: {f['energy_mev']:.1f} MeV"
        )

        t_hist.append(idx)
        p_hist.append(np_c)
        he3_hist.append(nhe3_c)
        he4_hist.append(nhe4_c)

        line_p.set_data(t_hist, p_hist)
        line_he3.set_data(t_hist, he3_hist)
        line_he4.set_data(t_hist, he4_hist)

        return sc_p, sc_d, sc_he3, sc_he4, sc_flash, hud_txt, line_p, line_he3, line_he4

    ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=70, blit=False)
    ani.save(output_path, writer=animation.PillowWriter(fps=15))
    plt.close(fig)
    print(f"Animação salva em: {output_path}")
    return output_path


if __name__ == "__main__":
    create_pp_animation()
