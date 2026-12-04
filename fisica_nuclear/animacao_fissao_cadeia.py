"""Animação da reação em cadeia de fissão nuclear (Subcrítico vs. Supercrítico)."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle


FIG_DIR = Path(__file__).resolve().parent / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def simulate_2d_chain_events(
    radius_cm: float,
    n0: int = 12,
    n_gens: int = 7,
    max_neutrons: int = 160,
    seed: int = 42,
) -> tuple[list[dict], list[int]]:
    """Gera segmentos espaço-temporais de nêutrons em seção 2D de 235U."""
    rng = np.random.default_rng(seed)

    # Parâmetros efetivos em 2D ajustados para contraste visual claro entre R=5.5 e R=10.5 cm
    sig_s = 0.220
    sig_c = 0.005
    sig_f = 0.060
    sig_t = sig_s + sig_c + sig_f
    p_s = sig_s / sig_t
    p_sc = (sig_s + sig_c) / sig_t
    nu_bar = 2.43

    segments = []
    pop_per_gen = [n0]

    # Fonte inicial próxima ao centro
    angles = rng.uniform(0, 2 * np.pi, n0)
    r_init = rng.uniform(0, 0.8, n0)
    current_starts = np.column_stack((r_init * np.cos(angles), r_init * np.sin(angles)))

    t_cursor = 0.0
    dt_step = 1.0

    for _ in range(n_gens):
        if len(current_starts) == 0 or len(current_starts) > max_neutrons:
            break

        next_starts = []
        pos = current_starts.copy()
        theta = rng.uniform(0, 2 * np.pi, len(pos))
        active = np.ones(len(pos), dtype=bool)
        gen_t = t_cursor

        for _step in range(18):
            if not np.any(active):
                break
            idx = np.where(active)[0]
            s = -np.log(np.maximum(rng.random(len(idx)), 1e-12)) / sig_t
            dx = s * np.cos(theta[idx])
            dy = s * np.sin(theta[idx])
            new_pos = pos[idx] + np.column_stack((dx, dy))

            escaped = np.sum(new_pos ** 2, axis=1) > (radius_cm ** 2)
            u_int = rng.random(len(idx))

            for k, i_orig in enumerate(idx):
                p0 = pos[i_orig].copy()
                p1 = new_pos[k].copy()
                if escaped[k]:
                    outcome = "fuga"
                    active[i_orig] = False
                elif u_int[k] < p_s:
                    outcome = "espalhamento"
                    pos[i_orig] = p1
                    theta[i_orig] = rng.uniform(0, 2 * np.pi)
                elif u_int[k] < p_sc:
                    outcome = "captura"
                    active[i_orig] = False
                else:
                    outcome = "fissao"
                    active[i_orig] = False
                    nu = int(np.floor(nu_bar)) + int(rng.random() < (nu_bar - np.floor(nu_bar)))
                    for _ in range(nu):
                        next_starts.append(p1.copy())

                segments.append(
                    {
                        "p0": p0,
                        "p1": p1,
                        "t0": gen_t,
                        "t1": gen_t + dt_step,
                        "outcome": outcome,
                    }
                )
            gen_t += dt_step

        t_cursor = gen_t + 0.4
        current_starts = np.array(next_starts) if next_starts else np.empty((0, 2))
        pop_per_gen.append(len(current_starts))

    return segments, pop_per_gen


def create_fission_animation(output_path: Path | None = None) -> Path:
    """Cria e salva a animação GIF comparando reação subcrítica vs. supercrítica."""
    if output_path is None:
        output_path = FIG_DIR / "animacao_fissao_cadeia.gif"

    segs_sub, _ = simulate_2d_chain_events(radius_cm=5.5, n0=14, n_gens=6, seed=10)
    segs_sup, _ = simulate_2d_chain_events(radius_cm=10.5, n0=14, n_gens=6, max_neutrons=140, seed=10)

    t_max = max(
        max((s["t1"] for s in segs_sub), default=1.0),
        max((s["t1"] for s in segs_sup), default=1.0),
    ) + 2.0
    n_frames = 96
    times = np.linspace(0.0, t_max, n_frames)

    fig = plt.figure(figsize=(13.5, 7.2), facecolor="#0f172a")
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.25], hspace=0.28, wspace=0.18)

    ax_sub = fig.add_subplot(gs[0, 0])
    ax_sup = fig.add_subplot(gs[0, 1])
    ax_pop = fig.add_subplot(gs[1, :])

    def style_arena(ax, radius_cm: float, title: str) -> None:
        ax.set_facecolor("#111827")
        ax.set_aspect("equal")
        lim = 13.0
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#334155")
        sphere = Circle((0, 0), radius_cm, facecolor="#1e3a5f", edgecolor="#60a5fa", lw=2.0, alpha=0.45)
        ax.add_patch(sphere)
        ax.set_title(title, color="#f8fafc", fontsize=12.5, fontweight="bold", pad=10)

    style_arena(ax_sub, 5.5, "Regime Subcrítico (R = 5,5 cm) — Alta Fuga")
    style_arena(ax_sup, 10.5, "Regime Supercrítico (R = 10,5 cm) — Reação em Cadeia")

    # Elementos dinâmicos para cada painel
    def make_artists(ax):
        neutrons = ax.scatter([], [], s=28, c="#38bdf8", edgecolors="#ffffff", linewidths=0.5, zorder=5)
        fissions = ax.scatter([], [], s=55, c="#f97316", edgecolors="#fef08a", linewidths=0.7, alpha=0.9, zorder=4)
        flashes = ax.scatter([], [], s=220, facecolors="none", edgecolors="#fde047", linewidths=1.8, alpha=0.8, zorder=6)
        txt = ax.text(
            0.03,
            0.94,
            "",
            transform=ax.transAxes,
            color="#e2e8f0",
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e293b", edgecolor="#475569", alpha=0.85),
        )
        return neutrons, fissions, flashes, txt

    n_sub_art, f_sub_art, fl_sub_art, t_sub_art = make_artists(ax_sub)
    n_sup_art, f_sup_art, fl_sup_art, t_sup_art = make_artists(ax_sup)

    # Painel inferior: contagem de nêutrons ativos e fissões acumuladas
    ax_pop.set_facecolor("#111827")
    ax_pop.tick_params(colors="#cbd5e1")
    for spine in ("top", "right"):
        ax_pop.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax_pop.spines[spine].set_color("#475569")
    ax_pop.set_xlim(0, t_max)
    ax_pop.set_ylim(0, 110)
    ax_pop.set_xlabel("Tempo da cascata (unidades de voo livre)", color="#cbd5e1")
    ax_pop.set_ylabel("Fissões acumuladas", color="#cbd5e1")
    ax_pop.set_title("Fissões Acumuladas ao Longo do Tempo", color="#f8fafc", fontsize=11.5, fontweight="bold")
    ax_pop.grid(True, color="#334155", alpha=0.35)

    line_sub, = ax_pop.plot([], [], color="#38bdf8", lw=2.4, label="Subcrítico (R = 5,5 cm)")
    line_sup, = ax_pop.plot([], [], color="#f97316", lw=2.4, label="Supercrítico (R = 10,5 cm)")
    ax_pop.legend(loc="upper left", facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc")

    fig.suptitle(
        "Simulação Animada da Reação em Cadeia de Fissão Nuclear ($^{235}$U)",
        color="#ffffff",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
    )

    t_hist = []
    f_sub_hist = []
    f_sup_hist = []

    def eval_state(segs: list[dict], t_now: float):
        active_pts = []
        fission_pts = []
        flash_pts = []
        escapes = 0
        for s in segs:
            if s["t0"] <= t_now <= s["t1"]:
                frac = (t_now - s["t0"]) / max(s["t1"] - s["t0"], 1e-9)
                pt = s["p0"] + frac * (s["p1"] - s["p0"])
                active_pts.append(pt)
            elif t_now > s["t1"]:
                if s["outcome"] == "fissao":
                    fission_pts.append(s["p1"])
                    if t_now - s["t1"] < 1.2:
                        flash_pts.append(s["p1"])
                elif s["outcome"] == "fuga":
                    escapes += 1

        return (
            np.array(active_pts) if active_pts else np.empty((0, 2)),
            np.array(fission_pts) if fission_pts else np.empty((0, 2)),
            np.array(flash_pts) if flash_pts else np.empty((0, 2)),
            escapes,
        )

    def update(frame_idx: int):
        t_now = times[frame_idx]
        if frame_idx == 0:
            t_hist.clear()
            f_sub_hist.clear()
            f_sup_hist.clear()

        a_sub, f_sub, fl_sub, esc_sub = eval_state(segs_sub, t_now)
        a_sup, f_sup, fl_sup, esc_sup = eval_state(segs_sup, t_now)

        n_sub_art.set_offsets(a_sub)
        f_sub_art.set_offsets(f_sub)
        fl_sub_art.set_offsets(fl_sub)
        t_sub_art.set_text(f"Ativos: {len(a_sub)} | Fissões: {len(f_sub)} | Fugas: {esc_sub}")

        n_sup_art.set_offsets(a_sup)
        f_sup_art.set_offsets(f_sup)
        fl_sup_art.set_offsets(fl_sup)
        t_sup_art.set_text(f"Ativos: {len(a_sup)} | Fissões: {len(f_sup)} | Fugas: {esc_sup}")

        t_hist.append(t_now)
        f_sub_hist.append(len(f_sub))
        f_sup_hist.append(len(f_sup))

        max_y = max(20, max(f_sup_hist) * 1.15)
        ax_pop.set_ylim(0, max_y)
        line_sub.set_data(t_hist, f_sub_hist)
        line_sup.set_data(t_hist, f_sup_hist)

        return (
            n_sub_art,
            f_sub_art,
            fl_sub_art,
            t_sub_art,
            n_sup_art,
            f_sup_art,
            fl_sup_art,
            t_sup_art,
            line_sub,
            line_sup,
        )

    ani = animation.FuncAnimation(fig, update, frames=n_frames, interval=70, blit=False)
    ani.save(output_path, writer=animation.PillowWriter(fps=15))
    plt.close(fig)
    print(f"Animação salva em: {output_path}")
    return output_path


if __name__ == "__main__":
    create_fission_animation()
