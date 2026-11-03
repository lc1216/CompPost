import numpy as np
import matplotlib
import mpl_toolkits.mplot3d  
import matplotlib.colors as mcolors

from AIMDtools.physics import migration_barrier_1d

try:
    from scipy.ndimage import gaussian_filter
    from scipy.stats import gaussian_kde
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

class AIMDPlotter:
    @staticmethod
    def plot_haven_comparison(fig, ax, time_ps, msd_tracer, msd_col, fit_tracer, fit_col, hr, elem_name):
        ax.plot(time_ps, msd_tracer, color='#111827', lw=1.8, label=f'Tracer MSD ({elem_name}*)')
        ax.plot(time_ps, msd_col, color='#0284c7', lw=1.8, label='Collective MSD (σ)')
        if len(fit_tracer) == len(time_ps):
            ax.plot(time_ps, fit_tracer, color='#111827', ls='--', lw=1.2, label='Fit Tracer')
            ax.plot(time_ps, fit_col, color='#0284c7', ls='--', lw=1.2, label='Fit Collective')
            
        mechanism = "Knock-on / Correlated" if hr < 0.85 else ("Anti-correlated" if hr > 1.15 else "Independent Hopping")
        info_box = f"Haven Ratio H_R: {hr:.3f}\nMechanism: {mechanism}"
        ax.text(0.04, 0.82, info_box, transform=ax.transAxes, fontsize=8.5, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='#0284c7', boxstyle='round,pad=0.4'))
        ax.set_title("Tracer (D*) vs Collective (D_σ) Transport Dynamics")
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel("MSD (Å²)")
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='lower right', fontsize=8)

    @staticmethod
    def plot_vacf(fig, ax, time_vacf_ps, vacf_curve, elem_name):
        ax.plot(time_vacf_ps, vacf_curve, color='#0284c7', lw=1.8, label=f'{elem_name} Normalized VACF')
        ax.axhline(0, color='gray', linestyle='--', lw=1.0, alpha=0.7)
        ax.set_title("Velocity Autocorrelation Function (VACF)")
        ax.set_xlabel("Correlation Lag Time (ps)")
        ax.set_ylabel("Normalized C_v(t) / C_v(0)")
        ax.set_xlim(0, max(0.5, time_vacf_ps[-1]))
        ax.set_ylim(min(-0.5, np.min(vacf_curve) - 0.1), 1.05)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right')

    @staticmethod
    def plot_vdos(fig, ax, freq_cm, vdos_curve, elem_name):
        ax.plot(freq_cm, vdos_curve, color='#e64980', lw=1.8, label=f'{elem_name} Phonon VDOS')
        ax.fill_between(freq_cm, 0, vdos_curve, color='#e64980', alpha=0.25)
        ax.set_title("Vibrational Density of States (VDOS / Phonon Spectrum)")
        ax.set_xlabel("Wavenumber ν (cm⁻¹)")
        ax.set_ylabel("VDOS (arb. units)")
        cutoff_idx = np.where(vdos_curve > np.max(vdos_curve) * 0.05)[0]
        max_f = freq_cm[cutoff_idx[-1]] if len(cutoff_idx) > 0 else 1200
        ax.set_xlim(0, max(1200, max_f + 100))
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right')

    # ================= 🌟 3D 扩散张量椭球 =================
    @staticmethod
    def plot_diffusion_ellipsoid(fig, eig_vals, eig_vecs, fa_val):
        fig.clf()
        ax3d = fig.add_subplot(111, projection='3d')

        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 30)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones_like(u), np.cos(v))

        r1 = np.sqrt(max(1e-14, eig_vals[0]))
        r2 = np.sqrt(max(1e-14, eig_vals[1]))
        r3 = np.sqrt(max(1e-14, eig_vals[2]))

        pts = np.vstack([r1 * x.flatten(), r2 * y.flatten(), r3 * z.flatten()])
        rot_pts = eig_vecs @ pts
        X = rot_pts[0, :].reshape(x.shape)
        Y = rot_pts[1, :].reshape(y.shape)
        Z = rot_pts[2, :].reshape(z.shape)

        radii = np.sqrt(X**2 + Y**2 + Z**2)
        norm = mcolors.Normalize(vmin=radii.min(), vmax=radii.max())
        colors = matplotlib.cm.viridis(norm(radii))

        ax3d.plot_surface(X, Y, Z, facecolors=colors, alpha=0.6, rstride=2, cstride=2,
                          edgecolor='none', antialiased=True)

        colors_axis = ['#dc2626', '#16a34a', '#2563eb']
        for i in range(3):
            vec = eig_vecs[:, i] * max(r1, r2, r3) * 1.25
            ax3d.quiver(0, 0, 0, vec[0], vec[1], vec[2], color=colors_axis[i], 
                        arrow_length_ratio=0.15, lw=2.0, 
                        label=f'Axis {i+1}: {eig_vals[i]:.2e} cm²/s')

        limit = max(r1, r2, r3) * 1.35
        ax3d.set_xlim([-limit, limit])
        ax3d.set_ylim([-limit, limit])
        ax3d.set_zlim([-limit, limit])

        ax3d.set_title(f"3D Principal Diffusion Tensor Ellipsoid\nAnisotropy (FA) = {fa_val:.3f}", 
                       fontsize=10, fontweight='bold')
        ax3d.set_xlabel("X (Cartesian Å)", fontsize=8)
        ax3d.set_ylabel("Y (Cartesian Å)", fontsize=8)
        ax3d.set_zlabel("Z (Cartesian Å)", fontsize=8)
        ax3d.legend(loc='upper right', fontsize=7.5)
        ax3d.xaxis.set_pane_color((1, 1, 1, 0))
        ax3d.yaxis.set_pane_color((1, 1, 1, 0))
        ax3d.zaxis.set_pane_color((1, 1, 1, 0))
        ax3d.view_init(elev=28, azim=45)

    # ================= 🌟 局域配位跃迁网络图 =================
    @staticmethod
    def plot_cage_transition_matrix(fig, ax, cage_res):
        names = cage_res['state_names']
        trans_prob = cage_res['trans_prob']

        im = ax.imshow(trans_prob, cmap='Blues', vmin=0, vmax=1.0)
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8.5)
        ax.set_yticklabels(names, fontsize=8.5)
        ax.set_title("Coordination Cage Transition Probability Matrix", fontsize=10, fontweight='bold')
        ax.set_xlabel("Target Cage State j", fontsize=8.5)
        ax.set_ylabel("Source Cage State i", fontsize=8.5)

        for i in range(len(names)):
            for j in range(len(names)):
                val = trans_prob[i, j]
                ax.text(j, i, f"{val:.2f}", ha='center', va='center', 
                        color='white' if val > 0.5 else 'black', fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    @staticmethod
    def plot_cage_lifetimes(fig, ax, cage_res):
        names = cage_res['state_names']
        lifetimes = cage_res['mean_lifetimes']
        vals = [lifetimes[k] for k in names]
        colors = ['#94a3b8', '#38bdf8', '#fbbf24', '#f87171', '#c084fc']
        bars = ax.bar(names, vals, color=colors, edgecolor='black', alpha=0.85, width=0.5)

        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 0.005, f"{h:.2f} ps", 
                    ha='center', va='bottom', fontsize=8, fontweight='bold')

        # 用 ASCII 尖括号代替 U+27E8/U+27E9：Times New Roman 等常见字体缺该字形，
        # 会触发 "Glyph 10216 missing" 警告并在图上渲染成方块。
        ax.set_title("Coordination Cage Residence Lifetimes <τ>", fontsize=10, fontweight='bold')
        ax.set_ylabel("Mean Lifetime (ps)", fontsize=8.5)
        # 先固定刻度位置再设标签，否则 set_xticklabels 会警告 "not a fixed number of ticks"
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8.5)
        ax.grid(True, linestyle=':', alpha=0.6, axis='y')

    @staticmethod
    def plot_density(fig, ax, x, y, xlab, ylab):
        if len(x) == 0 or len(y) == 0: return
        if HAS_SCIPY and len(x) > 5:
            try:
                xy = np.vstack([x, y])
                dens = gaussian_kde(xy)(xy)
            except Exception:
                H, xedges, yedges = np.histogram2d(x, y, bins=50)
                xidx = np.clip(np.digitize(x, xedges) - 1, 0, H.shape[0] - 1)
                yidx = np.clip(np.digitize(y, yedges) - 1, 0, H.shape[1] - 1)
                dens = H[xidx, yidx]
        else:
            H, xedges, yedges = np.histogram2d(x, y, bins=50)
            xidx = np.clip(np.digitize(x, xedges) - 1, 0, H.shape[0] - 1)
            yidx = np.clip(np.digitize(y, yedges) - 1, 0, H.shape[1] - 1)
            dens = H[xidx, yidx]

        sort_idx = np.argsort(dens)
        sc = ax.scatter(x[sort_idx], y[sort_idx], c=dens[sort_idx], cmap='jet', alpha=0.8, edgecolor='none')
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label("Probability Density")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)

    @staticmethod
    def plot_energy(fig, ax, x, y, c, xlab, ylab):
        sort_idx = np.argsort(c)[::-1]
        sc = ax.scatter(x[sort_idx], y[sort_idx], c=c[sort_idx], cmap='jet', alpha=0.9, edgecolor='none')
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label("Relative Energy ΔE (eV)")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)

    @staticmethod
    def plot_2d_contour_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        x_margin = max((np.max(x) - np.min(x)) * 0.05, 1e-4)
        y_margin = max((np.max(y) - np.min(y)) * 0.05, 1e-4)
        H, xedges, yedges = np.histogram2d(
            x, y, bins=60, density=True, 
            range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]]
        )
        H_smooth = gaussian_filter(H.T, sigma=1.2)
        max_h = np.max(H_smooth)
        if max_h <= 0: return

        G = np.full_like(H_smooth, np.nan)
        mask = H_smooth > (max_h * 1e-4)
        G[mask] = -8.617e-5 * T * np.log(H_smooth[mask] / max_h)
        G[G > 1.5] = np.nan

        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        c = ax.contourf(X, Y, G, levels=25, cmap='jet', alpha=0.85)
        ax.contour(X, Y, G, levels=25, colors='k', linewidths=0.4, alpha=0.6)
        cb = fig.colorbar(c, ax=ax)
        cb.set_label("Free Energy ΔG (eV)")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)

    @staticmethod
    def plot_3d_surface_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        ax.remove()
        ax3d = fig.add_subplot(111, projection='3d') 
        x_margin = max((np.max(x) - np.min(x)) * 0.05, 1e-4)
        y_margin = max((np.max(y) - np.min(y)) * 0.05, 1e-4)
        H, xedges, yedges = np.histogram2d(
            x, y, bins=50, density=True, 
            range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]]
        )
        H_smooth = gaussian_filter(H.T, sigma=1.5)
        max_h = np.max(H_smooth)
        if max_h <= 0: return

        G = np.full_like(H_smooth, np.nan)
        mask = H_smooth > (max_h * 1e-4)
        G[mask] = -8.617e-5 * T * np.log(H_smooth[mask] / max_h)
        G[G > 1.5] = np.nan 

        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        contours = ax3d.contour(X, Y, G, levels=80, cmap='jet', linewidths=1.5, alpha=1.0)            
        cb = fig.colorbar(contours, ax=ax3d, pad=0.1)
        cb.set_label("Free Energy ΔG (eV)")
        ax3d.set_xlabel(xlab); ax3d.set_ylabel(ylab); ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.view_init(elev=35, azim=45) 

    @staticmethod
    def plot_3d_surface_projections_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        ax.remove()
        ax3d = fig.add_subplot(111, projection='3d')
        x_margin = max((np.max(x) - np.min(x)) * 0.05, 1e-4)
        y_margin = max((np.max(y) - np.min(y)) * 0.05, 1e-4)
        H, xedges, yedges = np.histogram2d(
            x, y, bins=50, density=True, 
            range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]]
        )
        H_smooth = gaussian_filter(H.T, sigma=1.5)
        max_h = np.max(H_smooth)
        if max_h <= 0: return

        G = np.full_like(H_smooth, np.nan)
        mask = H_smooth > (max_h * 1e-4)
        G[mask] = -8.617e-5 * T * np.log(H_smooth[mask] / max_h)
        G_max = 1.5
        G_plot = np.copy(G); G_plot[G_plot > G_max] = np.nan
        G_contour = np.nan_to_num(G, nan=G_max); G_contour[G_contour > G_max] = G_max

        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        xmin, xmax = np.nanmin(X), np.nanmax(X)
        ymin, ymax = np.nanmin(Y), np.nanmax(Y)
        zmin, zmax = 0, G_max
        off_x = xmin - (xmax - xmin) * 0.05
        off_y = ymax + (ymax - ymin) * 0.05
        off_z = zmin - (zmax - zmin) * 0.1
        ax3d.plot_wireframe(X, Y, G_plot, color='royalblue', linewidth=0.8, rstride=2, cstride=2)
        c_z = ax3d.contourf(X, Y, G_contour, zdir='z', offset=off_z, cmap='jet', alpha=0.8, levels=20)
        ax3d.contourf(X, Y, G_contour, zdir='x', offset=off_x, cmap='jet', alpha=0.8, levels=20)
        ax3d.contourf(X, Y, G_contour, zdir='y', offset=off_y, cmap='jet', alpha=0.8, levels=20)
        ax3d.set_xlim(off_x, xmax); ax3d.set_ylim(ymin, off_y); ax3d.set_zlim(off_z, zmax)
        cb = fig.colorbar(c_z, ax=ax3d, pad=0.1)
        cb.set_label("Free Energy ΔG (eV)")
        ax3d.set_xlabel(xlab); ax3d.set_ylabel(ylab); ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.view_init(elev=30, azim=-50) 

    @staticmethod
    def plot_3d_line_projections_fel(fig, ax, x, y, xlab, ylab, T=300):
        if not HAS_SCIPY: return
        ax.remove()
        ax3d = fig.add_subplot(111, projection='3d')
        x_margin = max((np.max(x) - np.min(x)) * 0.05, 1e-4)
        y_margin = max((np.max(y) - np.min(y)) * 0.05, 1e-4)
        H, xedges, yedges = np.histogram2d(
            x, y, bins=50, density=True, 
            range=[[np.min(x)-x_margin, np.max(x)+x_margin], [np.min(y)-y_margin, np.max(y)+y_margin]]
        )
        H_smooth = gaussian_filter(H.T, sigma=1.5)
        max_h = np.max(H_smooth)
        if max_h <= 0: return

        G = np.full_like(H_smooth, np.nan)
        mask = H_smooth > (max_h * 1e-4)
        G[mask] = -8.617e-5 * T * np.log(H_smooth[mask] / max_h)
        G_max = 1.5
        G_plot = np.copy(G); G_plot[G_plot > G_max] = np.nan
        G_contour = np.nan_to_num(G, nan=G_max); G_contour[G_contour > G_max] = G_max

        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        xmin, xmax = np.nanmin(X), np.nanmax(X)
        ymin, ymax = np.nanmin(Y), np.nanmax(Y)
        zmin, zmax = 0, G_max
        off_x = xmin - (xmax - xmin) * 0.05
        off_y = ymax + (ymax - ymin) * 0.05
        off_z = zmin - (zmax - zmin) * 0.1
        surf = ax3d.plot_surface(X, Y, G_plot, cmap='jet', edgecolor='royalblue', lw=0.5, rstride=2, cstride=2, alpha=0.3)
        ax3d.contour(X, Y, G_contour, zdir='z', offset=off_z, cmap='jet', levels=20, linewidths=1.2)
        ax3d.contour(X, Y, G_contour, zdir='x', offset=off_x, cmap='jet', levels=20, linewidths=1.2)
        ax3d.contour(X, Y, G_contour, zdir='y', offset=off_y, cmap='jet', levels=20, linewidths=1.2)
        ax3d.set_xlim(off_x, xmax); ax3d.set_ylim(ymin, off_y); ax3d.set_zlim(off_z, zmax)
        cb = fig.colorbar(surf, ax=ax3d, pad=0.1)
        cb.set_label("Free Energy ΔG (eV)")
        ax3d.set_xlabel(xlab); ax3d.set_ylabel(ylab); ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0)); ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.view_init(elev=30, azim=-50)

    @staticmethod
    def plot_1d_profile_fel(fig, ax, x, xlab, T=300):
        if not HAS_SCIPY: return
        kde = gaussian_kde(x, bw_method=0.1)
        raw_dens = np.clip(kde(x), 1e-12, None)
        raw_g = -8.617e-5 * T * np.log(raw_dens / np.max(raw_dens))
        sort_idx = np.argsort(raw_dens)
        ax.scatter(x[sort_idx], raw_g[sort_idx], c=raw_dens[sort_idx], cmap='jet', alpha=0.6, s=15, edgecolor='none', zorder=1)
        fig.colorbar(ax.collections[0], ax=ax).set_label("Probability Density")
        x_line = np.linspace(np.min(x), np.max(x), 200)
        line_g = -8.617e-5 * T * np.log(np.clip(kde(x_line), 1e-12, None) / np.max(raw_dens))
        ax.plot(x_line, line_g, '-', linewidth=2.5, color='#cc0000', zorder=2, label='KDE Fit Trend')

        # 从自由能曲线直接标注迁移能垒 ΔG‡ = max - min
        dg_barrier, saddle_idx = migration_barrier_1d(line_g)
        if dg_barrier > 0 and 0 <= saddle_idx < len(x_line):
            ax.annotate(
                f"ΔG‡ ≈ {dg_barrier:.2f} eV",
                xy=(x_line[saddle_idx], line_g[saddle_idx]),
                xytext=(0.55, 0.72), textcoords='axes fraction',
                fontsize=9, fontweight='bold', color='#0f172a',
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='#0f172a', boxstyle='round,pad=0.3'),
                arrowprops=dict(arrowstyle='->', color='#0f172a', lw=1.0),
                zorder=5,
            )

        ax.set_xlabel(xlab); ax.set_ylabel("Free Energy ΔG (eV)"); ax.grid(True); ax.legend(loc='upper right')