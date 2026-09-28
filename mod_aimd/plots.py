import numpy as np
import mpl_toolkits.mplot3d  

try:
    from scipy.ndimage import gaussian_filter
    from scipy.stats import gaussian_kde
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

class AIMDPlotter:
    @staticmethod
    def plot_haven_comparison(fig, ax, time_ps, msd_tracer, msd_col, fit_tracer, fit_col, hr, elem_name):
        """绘制单粒子示踪 vs 集体输运对比与 Haven Ratio"""
        ax.plot(time_ps, msd_tracer, color='#111827', lw=1.8, label=f'Tracer MSD ({elem_name}*)')
        ax.plot(time_ps, msd_col, color='#0284c7', lw=1.8, label=r'Collective MSD ($\sigma$)')
        
        if len(fit_tracer) == len(time_ps):
            ax.plot(time_ps, fit_tracer, color='#111827', ls='--', lw=1.2, label='Fit Tracer')
            ax.plot(time_ps, fit_col, color='#0284c7', ls='--', lw=1.2, label='Fit Collective')
            
        mechanism = "Knock-on / Correlated" if hr < 0.85 else ("Anti-correlated" if hr > 1.15 else "Independent Hopping")
        info_box = f"Haven Ratio $H_R$: {hr:.3f}\nMechanism: {mechanism}"
        ax.text(0.04, 0.82, info_box, transform=ax.transAxes, fontsize=8.5, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='#0284c7', boxstyle='round,pad=0.4'))
        
        ax.set_title(r"Tracer ($D^*$) vs Collective ($D_\sigma$) Transport Dynamics")
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel(r"MSD ($\mathrm{\AA}^2$)")
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='lower right', fontsize=8)

    @staticmethod
    def plot_vacf(fig, ax, time_vacf_ps, vacf_curve, elem_name):
        """绘制归一化速度自相关函数 (VACF)"""
        ax.plot(time_vacf_ps, vacf_curve, color='#0284c7', lw=1.8, label=f'{elem_name} Normalized VACF')
        ax.axhline(0, color='gray', linestyle='--', lw=1.0, alpha=0.7)
        ax.set_title("Velocity Autocorrelation Function (VACF)")
        ax.set_xlabel("Correlation Lag Time (ps)")
        ax.set_ylabel(r"Normalized $C_v(t) / C_v(0)$")
        ax.set_xlim(0, max(0.5, time_vacf_ps[-1]))
        ax.set_ylim(min(-0.5, np.min(vacf_curve) - 0.1), 1.05)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right')

    @staticmethod
    def plot_vdos(fig, ax, freq_cm, vdos_curve, elem_name):
        """绘制声子态密度谱 (VDOS)"""
        ax.plot(freq_cm, vdos_curve, color='#e64980', lw=1.8, label=f'{elem_name} Phonon VDOS')
        ax.fill_between(freq_cm, 0, vdos_curve, color='#e64980', alpha=0.25)
        ax.set_title("Vibrational Density of States (VDOS / Phonon Spectrum)")
        ax.set_xlabel(r"Wavenumber $\nu$ (cm$^{-1}$)")
        ax.set_ylabel("VDOS (arb. units)")
        
        cutoff_idx = np.where(vdos_curve > np.max(vdos_curve) * 0.05)[0]
        max_f = freq_cm[cutoff_idx[-1]] if len(cutoff_idx) > 0 else 1200
        ax.set_xlim(0, max(1200, max_f + 100))
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right')

    @staticmethod
    def plot_density(fig, ax, x, y, xlab, ylab):
        """绘制散点二维概率密度分布图"""
        if len(x) == 0 or len(y) == 0:
            return
        if HAS_SCIPY and len(x) > 5:
            try:
                xy = np.vstack([x, y])
                dens = gaussian_kde(xy)(xy)
                sort_idx = np.argsort(dens)
                sc = ax.scatter(x[sort_idx], y[sort_idx], c=dens[sort_idx], cmap='jet', alpha=0.8, edgecolor='none')
            except Exception:
                H, xedges, yedges = np.histogram2d(x, y, bins=50)
                xidx = np.clip(np.digitize(x, xedges) - 1, 0, H.shape[0] - 1)
                yidx = np.clip(np.digitize(y, yedges) - 1, 0, H.shape[1] - 1)
                dens = H[xidx, yidx]
                sort_idx = np.argsort(dens)
                sc = ax.scatter(x[sort_idx], y[sort_idx], c=dens[sort_idx], cmap='jet', alpha=0.8, edgecolor='none')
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
        cb.set_label(r"Relative Energy $\Delta E$ (eV)")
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

        # 自由能转换
        G = np.full_like(H_smooth, np.nan)
        mask = H_smooth > (max_h * 1e-4)
        G[mask] = -8.617e-5 * T * np.log(H_smooth[mask] / max_h)
        
        # 截断高能量空白区，保留有效势能曲面
        G[G > 1.5] = np.nan

        X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2)
        c = ax.contourf(X, Y, G, levels=25, cmap='jet', alpha=0.85)
        ax.contour(X, Y, G, levels=25, colors='k', linewidths=0.4, alpha=0.6)
        cb = fig.colorbar(c, ax=ax)
        cb.set_label(r"Free Energy $\Delta G$ (eV)")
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
        cb.set_label(r"Free Energy $\Delta G$ (eV)")
        ax3d.set_xlabel(xlab)
        ax3d.set_ylabel(ylab)
        ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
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
        G_plot = np.copy(G)
        G_plot[G_plot > G_max] = np.nan
        G_contour = np.nan_to_num(G, nan=G_max)
        G_contour[G_contour > G_max] = G_max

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
        ax3d.set_xlim(off_x, xmax)
        ax3d.set_ylim(ymin, off_y)
        ax3d.set_zlim(off_z, zmax)
        cb = fig.colorbar(c_z, ax=ax3d, pad=0.1)
        cb.set_label(r"Free Energy $\Delta G$ (eV)")
        ax3d.set_xlabel(xlab)
        ax3d.set_ylabel(ylab)
        ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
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
        G_plot = np.copy(G)
        G_plot[G_plot > G_max] = np.nan
        G_contour = np.nan_to_num(G, nan=G_max)
        G_contour[G_contour > G_max] = G_max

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
        ax3d.set_xlim(off_x, xmax)
        ax3d.set_ylim(ymin, off_y)
        ax3d.set_zlim(off_z, zmax)
        cb = fig.colorbar(surf, ax=ax3d, pad=0.1)
        cb.set_label(r"Free Energy $\Delta G$ (eV)")
        ax3d.set_xlabel(xlab)
        ax3d.set_ylabel(ylab)
        ax3d.set_zlabel("Free Energy (eV)")
        ax3d.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax3d.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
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
        ax.set_xlabel(xlab)
        ax.set_ylabel(r"Free Energy $\Delta G$ (eV)")
        ax.grid(True)
        ax.legend(loc='upper right')